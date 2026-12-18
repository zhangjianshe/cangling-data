use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use tracing_subscriber::EnvFilter;

use cangling_data::batch::{BatchOptions, resolve_batch_inputs, run_batch_pipeline};
use cangling_data::broker_reporter::BrokerReporter;
use cangling_data::gpu::list_gpu_adapters;
use cangling_data::kernel_types::{CogCompression, ComputeDevicePreference, PanSharpenMode};
use cangling_data::package::DiscoveredScene;
use cangling_data::pipeline::{PreprocessConfig, run_preprocess_pipeline};
use cangling_data::radiometric::RadiometricMode;
use cangling_data::sample_gen::generate_synthetic_gf2_bundle;
use cangling_data::worker::{WorkerConfig, default_worker_id, run_worker_daemon};

#[derive(Debug, Parser)]
#[command(
    name = "cangling-data",
    version,
    about = "GPU-accelerated multi-source satellite & geospatial data preprocessing engine (Gaofen L1A & extensible formats, batch & distributed worker)"
)]
struct Cli {
    /// Log level filter (`trace` | `debug` | `info` | `warn` | `error`; falls back to `RUST_LOG`)
    #[arg(long, global = true, env = "GF_LOG_LEVEL")]
    log_level: Option<String>,

    /// Optional execution mode when invoked without a subcommand (`worker` | `run` | `devices` | `probe` | `gen-sample`)
    #[arg(long, env = "GF_MODE")]
    mode: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// List available GPU / Vulkan / Metal / DX12 compute adapters on this machine
    Devices {
        /// Output JSON array
        #[arg(long, env = "GF_JSON", default_value_t = false)]
        json: bool,
    },

    /// Inspect a raw Gaofen scene directory or `.tar.gz` / `.zip` package without running pixel processing
    Probe {
        /// Input scene directory or `.tar.gz` / `.tgz` / `.tar` / `.zip` package
        #[arg(short, long, env = "GF_INPUT")]
        input: PathBuf,
    },

    /// Generate a realistic synthetic GF-2 PMS L1A `.tar.gz` scene + SRTM DEM + reference DOM for testing/benchmarking
    GenSample {
        /// Output directory to write the synthetic bundle
        #[arg(short, long, env = "GF_OUTPUT_DIR")]
        output_dir: PathBuf,
    },

    /// Preprocess a single Gaofen L1A scene OR batch-process all `.tar.gz`/`.tgz`/`.tar`/`.zip` archives and scene subdirectories under a folder
    Run {
        /// Input raw L1A scene (directory or `.tar.gz`/`.tgz`/`.tar`/`.zip`) OR a batch folder containing multiple scenes/archives
        #[arg(short, long, env = "GF_INPUT")]
        input: PathBuf,

        /// Output directory (single scene writes files directly; batch mode writes `<output-dir>/<scene>/` + `batch_report.{json,md}`)
        #[arg(short, long, env = "GF_OUTPUT_DIR")]
        output_dir: PathBuf,

        /// Optional DEM GeoTIFF (e.g. SRTM 30m / Copernicus DEM) for terrain orthorectification
        #[arg(long, env = "GF_DEFAULT_DEM")]
        dem: Option<PathBuf>,

        /// Optional georeferenced reference orthophoto GeoTIFF (DOM / Sentinel-2) for automatic sub-pixel RPC position calibration
        #[arg(long, env = "GF_DEFAULT_REF_RASTER")]
        ref_raster: Option<PathBuf>,

        /// Compute backend preference (`auto` prefers discrete GPU and falls back to multi-core CPU)
        #[arg(
            long,
            value_enum,
            default_value_t = ComputeDevicePreference::Auto,
            env = "GF_COMPUTE_DEVICE"
        )]
        device: ComputeDevicePreference,

        /// Pan-sharpening fusion mode when companion PAN band is present
        #[arg(
            long,
            value_enum,
            default_value_t = PanSharpenMode::GramSchmidt,
            env = "GF_PAN_SHARPEN"
        )]
        pan_sharpen: PanSharpenMode,

        /// Radiometric enhancement & dehazing mode
        #[arg(
            long,
            value_enum,
            default_value_t = RadiometricMode::AutoDos,
            env = "GF_RADIOMETRIC"
        )]
        radiometric: RadiometricMode,

        /// Cloud-Optimized GeoTIFF compression codec (`zstd` default is ~4-5x faster than `deflate`)
        #[arg(
            long,
            value_enum,
            default_value_t = CogCompression::Zstd,
            env = "GF_COG_COMPRESS"
        )]
        cog_compress: CogCompression,

        /// Target output projection / CRS (defaults to `EPSG:4490` CGCS2000; supports `CGCS2000`, `CGCS2000_GK3`, `CGCS2000_GK6`, `EPSG:4326`, `WGS84_UTM`, `EPSG:3857`, or any `EPSG:<code>`)
        #[arg(long, default_value = "EPSG:4490", env = "GF_TARGET_CRS")]
        target_crs: String,

        /// Override target ground sample distance in meters (defaults to sensor nominal GSD, e.g. 0.8m for GF-2 PMS+PAN)
        #[arg(long, env = "GF_TARGET_GSD")]
        target_gsd: Option<f64>,

        /// Output tile size in pixels for GPU/CPU streaming execution (256..4096)
        #[arg(long, default_value_t = 2048, env = "GF_TILE_SIZE")]
        tile_size: usize,

        /// Skip writing 8-bit `visual_cog.tif` (only write 16-bit `analytic_cog.tif` + `quicklook.webp`)
        #[arg(long, default_value_t = false, env = "GF_NO_VISUAL_COG")]
        no_visual_cog: bool,

        /// In batch mode, skip scenes whose output directory already contains `preprocess_report.json` and `analytic_cog.tif`
        #[arg(long, default_value_t = false, env = "GF_SKIP_EXISTING")]
        skip_existing: bool,

        /// In batch mode, abort immediately on the first failed scene instead of continuing
        #[arg(long, default_value_t = false, env = "GF_FAIL_FAST")]
        fail_fast: bool,

        /// Stream newline-delimited JSON progress events to stdout (designed for `cangling-catalog` subprocess integration)
        #[arg(long, default_value_t = false, env = "GF_JSON_PROGRESS")]
        json_progress: bool,
    },

    /// Run as a stateless distributed worker polling a coordinator (e.g. `cangling-catalog`) for parallel multi-machine processing
    Worker {
        /// Coordinator base or Worker endpoint URL (e.g. `http://192.168.3.121:7605` or `http://192.168.3.121:7605/api/v1/ingest/gf-preproc`)
        #[arg(long, env = "GF_COORDINATOR_URL")]
        coordinator_url: Option<String>,

        /// Unique worker identifier (defaults to `<hostname>-<uuid8>`)
        #[arg(long, env = "GF_WORKER_ID", default_value_t = default_worker_id())]
        worker_id: String,

        /// Bearer authentication token for coordinator API (also falls back to `CANGLING_GF_AUTH_TOKEN` / `CATALOG_AUTH_TOKEN`)
        #[arg(long, env = "GF_WORKER_AUTH_TOKEN")]
        auth_token: Option<String>,

        /// Compute backend preference (`auto` | `gpu` | `cpu`)
        #[arg(
            long,
            value_enum,
            default_value_t = ComputeDevicePreference::Auto,
            env = "GF_COMPUTE_DEVICE"
        )]
        device: ComputeDevicePreference,

        /// Local scratch directory for worker temporary artifacts
        #[arg(
            long,
            env = "GF_WORKER_DIR",
            default_value = "/tmp/cangling-data-worker"
        )]
        work_dir: PathBuf,

        /// Default DEM GeoTIFF on this worker node when a job does not specify one
        #[arg(long, env = "GF_DEFAULT_DEM")]
        default_dem: Option<PathBuf>,

        /// Default reference orthophoto GeoTIFF on this worker node when a job does not specify one
        #[arg(long, env = "GF_DEFAULT_REF_RASTER")]
        default_ref_raster: Option<PathBuf>,

        /// Poll interval in milliseconds when queue is idle
        #[arg(long, default_value_t = 2000, env = "GF_POLL_INTERVAL_MS")]
        poll_interval_ms: u64,

        /// Tile size in pixels
        #[arg(long, default_value_t = 2048, env = "GF_TILE_SIZE")]
        tile_size: usize,

        /// Claim at most one job and exit
        #[arg(long, default_value_t = false, env = "GF_WORKER_ONCE")]
        once: bool,
    },
}

fn first_non_empty_env(keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Ok(v) = std::env::var(k) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

fn parse_env_bool(keys: &[&str]) -> bool {
    first_non_empty_env(keys)
        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

fn parse_env_enum<T: ValueEnum>(keys: &[&str], default: T) -> T {
    if let Some(raw) = first_non_empty_env(keys)
        && let Ok(v) = T::from_str(&raw, true)
    {
        return v;
    }
    default
}

fn build_command_from_env(explicit_mode: Option<&str>) -> Result<Option<Commands>> {
    let mode = explicit_mode
        .map(|s| s.trim().to_ascii_lowercase())
        .or_else(|| first_non_empty_env(&["CANGLING_GF_MODE"]).map(|s| s.to_ascii_lowercase()));

    let coord_env = first_non_empty_env(&[
        "GF_COORDINATOR_URL",
        "CANGLING_GF_COORDINATOR_URL",
        "CATALOG_PUBLIC_BASE_URL",
    ]);
    let input_env = first_non_empty_env(&["GF_INPUT", "CANGLING_GF_INPUT"]);
    let output_env = first_non_empty_env(&["GF_OUTPUT_DIR", "CANGLING_GF_OUTPUT_DIR"]);

    let target_mode = match mode.as_deref().filter(|s| !s.is_empty()) {
        Some(m) => m.to_string(),
        None if coord_env.is_some() => "worker".to_string(),
        None if input_env.is_some() && output_env.is_some() => "run".to_string(),
        None => return Ok(None),
    };

    match target_mode.as_str() {
        "worker" => Ok(Some(Commands::Worker {
            coordinator_url: coord_env,
            worker_id: first_non_empty_env(&["GF_WORKER_ID", "CANGLING_GF_WORKER_ID"])
                .unwrap_or_else(default_worker_id),
            auth_token: first_non_empty_env(&[
                "GF_WORKER_AUTH_TOKEN",
                "CANGLING_GF_AUTH_TOKEN",
                "CATALOG_AUTH_TOKEN",
            ]),
            device: parse_env_enum(
                &["GF_COMPUTE_DEVICE", "CANGLING_GF_DEVICE"],
                ComputeDevicePreference::Auto,
            ),
            work_dir: first_non_empty_env(&["GF_WORKER_DIR", "CANGLING_GF_WORKER_DIR"])
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/tmp/cangling-data-worker")),
            default_dem: first_non_empty_env(&["GF_DEFAULT_DEM", "CANGLING_GF_DEFAULT_DEM"])
                .map(PathBuf::from),
            default_ref_raster: first_non_empty_env(&[
                "GF_DEFAULT_REF_RASTER",
                "CANGLING_GF_DEFAULT_REF_RASTER",
            ])
            .map(PathBuf::from),
            poll_interval_ms: first_non_empty_env(&[
                "GF_POLL_INTERVAL_MS",
                "CANGLING_GF_POLL_INTERVAL_MS",
            ])
            .and_then(|s| s.parse().ok())
            .unwrap_or(2000),
            tile_size: first_non_empty_env(&["GF_TILE_SIZE", "CANGLING_GF_TILE_SIZE"])
                .and_then(|s| s.parse().ok())
                .unwrap_or(2048),
            once: parse_env_bool(&["GF_WORKER_ONCE", "CANGLING_GF_WORKER_ONCE"]),
        })),
        "run" => {
            let Some(inp) = input_env else {
                bail!("GF_MODE=run requires GF_INPUT (or --input)");
            };
            let Some(out) = output_env else {
                bail!("GF_MODE=run requires GF_OUTPUT_DIR (or --output-dir)");
            };
            Ok(Some(Commands::Run {
                input: PathBuf::from(inp),
                output_dir: PathBuf::from(out),
                dem: first_non_empty_env(&["GF_DEFAULT_DEM", "CANGLING_GF_DEFAULT_DEM"])
                    .map(PathBuf::from),
                ref_raster: first_non_empty_env(&[
                    "GF_DEFAULT_REF_RASTER",
                    "CANGLING_GF_DEFAULT_REF_RASTER",
                ])
                .map(PathBuf::from),
                device: parse_env_enum(
                    &["GF_COMPUTE_DEVICE", "CANGLING_GF_DEVICE"],
                    ComputeDevicePreference::Auto,
                ),
                pan_sharpen: parse_env_enum(
                    &["GF_PAN_SHARPEN", "CANGLING_GF_PAN_SHARPEN"],
                    PanSharpenMode::GramSchmidt,
                ),
                radiometric: parse_env_enum(
                    &["GF_RADIOMETRIC", "CANGLING_GF_RADIOMETRIC"],
                    RadiometricMode::AutoDos,
                ),
                cog_compress: parse_env_enum(
                    &["GF_COG_COMPRESS", "CANGLING_GF_COG_COMPRESS"],
                    CogCompression::Zstd,
                ),
                target_crs: first_non_empty_env(&["GF_TARGET_CRS", "CANGLING_GF_TARGET_CRS"])
                    .unwrap_or_else(|| "EPSG:4490".to_string()),
                target_gsd: first_non_empty_env(&["GF_TARGET_GSD", "CANGLING_GF_TARGET_GSD"])
                    .and_then(|s| s.parse().ok()),
                tile_size: first_non_empty_env(&["GF_TILE_SIZE", "CANGLING_GF_TILE_SIZE"])
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(2048),
                no_visual_cog: parse_env_bool(&["GF_NO_VISUAL_COG", "CANGLING_GF_NO_VISUAL_COG"]),
                skip_existing: parse_env_bool(&["GF_SKIP_EXISTING", "CANGLING_GF_SKIP_EXISTING"]),
                fail_fast: parse_env_bool(&["GF_FAIL_FAST", "CANGLING_GF_FAIL_FAST"]),
                json_progress: parse_env_bool(&["GF_JSON_PROGRESS", "CANGLING_GF_JSON_PROGRESS"]),
            }))
        }
        "devices" => Ok(Some(Commands::Devices {
            json: parse_env_bool(&["GF_JSON", "CANGLING_GF_JSON"]),
        })),
        "probe" => {
            let Some(inp) = input_env else {
                bail!("GF_MODE=probe requires GF_INPUT (or --input)");
            };
            Ok(Some(Commands::Probe {
                input: PathBuf::from(inp),
            }))
        }
        "gen-sample" => {
            let Some(out) = output_env else {
                bail!("GF_MODE=gen-sample requires GF_OUTPUT_DIR (or --output-dir)");
            };
            Ok(Some(Commands::GenSample {
                output_dir: PathBuf::from(out),
            }))
        }
        other => bail!(
            "Unsupported GF_MODE '{other}' (expected: worker | run | devices | probe | gen-sample)"
        ),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let Some(command) = (match cli.command {
        Some(cmd) => Some(cmd),
        None => build_command_from_env(cli.mode.as_deref())?,
    }) else {
        let mut cmd = Cli::command();
        cmd.print_help()?;
        println!();
        return Ok(());
    };

    let json_progress_active = matches!(
        &command,
        Commands::Run {
            json_progress: true,
            ..
        }
    );

    // Send tracing logs to stderr so stdout stays strictly clean for `--json-progress` / JSON outputs
    let filter = if let Some(ref lvl) = cli
        .log_level
        .or_else(|| first_non_empty_env(&["CANGLING_GF_LOG_LEVEL"]))
    {
        EnvFilter::new(lvl)
    } else {
        EnvFilter::try_from_default_env().unwrap_or_else(|_| {
            if json_progress_active {
                EnvFilter::new("warn")
            } else {
                EnvFilter::new("info")
            }
        })
    };
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .init();

    match command {
        Commands::Devices { json } => {
            let adapters = list_gpu_adapters();
            if json {
                println!("{}", serde_json::to_string_pretty(&adapters)?);
            } else if adapters.is_empty() {
                println!("No GPU compute adapters detected (CPU rayon fallback available).");
            } else {
                for a in &adapters {
                    println!(
                        "[{}] {} | backend={} | type={} | driver={} ({})",
                        a.index, a.name, a.backend, a.device_type, a.driver, a.driver_info
                    );
                }
            }
        }

        Commands::Probe { input } => {
            let scene = DiscoveredScene::open(&input)?;
            let report = scene.probe_report()?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }

        Commands::GenSample { output_dir } => {
            let manifest = generate_synthetic_gf2_bundle(&output_dir)?;
            println!("{}", serde_json::to_string_pretty(&manifest)?);
        }

        Commands::Run {
            input,
            output_dir,
            dem,
            ref_raster,
            device,
            pan_sharpen,
            radiometric,
            cog_compress,
            target_crs,
            target_gsd,
            tile_size,
            no_visual_cog,
            skip_existing,
            fail_fast,
            json_progress,
        } => {
            let cfg = PreprocessConfig {
                input_path: input,
                output_dir,
                dem_path: dem.or_else(|| {
                    first_non_empty_env(&["CANGLING_GF_DEFAULT_DEM"]).map(PathBuf::from)
                }),
                ref_raster_path: ref_raster.or_else(|| {
                    first_non_empty_env(&["CANGLING_GF_DEFAULT_REF_RASTER"]).map(PathBuf::from)
                }),
                device,
                pan_sharpen,
                radiometric,
                cog_compression: cog_compress,
                target_crs,
                target_gsd_m: target_gsd,
                tile_size,
                emit_visual_cog: !no_visual_cog,
                quicklook_max_dim: 1024,
            };

            let reporter = BrokerReporter::from_env();
            let emit_progress = |ev: cangling_data::pipeline::ProgressEvent| {
                reporter.report_progress(&ev);
                if json_progress && let Ok(line) = serde_json::to_string(&ev) {
                    let mut out = io::stdout().lock();
                    let _ = writeln!(out, "{line}");
                    let _ = out.flush();
                }
            };

            let batch_opt = match resolve_batch_inputs(&cfg.input_path) {
                Ok(v) => v,
                Err(err) => {
                    reporter.node_begin(None, 7);
                    reporter.node_end(false, &format!("{err:#}"));
                    reporter.flush().await;
                    return Err(err);
                }
            };

            if let Some(batch_scenes) = batch_opt {
                reporter.node_begin(None, 7);
                match run_batch_pipeline(
                    &cfg,
                    &batch_scenes,
                    BatchOptions {
                        skip_existing,
                        fail_fast,
                    },
                    emit_progress,
                ) {
                    Ok(batch_report) => {
                        let out_root = cfg.output_dir.display().to_string();
                        reporter.write_outputs(vec![
                            ("mode".to_string(), serde_json::json!("batch")),
                            ("output_dir".to_string(), serde_json::json!(out_root)),
                            (
                                "batch_report".to_string(),
                                serde_json::json!(
                                    cfg.output_dir.join("batch_report.md").display().to_string()
                                ),
                            ),
                            (
                                "batch_report_json".to_string(),
                                serde_json::json!(
                                    cfg.output_dir
                                        .join("batch_report.json")
                                        .display()
                                        .to_string()
                                ),
                            ),
                            (
                                "total_scenes".to_string(),
                                serde_json::json!(batch_report.total_scenes),
                            ),
                            (
                                "succeeded".to_string(),
                                serde_json::json!(batch_report.succeeded),
                            ),
                            (
                                "skipped".to_string(),
                                serde_json::json!(batch_report.skipped),
                            ),
                            ("failed".to_string(), serde_json::json!(batch_report.failed)),
                        ]);
                        let summary = format!(
                            "Batch completed: {}/{} succeeded, {} skipped, {} failed",
                            batch_report.succeeded,
                            batch_report.total_scenes,
                            batch_report.skipped,
                            batch_report.failed
                        );
                        let ok = batch_report.failed == 0;
                        reporter.node_end(ok, &summary);
                        reporter.flush().await;

                        if !json_progress {
                            println!("{}", serde_json::to_string_pretty(&batch_report)?);
                        }
                        if !ok {
                            bail!(
                                "batch completed with {} failed scene(s) out of {} (see batch_report.json / batch_report.md)",
                                batch_report.failed,
                                batch_report.total_scenes
                            );
                        }
                    }
                    Err(err) => {
                        reporter.node_end(false, &format!("{err:#}"));
                        reporter.flush().await;
                        return Err(err);
                    }
                }
            } else {
                reporter.node_begin(None, 7);
                match run_preprocess_pipeline(&cfg, emit_progress) {
                    Ok(report) => {
                        let mut outs = vec![
                            ("mode".to_string(), serde_json::json!("single")),
                            ("scene_id".to_string(), serde_json::json!(report.scene_id)),
                            (
                                "output_dir".to_string(),
                                serde_json::json!(cfg.output_dir.display().to_string()),
                            ),
                            (
                                "target_crs".to_string(),
                                serde_json::json!(report.target_crs),
                            ),
                            (
                                "analytic_cog".to_string(),
                                serde_json::json!(
                                    cfg.output_dir
                                        .join("analytic_cog.tif")
                                        .display()
                                        .to_string()
                                ),
                            ),
                            (
                                "quicklook".to_string(),
                                serde_json::json!(
                                    cfg.output_dir.join("quicklook.webp").display().to_string()
                                ),
                            ),
                            (
                                "accuracy_report".to_string(),
                                serde_json::json!(
                                    cfg.output_dir
                                        .join("accuracy_report.md")
                                        .display()
                                        .to_string()
                                ),
                            ),
                            (
                                "accuracy_report_json".to_string(),
                                serde_json::json!(
                                    cfg.output_dir
                                        .join("accuracy_report.json")
                                        .display()
                                        .to_string()
                                ),
                            ),
                            (
                                "stac_item".to_string(),
                                serde_json::json!(
                                    cfg.output_dir.join("stac_item.json").display().to_string()
                                ),
                            ),
                            (
                                "accuracy_grade".to_string(),
                                serde_json::json!(
                                    report.accuracy_report.reference_imagery.accuracy_grade
                                ),
                            ),
                        ];
                        if cfg.emit_visual_cog {
                            outs.push((
                                "visual_cog".to_string(),
                                serde_json::json!(
                                    cfg.output_dir.join("visual_cog.tif").display().to_string()
                                ),
                            ));
                        }
                        reporter.write_outputs(outs);
                        reporter.node_end(
                            true,
                            &format!(
                                "Completed {} ({}) in {} ms",
                                report.scene_id, report.target_crs, report.timings_ms.total_ms
                            ),
                        );
                        reporter.flush().await;

                        if !json_progress {
                            println!("{}", serde_json::to_string_pretty(&report)?);
                        }
                    }
                    Err(err) => {
                        reporter.node_end(false, &format!("{err:#}"));
                        reporter.flush().await;
                        return Err(err);
                    }
                }
            }
        }

        Commands::Worker {
            coordinator_url,
            worker_id,
            auth_token,
            device,
            work_dir,
            default_dem,
            default_ref_raster,
            poll_interval_ms,
            tile_size,
            once,
        } => {
            let resolved_coord = coordinator_url
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    first_non_empty_env(&["CANGLING_GF_COORDINATOR_URL", "CATALOG_PUBLIC_BASE_URL"])
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing coordinator URL: pass --coordinator-url or set GF_COORDINATOR_URL"
                    )
                })?;
            let resolved_token = auth_token
                .filter(|s| !s.trim().is_empty())
                .or_else(|| first_non_empty_env(&["CANGLING_GF_AUTH_TOKEN", "CATALOG_AUTH_TOKEN"]));
            let wcfg = WorkerConfig {
                coordinator_url: resolved_coord,
                worker_id,
                auth_token: resolved_token,
                device,
                work_dir,
                default_dem_path: default_dem.or_else(|| {
                    first_non_empty_env(&["CANGLING_GF_DEFAULT_DEM"]).map(PathBuf::from)
                }),
                default_ref_raster_path: default_ref_raster.or_else(|| {
                    first_non_empty_env(&["CANGLING_GF_DEFAULT_REF_RASTER"]).map(PathBuf::from)
                }),
                poll_interval_ms,
                tile_size,
                once,
            };
            run_worker_daemon(wcfg).await?;
        }
    }

    Ok(())
}
