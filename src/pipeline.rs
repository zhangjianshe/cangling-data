use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use chrono::Utc;
use gdal::Dataset;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::accuracy_report::{
    AccuracyReport, AccuracyReportInput, build_accuracy_report, write_accuracy_report_files,
};
use crate::cog_writer::{
    GeneratedAssetInfo, TiledGeoTiffStaging, describe_asset, export_quicklook_webp_from_pyramid,
    transcode_staging_to_cog, write_stac_item_json,
};
use crate::coregister::{CoregistrationReport, auto_coregister_with_reference};
use crate::cpu_kernel::{
    build_rgba8_pyramid_from_level1_cpu, build_u16_4ch_pyramid_from_level1_cpu,
    downsample_rgba8_2x_cpu, downsample_u16_4ch_2x_cpu, estimate_tile_source_bounds,
    fit_pan_fusion_model, load_source_window, process_tile_cpu,
};
use crate::dem::DemGrid;
use crate::gpu::GpuPreprocessor;
use crate::kernel_types::{
    CogCompression, ComputeDevicePreference, OrthoGridSpec, PanFusionModel, PanSharpenMode,
    PyramidLevel, default_target_crs_string, resolve_target_crs_epsg,
};
use crate::package::DiscoveredScene;
use crate::radiometric::{RadiometricMode, RadiometricModel, SceneHistogram};
use crate::rpc::FootprintSummary;

/// Scenes up to 160 MPix (~1.28 GB raw 4-band u16) buffer Stage-5 tiles in memory so Auto-DOS,
/// GPU pyramid downsampling, and single-pass COG write happen with zero intermediate disk round-trips.
const MAX_IN_MEMORY_SCENE_PIXELS: usize = 160_000_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessConfig {
    pub input_path: PathBuf,
    pub output_dir: PathBuf,
    pub dem_path: Option<PathBuf>,
    pub ref_raster_path: Option<PathBuf>,
    pub device: ComputeDevicePreference,
    pub pan_sharpen: PanSharpenMode,
    pub radiometric: RadiometricMode,
    #[serde(default)]
    pub cog_compression: CogCompression,
    #[serde(default = "default_target_crs_string")]
    pub target_crs: String,
    pub target_gsd_m: Option<f64>,
    pub tile_size: usize,
    pub emit_visual_cog: bool,
    pub quicklook_max_dim: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageTimingsMs {
    pub unpack_and_probe_ms: u64,
    pub dem_load_ms: u64,
    pub coregistration_ms: u64,
    pub gpu_init_ms: u64,
    pub ortho_and_fusion_ms: u64,
    pub gpu_overviews_ms: u64,
    pub radiometric_and_cog_ms: u64,
    pub total_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessReport {
    pub scene_id: String,
    pub satellite_id: String,
    pub sensor_id: String,
    pub acquisition_time: String,
    pub compute_backend_used: String,
    pub gpu_adapter_name: Option<String>,
    pub cog_compression: CogCompression,
    pub target_crs: String,
    pub target_epsg: u32,
    pub output_grid: OrthoGridSpec,
    pub footprint: FootprintSummary,
    pub coregistration: Option<CoregistrationReport>,
    pub accuracy_report: AccuracyReport,
    pub pan_fusion: PanFusionModel,
    pub radiometric: RadiometricModel,
    pub timings_ms: StageTimingsMs,
    pub assets: Vec<GeneratedAssetInfo>,
    pub completed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub event: &'static str,
    pub stage: &'static str,
    pub percent: f32,
    pub message: String,
}

struct CachedTile {
    col0: usize,
    row0: usize,
    tw: usize,
    th: usize,
    pixels: Vec<u16>,
}

/// Execute the complete single-scene Gaofen L1A preprocessing pipeline.
pub fn run_preprocess_pipeline<F>(
    cfg: &PreprocessConfig,
    mut on_progress: F,
) -> Result<PreprocessReport>
where
    F: FnMut(ProgressEvent),
{
    let t_total = Instant::now();
    fs::create_dir_all(&cfg.output_dir).with_context(|| {
        format!(
            "failed to create output directory {}",
            cfg.output_dir.display()
        )
    })?;

    on_progress(ProgressEvent {
        event: "progress",
        stage: "unpack_and_probe",
        percent: 2.0,
        message: format!(
            "Unpacking and probing Gaofen scene {}",
            cfg.input_path.display()
        ),
    });

    let t0 = Instant::now();
    let mut scene = DiscoveredScene::open(&cfg.input_path)?;
    let unpack_and_probe_ms = t0.elapsed().as_millis() as u64;

    let mss_ds = Dataset::open(&scene.mss.raster_path).with_context(|| {
        format!(
            "failed to open MSS raster {}",
            scene.mss.raster_path.display()
        )
    })?;
    let pan_ds = match &scene.pan {
        Some(pan_bundle) => Some(Dataset::open(&pan_bundle.raster_path).with_context(|| {
            format!(
                "failed to open PAN raster {}",
                pan_bundle.raster_path.display()
            )
        })?),
        None => None,
    };

    let initial_fp = scene.mss.rpc.estimate_footprint_and_bbox(
        scene.mss.width,
        scene.mss.height,
        scene.metadata.avg_terrain_height_m,
    )?;

    // Stage 2: Load DEM grid
    on_progress(ProgressEvent {
        event: "progress",
        stage: "load_dem",
        percent: 10.0,
        message: match &cfg.dem_path {
            Some(p) => format!("Loading DEM elevation grid from {}", p.display()),
            None => format!(
                "Using average scene terrain height {:.1} m",
                scene.metadata.avg_terrain_height_m
            ),
        },
    });
    let t_dem = Instant::now();
    let dem = match &cfg.dem_path {
        Some(dem_path) => DemGrid::from_geotiff(
            dem_path,
            initial_fp.bbox,
            scene.metadata.avg_terrain_height_m,
        )?,
        None => DemGrid::constant(initial_fp.bbox, scene.metadata.avg_terrain_height_m),
    };
    let dem_load_ms = t_dem.elapsed().as_millis() as u64;

    // Stage 3: Automatic Position Calibration against Reference Orthophoto
    let t_coreg = Instant::now();
    let coreg_report = if let Some(ref_path) = &cfg.ref_raster_path {
        on_progress(ProgressEvent {
            event: "progress",
            stage: "auto_coregister",
            percent: 18.0,
            message: format!(
                "Calibrating RPC position against reference basemap {}",
                ref_path.display()
            ),
        });
        let pan_rpc_mut = scene.pan.as_mut().map(|p| &mut p.rpc);
        let report = auto_coregister_with_reference(
            ref_path,
            initial_fp.bbox,
            &mss_ds,
            &mut scene.mss.rpc,
            initial_fp.estimated_gsd_m,
            pan_rpc_mut,
            &dem,
        )?;
        info!(
            scene = %scene.scene_name,
            applied = report.applied,
            inliers = report.ransac_inliers,
            rmse_before_m = format!("{:.2}", report.rmse_before_m),
            rmse_after_m = format!("{:.2}", report.rmse_after_m),
            "Completed reference auto-coregistration"
        );
        Some(report)
    } else {
        None
    };
    let coregistration_ms = t_coreg.elapsed().as_millis() as u64;

    // Recompute exact calibrated footprint & output WGS84 target grid
    let primary_bundle = scene.pan.as_ref().unwrap_or(&scene.mss);
    let center_lon = 0.5 * (initial_fp.bbox[0] + initial_fp.bbox[2]);
    let center_lat = 0.5 * (initial_fp.bbox[1] + initial_fp.bbox[3]);
    let center_h = dem.sample_height(center_lon, center_lat);
    let footprint = primary_bundle.rpc.estimate_footprint_and_bbox(
        primary_bundle.width,
        primary_bundle.height,
        center_h,
    )?;

    let effective_pan_mode = if scene.pan.is_some() {
        cfg.pan_sharpen
    } else {
        PanSharpenMode::None
    };
    let use_pan = scene.pan.is_some() && effective_pan_mode != PanSharpenMode::None;
    let target_gsd_m = cfg.target_gsd_m.unwrap_or_else(|| {
        scene
            .metadata
            .default_target_gsd_m(use_pan, footprint.estimated_gsd_m)
    });
    let center_lon = 0.5 * (footprint.bbox[0] + footprint.bbox[2]);
    let center_lat = 0.5 * (footprint.bbox[1] + footprint.bbox[3]);
    let target_epsg = resolve_target_crs_epsg(&cfg.target_crs, center_lon, center_lat)?;
    let staging_epsg = if target_epsg == 4326 { 4326 } else { 4490 };

    let grid = OrthoGridSpec::from_bbox_and_gsd(
        footprint.bbox,
        target_gsd_m,
        scene.mss.band_count.clamp(1, 4),
    );

    // Stage 4: Fit Pan-Sharpening spectral model & initialize GPU / CPU compute backend
    let pan_fusion = if let (true, Some(pan_bundle), Some(p_ds)) =
        (use_pan, scene.pan.as_ref(), pan_ds.as_ref())
    {
        on_progress(ProgressEvent {
            event: "progress",
            stage: "fit_pan_fusion",
            percent: 26.0,
            message: format!(
                "Fitting 4-band NIR-compensated {:?} fusion model",
                effective_pan_mode
            ),
        });
        fit_pan_fusion_model(
            effective_pan_mode,
            &grid,
            &dem,
            &mss_ds,
            &scene.mss.rpc,
            p_ds,
            &pan_bundle.rpc,
        )?
    } else {
        PanFusionModel::disabled()
    };

    let t_gpu_init = Instant::now();
    let mut gpu_ctx: Option<GpuPreprocessor> = match cfg.device {
        ComputeDevicePreference::Cpu => None,
        ComputeDevicePreference::Gpu => {
            let mut ctx = GpuPreprocessor::try_new()
                .context("--device gpu requested, but failed to initialize wgpu GPU adapter")?;
            ctx.upload_dem(&dem);
            Some(ctx)
        }
        ComputeDevicePreference::Auto => match GpuPreprocessor::try_new() {
            Ok(ctx) if ctx.adapter_summary.device_type == "Cpu" => {
                info!(
                    adapter = %ctx.adapter_summary.name,
                    "Software Vulkan CPU adapter detected without hardware GPU; using native multi-core rayon CPU kernel"
                );
                None
            }
            Ok(mut ctx) => {
                ctx.upload_dem(&dem);
                Some(ctx)
            }
            Err(err) => {
                warn!("GPU unavailable ({err:#}); falling back to multi-core rayon CPU kernel");
                None
            }
        },
    };
    let gpu_init_ms = t_gpu_init.elapsed().as_millis() as u64;
    let t_ortho = Instant::now();

    let (compute_backend_used, gpu_adapter_name) = match &gpu_ctx {
        Some(ctx) => (
            format!(
                "gpu-wgpu/{} ({})",
                ctx.adapter_summary.backend, ctx.adapter_summary.name
            ),
            Some(ctx.adapter_summary.name.clone()),
        ),
        None => (
            format!("cpu-rayon/{}threads", rayon::current_num_threads()),
            None,
        ),
    };

    info!(
        scene = %scene.scene_name,
        backend = %compute_backend_used,
        grid_w = grid.width,
        grid_h = grid.height,
        gsd_m = format!("{:.2}", grid.target_gsd_m),
        cog_compress = %cfg.cog_compression.gdal_name(),
        "Starting tiled DEM-orthorectification & fusion"
    );

    // Stage 5: Tiled Orthorectification + Pan-Sharpening + Whole-Scene Histogram Accumulation
    // Keep tile_size even so `(col0 / 2, row0 / 2)` aligns seamlessly on Level-1 (1/2) pyramid grid!
    let tile_size = ((cfg.tile_size.clamp(256, 4096)) / 2) * 2;
    let tiles_x = grid.width.div_ceil(tile_size);
    let tiles_y = grid.height.div_ceil(tile_size);
    let total_tiles = (tiles_x * tiles_y).max(1);

    let staging_dir = tempfile::Builder::new()
        .prefix(".staging-gf-")
        .tempdir_in(&cfg.output_dir)
        .context("failed to create temporary staging directory in output_dir")?;
    let analytic_staging_path = staging_dir.path().join("analytic_staging.tif");
    let mut analytic_staging =
        TiledGeoTiffStaging::create_u16(&analytic_staging_path, &grid, staging_epsg)?;
    let mut histogram = SceneHistogram::new(grid.band_count);

    let keep_tiles_in_ram = grid.width.saturating_mul(grid.height) <= MAX_IN_MEMORY_SCENE_PIXELS;
    let mut cached_tiles: Vec<CachedTile> = if keep_tiles_in_ram {
        Vec::with_capacity(total_tiles)
    } else {
        Vec::new()
    };

    if let Some(ctx) = gpu_ctx.as_mut() {
        ctx.upload_dem(&dem);
    }

    struct PrefetchedTile {
        col0: usize,
        row0: usize,
        tw: usize,
        th: usize,
        mss_win: crate::kernel_types::SourceWindow,
        pan_win_opt: Option<crate::kernel_types::SourceWindow>,
    }

    struct ComputedOrthoTile {
        col0: usize,
        row0: usize,
        tw: usize,
        th: usize,
        pixels: Vec<u16>,
    }

    // Double-Buffered Async GPU/Compute Ring Pipeline:
    // Main thread keeps `2` prefetched source windows queued in `tx_in` so the dedicated GPU
    // compute thread runs back-to-back at continuous utilization while the main thread overlaps
    // GDAL source window reads, 16-bit scene histogram accumulation, and staging GeoTIFF writes.
    let mut coords: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(total_tiles);
    for ty in 0..tiles_y {
        let row0 = ty * tile_size;
        let th = (grid.height - row0).min(tile_size);
        for tx in 0..tiles_x {
            let col0 = tx * tile_size;
            let tw = (grid.width - col0).min(tile_size);
            coords.push((col0, row0, tw, th));
        }
    }

    let read_source_tile =
        |(col0, row0, tw, th): (usize, usize, usize, usize)| -> Result<PrefetchedTile> {
            let (m_s0, m_s1, m_l0, m_l1) =
                estimate_tile_source_bounds(&grid, col0, row0, tw, th, &dem, &scene.mss.rpc);
            let mss_win = load_source_window(&mss_ds, grid.band_count, m_s0, m_s1, m_l0, m_l1, 8)?;
            let pan_win_opt = if let (true, Some(pan_bundle), Some(p_ds)) =
                (use_pan, scene.pan.as_ref(), pan_ds.as_ref())
            {
                let (p_s0, p_s1, p_l0, p_l1) =
                    estimate_tile_source_bounds(&grid, col0, row0, tw, th, &dem, &pan_bundle.rpc);
                Some(load_source_window(p_ds, 1, p_s0, p_s1, p_l0, p_l1, 12)?)
            } else {
                None
            };
            Ok(PrefetchedTile {
                col0,
                row0,
                tw,
                th,
                mss_win,
                pan_win_opt,
            })
        };

    let mss_rpc_ref = &scene.mss.rpc;
    let pan_rpc_opt = scene.pan.as_ref().filter(|_| use_pan).map(|pb| &pb.rpc);
    let grid_ref = &grid;
    let dem_ref = &dem;
    let fusion_ref = &pan_fusion;

    std::thread::scope(|s| -> Result<()> {
        let (tx_in, rx_in) = std::sync::mpsc::sync_channel::<PrefetchedTile>(2);
        let (tx_out, rx_out) = std::sync::mpsc::sync_channel::<Result<ComputedOrthoTile>>(2);

        let gpu_ref = &mut gpu_ctx;
        let compute_handle = s.spawn(move || {
            for item in rx_in {
                let pan_pair = match (pan_rpc_opt, item.pan_win_opt.as_ref()) {
                    (Some(rpc), Some(pw)) => Some((rpc, pw)),
                    _ => None,
                };
                let res = if let Some(ctx) = gpu_ref.as_mut() {
                    ctx.process_tile(
                        grid_ref,
                        item.col0,
                        item.row0,
                        item.tw,
                        item.th,
                        dem_ref,
                        mss_rpc_ref,
                        &item.mss_win,
                        pan_pair,
                        fusion_ref,
                    )
                } else {
                    Ok(process_tile_cpu(
                        grid_ref,
                        item.col0,
                        item.row0,
                        item.tw,
                        item.th,
                        dem_ref,
                        mss_rpc_ref,
                        &item.mss_win,
                        pan_pair,
                        fusion_ref,
                    ))
                };
                let send_item = res.map(|pixels| ComputedOrthoTile {
                    col0: item.col0,
                    row0: item.row0,
                    tw: item.tw,
                    th: item.th,
                    pixels,
                });
                let is_err = send_item.is_err();
                if tx_out.send(send_item).is_err() || is_err {
                    break;
                }
            }
        });

        let io_res: Result<()> = (|| {
            let mut in_flight = 0usize;
            let mut done_tiles = 0usize;
            let prime = coords.len().min(2);
            for &coord in &coords[..prime] {
                let tile_in = read_source_tile(coord)?;
                if tx_in.send(tile_in).is_err() {
                    break;
                }
                in_flight += 1;
            }

            for &coord in &coords[prime..] {
                // Prefetch next source window while GPU computes in-flight tile
                let next_in = read_source_tile(coord)?;
                let completed = rx_out
                    .recv()
                    .context("Stage-5 compute thread closed unexpectedly")??;
                in_flight -= 1;

                if tx_in.send(next_in).is_ok() {
                    in_flight += 1;
                }

                // Accumulate histogram & write staging while GPU is already computing the newly queued tile
                histogram.accumulate_interleaved4(&completed.pixels);
                if keep_tiles_in_ram {
                    cached_tiles.push(CachedTile {
                        col0: completed.col0,
                        row0: completed.row0,
                        tw: completed.tw,
                        th: completed.th,
                        pixels: completed.pixels,
                    });
                } else {
                    analytic_staging.write_interleaved4_u16(
                        completed.col0,
                        completed.row0,
                        completed.tw,
                        completed.th,
                        &completed.pixels,
                    )?;
                }

                done_tiles += 1;
                let pct = 30.0 + 48.0 * (done_tiles as f32 / total_tiles as f32);
                on_progress(ProgressEvent {
                    event: "progress",
                    stage: "ortho_and_fuse",
                    percent: pct,
                    message: format!(
                        "Processed tile {done_tiles}/{total_tiles} ({}x{}) on {compute_backend_used}",
                        completed.tw, completed.th
                    ),
                });
            }

            drop(tx_in);

            while in_flight > 0 {
                let completed = rx_out
                    .recv()
                    .context("Stage-5 compute thread missed trailing tile")??;
                in_flight -= 1;

                histogram.accumulate_interleaved4(&completed.pixels);
                if keep_tiles_in_ram {
                    cached_tiles.push(CachedTile {
                        col0: completed.col0,
                        row0: completed.row0,
                        tw: completed.tw,
                        th: completed.th,
                        pixels: completed.pixels,
                    });
                } else {
                    analytic_staging.write_interleaved4_u16(
                        completed.col0,
                        completed.row0,
                        completed.tw,
                        completed.th,
                        &completed.pixels,
                    )?;
                }

                done_tiles += 1;
                let pct = 30.0 + 48.0 * (done_tiles as f32 / total_tiles as f32);
                on_progress(ProgressEvent {
                    event: "progress",
                    stage: "ortho_and_fuse",
                    percent: pct,
                    message: format!(
                        "Processed tile {done_tiles}/{total_tiles} ({}x{}) on {compute_backend_used}",
                        completed.tw, completed.th
                    ),
                });
            }
            Ok(())
        })();

        let _ = compute_handle.join();
        io_res
    })?;
    let ortho_and_fusion_ms = t_ortho.elapsed().as_millis() as u64;

    // Stage 6: Radiometric Auto-DOS + Hybrid Host-RAM/GPU Pyramid Downsampling + Single-Pass ZSTD/LZW COG Write
    let t_rad = Instant::now();
    let mut gpu_overviews_ms = 0u64;
    let rad_model = histogram.build_model(cfg.radiometric);

    on_progress(ProgressEvent {
        event: "progress",
        stage: "radiometric_and_gpu_overviews",
        percent: 80.0,
        message: format!(
            "Applying {:?} enhancement & building pyramid overviews",
            cfg.radiometric
        ),
    });

    let need_overviews = grid.width.max(grid.height) > 512;
    let build_full_rgba = cfg.emit_visual_cog || !need_overviews;
    let l1_w = grid.width.div_ceil(2);
    let l1_h = grid.height.div_ceil(2);
    let mut level1_u16 = if need_overviews {
        vec![0u16; l1_w * l1_h * 4]
    } else {
        Vec::new()
    };
    let mut level1_rgba = if build_full_rgba && need_overviews {
        vec![0u8; l1_w * l1_h * 4]
    } else {
        Vec::new()
    };

    let visual_staging_path = staging_dir.path().join("visual_staging.tif");
    let mut visual_staging = if build_full_rgba {
        Some(TiledGeoTiffStaging::create_rgba8(
            &visual_staging_path,
            &grid,
            staging_epsg,
        )?)
    } else {
        None
    };

    // Double-buffer Stage-6 disk reads against Rayon Auto-DOS + in-RAM Level-1 2x2 downsampling
    // (avoiding ~24 GB of low-arithmetic-intensity PCIe round-trips for Level-1 box averaging).
    struct Stage6In {
        col0: usize,
        row0: usize,
        tw: usize,
        th: usize,
        tile_u16: Vec<u16>,
    }

    struct Stage6Out {
        col0: usize,
        row0: usize,
        tw: usize,
        th: usize,
        tile_u16: Vec<u16>,
        rgba_opt: Option<Vec<u8>>,
        ds_u16_opt: Option<(usize, usize, Vec<u16>)>,
        ds_rgba_opt: Option<(usize, usize, Vec<u8>)>,
        ov_ms: u64,
    }

    let process_stage6_tile = |mut inp: Stage6In| -> Stage6Out {
        if rad_model.mode == RadiometricMode::AutoDos {
            rad_model.apply_analytic_dos_inplace(&mut inp.tile_u16);
        }
        let rgba_opt = if build_full_rgba {
            Some(rad_model.render_rgba8_tile(
                &inp.tile_u16,
                inp.tw,
                inp.th,
                rad_model.mode == RadiometricMode::AutoDos,
            ))
        } else {
            None
        };

        let t_ov0 = Instant::now();
        let ds_u16_opt = if need_overviews {
            Some(downsample_u16_4ch_2x_cpu(&inp.tile_u16, inp.tw, inp.th))
        } else {
            None
        };
        let ds_rgba_opt = match (&rgba_opt, need_overviews) {
            (Some(rgba), true) => Some(downsample_rgba8_2x_cpu(rgba, inp.tw, inp.th)),
            _ => None,
        };
        let ov_ms = t_ov0.elapsed().as_millis() as u64;

        Stage6Out {
            col0: inp.col0,
            row0: inp.row0,
            tw: inp.tw,
            th: inp.th,
            tile_u16: inp.tile_u16,
            rgba_opt,
            ds_u16_opt,
            ds_rgba_opt,
            ov_ms,
        }
    };

    let mut cached_iter = cached_tiles.into_iter();
    let mut read_stage6_tile =
        |tile_idx: usize, staging: &TiledGeoTiffStaging| -> Result<Stage6In> {
            if keep_tiles_in_ram {
                let ct = cached_iter
                    .next()
                    .expect("cached tile count matches total_tiles");
                Ok(Stage6In {
                    col0: ct.col0,
                    row0: ct.row0,
                    tw: ct.tw,
                    th: ct.th,
                    tile_u16: ct.pixels,
                })
            } else {
                let ty = tile_idx / tiles_x;
                let tx = tile_idx % tiles_x;
                let r0 = ty * tile_size;
                let c0 = tx * tile_size;
                let tw_i = (grid.width - c0).min(tile_size);
                let th_i = (grid.height - r0).min(tile_size);
                let px = staging.read_interleaved4_u16(c0, r0, tw_i, th_i)?;
                Ok(Stage6In {
                    col0: c0,
                    row0: r0,
                    tw: tw_i,
                    th: th_i,
                    tile_u16: px,
                })
            }
        };

    std::thread::scope(|s| -> Result<()> {
        let (tx_s6_in, rx_s6_in) = std::sync::mpsc::sync_channel::<Stage6In>(1);
        let (tx_s6_out, rx_s6_out) = std::sync::mpsc::sync_channel::<Stage6Out>(1);

        let worker = s.spawn(move || {
            for inp in rx_s6_in {
                let out = process_stage6_tile(inp);
                if tx_s6_out.send(out).is_err() {
                    break;
                }
            }
        });

        let mut io_res: Result<()> = (|| {
            if total_tiles == 0 {
                return Ok(());
            }
            // Prime pipeline with tile 0
            let first = read_stage6_tile(0, &analytic_staging)?;
            let _ = tx_s6_in.send(first);

            for next_idx in 1..total_tiles {
                // Read tile `next_idx` from disk concurrently while worker computes tile `next_idx - 1`
                let next_in = read_stage6_tile(next_idx, &analytic_staging)?;
                let prev_out = rx_s6_out
                    .recv()
                    .context("Stage-6 compute worker closed unexpectedly")?;
                let _ = tx_s6_in.send(next_in);

                if keep_tiles_in_ram || rad_model.mode == RadiometricMode::AutoDos {
                    analytic_staging.write_interleaved4_u16(
                        prev_out.col0,
                        prev_out.row0,
                        prev_out.tw,
                        prev_out.th,
                        &prev_out.tile_u16,
                    )?;
                }
                if let (Some(vs), Some(rgba)) =
                    (visual_staging.as_mut(), prev_out.rgba_opt.as_ref())
                {
                    vs.write_rgba8(prev_out.col0, prev_out.row0, prev_out.tw, prev_out.th, rgba)?;
                }
                if let Some((dw, dh, ds_u16)) = prev_out.ds_u16_opt.as_ref() {
                    scatter_tile_4ch(
                        &mut level1_u16,
                        l1_w,
                        prev_out.col0 / 2,
                        prev_out.row0 / 2,
                        *dw,
                        *dh,
                        ds_u16,
                    );
                }
                if let Some((rw, rh, ds_rgba)) = prev_out.ds_rgba_opt.as_ref() {
                    scatter_tile_4ch(
                        &mut level1_rgba,
                        l1_w,
                        prev_out.col0 / 2,
                        prev_out.row0 / 2,
                        *rw,
                        *rh,
                        ds_rgba,
                    );
                }
                gpu_overviews_ms += prev_out.ov_ms;
            }

            // Drain final tile `total_tiles - 1`
            let last_out = rx_s6_out
                .recv()
                .context("Stage-6 compute worker missed final tile")?;
            if keep_tiles_in_ram || rad_model.mode == RadiometricMode::AutoDos {
                analytic_staging.write_interleaved4_u16(
                    last_out.col0,
                    last_out.row0,
                    last_out.tw,
                    last_out.th,
                    &last_out.tile_u16,
                )?;
            }
            if let (Some(vs), Some(rgba)) = (visual_staging.as_mut(), last_out.rgba_opt.as_ref()) {
                vs.write_rgba8(last_out.col0, last_out.row0, last_out.tw, last_out.th, rgba)?;
            }
            if let Some((dw, dh, ds_u16)) = last_out.ds_u16_opt.as_ref() {
                scatter_tile_4ch(
                    &mut level1_u16,
                    l1_w,
                    last_out.col0 / 2,
                    last_out.row0 / 2,
                    *dw,
                    *dh,
                    ds_u16,
                );
            }
            if let Some((rw, rh, ds_rgba)) = last_out.ds_rgba_opt.as_ref() {
                scatter_tile_4ch(
                    &mut level1_rgba,
                    l1_w,
                    last_out.col0 / 2,
                    last_out.row0 / 2,
                    *rw,
                    *rh,
                    ds_rgba,
                );
            }
            gpu_overviews_ms += last_out.ov_ms;
            Ok(())
        })();

        drop(tx_s6_in);
        if worker.join().is_err() && io_res.is_ok() {
            io_res = Err(anyhow::anyhow!("Stage-6 compute worker panicked"));
        }
        io_res
    })?;

    // Chain all higher pyramid levels (1/4, 1/8, 1/16, 1/32, ...) inside GPU VRAM (when <= max binding size) or Rayon
    let t_ov_chain = Instant::now();
    let u16_pyramid = if need_overviews {
        let l1 = PyramidLevel {
            factor: 2,
            width: l1_w,
            height: l1_h,
            pixels: level1_u16,
        };
        let pyr = if let Some(ctx) = gpu_ctx.as_ref() {
            ctx.build_u16_4ch_pyramid_from_level1(l1)?
        } else {
            build_u16_4ch_pyramid_from_level1_cpu(l1)
        };
        analytic_staging.attach_gpu_overviews_u16(&pyr)?;
        pyr
    } else {
        Vec::new()
    };

    let ql_max_dim = cfg.quicklook_max_dim.max(256);
    let rgba_pyramid = if build_full_rgba && need_overviews {
        let rgba_l1 = PyramidLevel {
            factor: 2,
            width: l1_w,
            height: l1_h,
            pixels: level1_rgba,
        };
        let pyr = if let Some(ctx) = gpu_ctx.as_ref() {
            ctx.build_rgba8_pyramid_from_level1(rgba_l1)?
        } else {
            build_rgba8_pyramid_from_level1_cpu(rgba_l1)
        };
        if cfg.emit_visual_cog
            && let Some(vs) = visual_staging.as_mut()
        {
            vs.attach_gpu_overviews_rgba8(&pyr)?;
        }
        pyr
    } else if !u16_pyramid.is_empty() {
        // `--no-visual-cog` fast path: render RGBA quicklook directly from the matching u16 overview level (~1000x less work!)
        let src_lvl = u16_pyramid
            .iter()
            .find(|lvl| lvl.width.max(lvl.height) <= ql_max_dim * 2)
            .or_else(|| u16_pyramid.last())
            .expect("u16_pyramid is non-empty");
        let ql_rgba = rad_model.render_rgba8_tile(
            &src_lvl.pixels,
            src_lvl.width,
            src_lvl.height,
            rad_model.mode == RadiometricMode::AutoDos,
        );
        vec![PyramidLevel {
            factor: src_lvl.factor,
            width: src_lvl.width,
            height: src_lvl.height,
            pixels: ql_rgba,
        }]
    } else {
        Vec::new()
    };
    gpu_overviews_ms += t_ov_chain.elapsed().as_millis() as u64;

    analytic_staging.flush();
    if let Some(vs) = visual_staging {
        vs.flush();
    }

    on_progress(ProgressEvent {
        event: "progress",
        stage: "encode_cog_and_quicklook",
        percent: 88.0,
        message: format!(
            "Single-pass writing {} Cloud-Optimized GeoTIFFs (FORCE_USE_EXISTING GPU overviews) & WebP quicklook",
            cfg.cog_compression.gdal_name()
        ),
    });

    let analytic_cog_path = cfg.output_dir.join("analytic_cog.tif");
    transcode_staging_to_cog(
        &analytic_staging_path,
        &analytic_cog_path,
        true,
        cfg.cog_compression,
        !u16_pyramid.is_empty(),
        target_epsg,
        grid.target_gsd_m,
    )?;

    let visual_cog_path = cfg.output_dir.join("visual_cog.tif");
    if cfg.emit_visual_cog {
        transcode_staging_to_cog(
            &visual_staging_path,
            &visual_cog_path,
            false,
            cfg.cog_compression,
            need_overviews && !rgba_pyramid.is_empty(),
            target_epsg,
            grid.target_gsd_m,
        )?;
    }

    let quicklook_path = cfg.output_dir.join("quicklook.webp");
    export_quicklook_webp_from_pyramid(
        &rgba_pyramid,
        &visual_staging_path,
        &quicklook_path,
        cfg.quicklook_max_dim.max(256),
    )?;

    let stac_path = cfg.output_dir.join("stac_item.json");
    write_stac_item_json(
        &stac_path,
        &scene.scene_name,
        &scene.metadata,
        &footprint,
        &grid,
        &pan_fusion,
        &rad_model,
        coreg_report.as_ref(),
        &compute_backend_used,
        cfg.cog_compression,
        cfg.emit_visual_cog,
        target_epsg,
    )?;

    let radiometric_and_cog_ms = t_rad.elapsed().as_millis() as u64;
    let total_ms = t_total.elapsed().as_millis() as u64;

    let acq_time_str = scene.metadata.acquisition_time.to_rfc3339();
    let accuracy_report = build_accuracy_report(&AccuracyReportInput {
        scene_id: &scene.scene_name,
        satellite_id: &scene.metadata.satellite_id,
        sensor_id: &scene.metadata.sensor_id,
        acquisition_time: &acq_time_str,
        target_epsg,
        grid: &grid,
        footprint: &footprint,
        dem: &dem,
        dem_path: cfg.dem_path.as_deref(),
        ref_raster_path: cfg.ref_raster_path.as_deref(),
        coregistration: coreg_report.as_ref(),
        pan_sharpen_mode: pan_fusion.mode,
        radiometric_mode: rad_model.mode,
        cog_compression: cfg.cog_compression,
        emit_visual_cog: cfg.emit_visual_cog,
        compute_backend_used: &compute_backend_used,
        total_ms,
    });
    let accuracy_json_path = cfg.output_dir.join("accuracy_report.json");
    let accuracy_md_path = cfg.output_dir.join("accuracy_report.md");
    write_accuracy_report_files(&accuracy_json_path, &accuracy_md_path, &accuracy_report)?;

    let mut assets = Vec::new();
    assets.push(describe_asset("analytic", &analytic_cog_path)?);
    if cfg.emit_visual_cog {
        assets.push(describe_asset("visual", &visual_cog_path)?);
    }
    assets.push(describe_asset("thumbnail", &quicklook_path)?);
    assets.push(describe_asset("stac_item", &stac_path)?);
    assets.push(describe_asset("accuracy_report", &accuracy_md_path)?);
    assets.push(describe_asset("accuracy_report_json", &accuracy_json_path)?);

    let report = PreprocessReport {
        scene_id: scene.scene_name.clone(),
        satellite_id: scene.metadata.satellite_id.clone(),
        sensor_id: scene.metadata.sensor_id.clone(),
        acquisition_time: acq_time_str,
        compute_backend_used,
        gpu_adapter_name,
        cog_compression: cfg.cog_compression,
        target_crs: format!("EPSG:{target_epsg}"),
        target_epsg,
        output_grid: grid,
        footprint,
        coregistration: coreg_report,
        accuracy_report,
        pan_fusion,
        radiometric: rad_model,
        timings_ms: StageTimingsMs {
            unpack_and_probe_ms,
            dem_load_ms,
            coregistration_ms,
            gpu_init_ms,
            ortho_and_fusion_ms,
            gpu_overviews_ms,
            radiometric_and_cog_ms,
            total_ms,
        },
        assets,
        completed_at: Utc::now().to_rfc3339(),
    };

    let report_path = cfg.output_dir.join("preprocess_report.json");
    fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;

    on_progress(ProgressEvent {
        event: "completed",
        stage: "done",
        percent: 100.0,
        message: format!(
            "Completed preprocessing {} in {} ms -> {}",
            scene.scene_name,
            total_ms,
            cfg.output_dir.display()
        ),
    });

    Ok(report)
}

fn scatter_tile_4ch<T: Copy>(
    dst_full: &mut [T],
    full_w: usize,
    dst_col0: usize,
    dst_row0: usize,
    tile_w: usize,
    tile_h: usize,
    tile_src: &[T],
) {
    for r in 0..tile_h {
        let dst_off = ((dst_row0 + r) * full_w + dst_col0) * 4;
        let src_off = r * tile_w * 4;
        let len = tile_w * 4;
        dst_full[dst_off..dst_off + len].copy_from_slice(&tile_src[src_off..src_off + len]);
    }
}
