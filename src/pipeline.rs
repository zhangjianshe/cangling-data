use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use chrono::Utc;
use gdal::Dataset;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::accuracy_report::{
    AccuracyReport, AccuracyReportInput, build_accuracy_report, write_accuracy_report_files,
    write_accuracy_report_html,
};
use crate::base_data::BaseDataRegistry;
use crate::cog_writer::{
    CanglingCogTagInput, GeneratedAssetInfo, TiledGeoTiffStaging, describe_asset,
    export_quicklook_webp_from_pyramid, transcode_staging_to_cog_with_progress,
    write_stac_item_json,
};
use crate::coregister::{CoregistrationReport, auto_coregister_with_reference};
use crate::cpu_kernel::{
    build_rgba8_pyramid_from_level1_cpu_with_progress,
    build_u16_4ch_pyramid_from_level1_cpu_with_progress, downsample_rgba8_2x_cpu,
    downsample_u16_4ch_2x_cpu, estimate_tile_source_bounds, fit_pan_fusion_model,
    load_source_window, process_tile_cpu,
};
use crate::dem::DemGrid;
use crate::gpu::GpuPreprocessor;
use crate::kernel_types::{
    CogCompression, ComputeDevicePreference, OrthoGridSpec, PanFusionModel, PanSharpenMode,
    PyramidLevel, default_target_crs_string, resolve_target_crs_epsg,
};
use crate::package::DiscoveredScene;
use crate::radiometric::{RadiometricMode, RadiometricModel, SceneHistogram};
use crate::rpc::{
    FootprintSummary, extract_coarse_footprint_ring_from_mask, extract_valid_footprint_from_mask,
    finalize_footprint_ring,
};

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

    let base_registry = BaseDataRegistry::from_opt_or_env(None);
    let auto_dem_candidates = if cfg.dem_path.is_none() {
        base_registry
            .as_ref()
            .map(|r| r.discover_dem_candidates(initial_fp.bbox))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    // Stage 2: Load DEM grid (explicit --dem, or auto-resolved from CANGLING_BASE_DATA_DIR, with EGM geoid -> ellipsoid normalization)
    on_progress(ProgressEvent {
        event: "progress",
        stage: "load_dem",
        percent: 10.0,
        message: match &cfg.dem_path {
            Some(p) => format!("正在加载指定 DEM 地形高程网格 ({})", p.display()),
            None if !auto_dem_candidates.is_empty() => format!(
                "正在从基础数据库加载地形高程网格 ({})",
                auto_dem_candidates[0]
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("DEM")
            ),
            None => format!(
                "未配置外部 DEM，使用星载平均高程面 {:.1} m",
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
        None if !auto_dem_candidates.is_empty() => DemGrid::from_candidates_with_base_dir(
            &auto_dem_candidates,
            initial_fp.bbox,
            scene.metadata.avg_terrain_height_m,
            base_registry.as_ref().map(|r| r.root_dir.as_path()),
        )?,
        None => DemGrid::constant(initial_fp.bbox, scene.metadata.avg_terrain_height_m),
    };
    let effective_dem_path = dem.source_path.clone().or_else(|| cfg.dem_path.clone());
    let dem_load_ms = t_dem.elapsed().as_millis() as u64;

    // Stage 3: Automatic Position Calibration against Reference Orthophoto (explicit --ref-raster or auto-selected from CANGLING_BASE_DATA_DIR/ref)
    let t_coreg = Instant::now();
    let explicit_ref = cfg.ref_raster_path.is_some();
    let effective_ref_candidate = cfg.ref_raster_path.clone().or_else(|| {
        base_registry
            .as_ref()
            .and_then(|r| r.select_best_ref_raster(initial_fp.bbox))
    });
    let mut effective_ref_path: Option<PathBuf> = None;
    let mut ref_skip_reason: Option<String> = None;
    let coreg_report = if let Some(ref_path) = &effective_ref_candidate {
        on_progress(ProgressEvent {
            event: "progress",
            stage: "auto_coregister",
            percent: 18.0,
            message: format!(
                "正在基于基准正射影像执行亚像元 RPC 几何精校正 ({})",
                ref_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("ref")
            ),
        });
        let pan_rpc_mut = scene.pan.as_mut().map(|p| &mut p.rpc);
        match auto_coregister_with_reference(
            ref_path,
            initial_fp.bbox,
            &mss_ds,
            &mut scene.mss.rpc,
            initial_fp.estimated_gsd_m,
            pan_rpc_mut,
            &dem,
        ) {
            Ok(report) => {
                effective_ref_path = Some(ref_path.clone());
                info!(
                    scene = %scene.scene_name,
                    applied = report.applied,
                    model = %report.diagnostics.transform_model,
                    inliers = report.ransac_inliers,
                    rmse_before_m = format!("{:.2}", report.rmse_before_m),
                    rmse_after_m = format!("{:.2}", report.rmse_after_m),
                    "Completed reference auto-coregistration"
                );
                Some(report)
            }
            Err(err) if !explicit_ref => {
                let err_msg = format!("{err:#}");
                warn!(
                    ref_raster = %ref_path.display(),
                    error = %err_msg,
                    "Auto-discovered reference raster skipped; keeping raw orbital RPC"
                );
                effective_ref_path = Some(ref_path.clone());
                ref_skip_reason = Some(format!(
                    "自动匹配到的基准参考影像（{}）读取或空间窗口校验未通过（{}），已自动回退保持星载原始 RPC 定位。",
                    ref_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("ref"),
                    err_msg
                ));
                None
            }
            Err(err) => return Err(err),
        }
    } else {
        if base_registry
            .as_ref()
            .is_some_and(|r| r.has_any_ref_rasters())
        {
            ref_skip_reason = Some(
                "基础数据目录 ref/ 中虽已放置基准参考影像，但其空间覆盖范围与本景包络框重叠不足 5%（如境外或未覆盖海域/边远区），因此未执行基准精配准，保持星载原始 RPC + DEM 正射定位。".to_string(),
            );
        } else {
            ref_skip_reason = Some(
                "当前环境未配置基准参考正射影像（未传入 --ref-raster 且基础数据目录 ref/ 下无可用基准 DOM），本次仅执行星载原始 RPC + DEM 地形正射校正。".to_string(),
            );
        }
        None
    };
    let coregistration_ms = t_coreg.elapsed().as_millis() as u64;

    // Recompute exact calibrated footprint & output WGS84 target grid across DEM min..max height
    // with safety margin so no swath corner is ever guillotine-clipped at row=0 / col=0 of OrthoGridSpec.
    let effective_pan_mode = if scene.pan.is_some() {
        cfg.pan_sharpen
    } else {
        PanSharpenMode::None
    };
    let use_pan = scene.pan.is_some() && effective_pan_mode != PanSharpenMode::None;

    let center_lon = 0.5 * (initial_fp.bbox[0] + initial_fp.bbox[2]);
    let center_lat = 0.5 * (initial_fp.bbox[1] + initial_fp.bbox[3]);
    let center_h = dem.sample_height(center_lon, center_lat);
    let mut dem_min_h = center_h;
    let mut dem_max_h = center_h;
    for &hv in &dem.data {
        let h64 = hv as f64;
        if h64.is_finite() {
            dem_min_h = dem_min_h.min(h64);
            dem_max_h = dem_max_h.max(h64);
        }
    }

    let primary_bundle = if use_pan {
        scene.pan.as_ref().unwrap_or(&scene.mss)
    } else {
        &scene.mss
    };
    let mut footprint = primary_bundle.rpc.estimate_footprint_and_bbox(
        primary_bundle.width,
        primary_bundle.height,
        center_h,
    )?;

    let target_gsd_m = cfg.target_gsd_m.unwrap_or_else(|| {
        scene
            .metadata
            .default_target_gsd_m(use_pan, footprint.estimated_gsd_m)
    });

    let union_bbox = |a: [f64; 4], b: [f64; 4]| -> [f64; 4] {
        [
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ]
    };
    let mss_fp_lo =
        scene
            .mss
            .rpc
            .estimate_footprint_and_bbox(scene.mss.width, scene.mss.height, dem_min_h)?;
    let mss_fp_hi =
        scene
            .mss
            .rpc
            .estimate_footprint_and_bbox(scene.mss.width, scene.mss.height, dem_max_h)?;
    let mss_env = union_bbox(mss_fp_lo.bbox, mss_fp_hi.bbox);

    let raw_grid_bbox = if let (true, Some(pan_b)) = (use_pan, scene.pan.as_ref()) {
        let pan_fp_lo =
            pan_b
                .rpc
                .estimate_footprint_and_bbox(pan_b.width, pan_b.height, dem_min_h)?;
        let pan_fp_hi =
            pan_b
                .rpc
                .estimate_footprint_and_bbox(pan_b.width, pan_b.height, dem_max_h)?;
        let pan_env = union_bbox(pan_fp_lo.bbox, pan_fp_hi.bbox);
        let inter = [
            mss_env[0].max(pan_env[0]),
            mss_env[1].max(pan_env[1]),
            mss_env[2].min(pan_env[2]),
            mss_env[3].min(pan_env[3]),
        ];
        if inter[2] > inter[0] && inter[3] > inter[1] {
            inter
        } else {
            union_bbox(mss_env, pan_env)
        }
    } else {
        mss_env
    };

    let center_lon = 0.5 * (raw_grid_bbox[0] + raw_grid_bbox[2]);
    let center_lat = 0.5 * (raw_grid_bbox[1] + raw_grid_bbox[3]);
    let cos_lat = center_lat.to_radians().cos().abs().max(0.1);
    let safety_pad_m = (32.0 * target_gsd_m).max(25.0);
    let pad_dlon = safety_pad_m / (111_320.0 * cos_lat);
    let pad_dlat = safety_pad_m / 111_132.0;
    let padded_grid_bbox = [
        (raw_grid_bbox[0] - pad_dlon).max(-180.0),
        (raw_grid_bbox[1] - pad_dlat).max(-89.999),
        (raw_grid_bbox[2] + pad_dlon).min(180.0),
        (raw_grid_bbox[3] + pad_dlat).min(89.999),
    ];

    let target_epsg = resolve_target_crs_epsg(&cfg.target_crs, center_lon, center_lat)?;
    let staging_epsg = if target_epsg == 4326 { 4326 } else { 4490 };

    let grid = OrthoGridSpec::from_bbox_and_gsd(
        padded_grid_bbox,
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

            let s6_report_step = (total_tiles / 12).max(1);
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
                if next_idx % s6_report_step == 0 {
                    let pct = 80.0 + (next_idx as f32 / total_tiles as f32) * 4.5;
                    on_progress(ProgressEvent {
                        event: "progress",
                        stage: "radiometric_and_gpu_overviews",
                        percent: (pct * 10.0).round() / 10.0,
                        message: format!(
                            "Auto-DOS 去雾增强与 1/2 金字塔采样 ({next_idx}/{total_tiles} 分块)"
                        ),
                    });
                }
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
        on_progress(ProgressEvent {
            event: "progress",
            stage: "radiometric_and_gpu_overviews",
            percent: 84.6,
            message: format!("正在下采样生成 16-bit 多光谱金字塔 1/4 层级 (基底 {l1_w}×{l1_h})"),
        });
        let l1 = PyramidLevel {
            factor: 2,
            width: l1_w,
            height: l1_h,
            pixels: level1_u16,
        };
        let mut report_u16_ds = |done: usize, total: usize, factor: i32, nw: usize, nh: usize| {
            let pct = 84.6 + (done as f32 / total.max(1) as f32) * 0.6;
            on_progress(ProgressEvent {
                event: "progress",
                stage: "radiometric_and_gpu_overviews",
                percent: (pct * 10.0).round() / 10.0,
                message: format!(
                    "已下采样生成 16-bit 多光谱金字塔 1/{factor} 层级 ({nw}×{nh} · {done}/{total})"
                ),
            });
        };
        let pyr = if let Some(ctx) = gpu_ctx.as_ref() {
            ctx.build_u16_4ch_pyramid_from_level1_with_progress(l1, &mut report_u16_ds)?
        } else {
            build_u16_4ch_pyramid_from_level1_cpu_with_progress(l1, &mut report_u16_ds)
        };
        analytic_staging.attach_gpu_overviews_u16_with_progress(&pyr, |frac, detail| {
            let pct = 85.2 + frac * 1.5;
            on_progress(ProgressEvent {
                event: "progress",
                stage: "radiometric_and_gpu_overviews",
                percent: (pct * 10.0).round() / 10.0,
                message: detail,
            });
        })?;
        pyr
    } else {
        Vec::new()
    };

    let ql_max_dim = cfg.quicklook_max_dim.max(256);
    let rgba_pyramid = if build_full_rgba && need_overviews {
        on_progress(ProgressEvent {
            event: "progress",
            stage: "radiometric_and_gpu_overviews",
            percent: 86.7,
            message: format!("正在下采样生成 8-bit 真彩色金字塔 1/4 层级 (基底 {l1_w}×{l1_h})"),
        });
        let rgba_l1 = PyramidLevel {
            factor: 2,
            width: l1_w,
            height: l1_h,
            pixels: level1_rgba,
        };
        let mut report_rgba_ds = |done: usize, total: usize, factor: i32, nw: usize, nh: usize| {
            let pct = 86.7 + (done as f32 / total.max(1) as f32) * 0.4;
            on_progress(ProgressEvent {
                event: "progress",
                stage: "radiometric_and_gpu_overviews",
                percent: (pct * 10.0).round() / 10.0,
                message: format!(
                    "已下采样生成 8-bit 真彩色金字塔 1/{factor} 层级 ({nw}×{nh} · {done}/{total})"
                ),
            });
        };
        let pyr = if let Some(ctx) = gpu_ctx.as_ref() {
            ctx.build_rgba8_pyramid_from_level1_with_progress(rgba_l1, &mut report_rgba_ds)?
        } else {
            build_rgba8_pyramid_from_level1_cpu_with_progress(rgba_l1, &mut report_rgba_ds)
        };
        if cfg.emit_visual_cog
            && let Some(vs) = visual_staging.as_mut()
        {
            vs.attach_gpu_overviews_rgba8_with_progress(&pyr, |frac, detail| {
                let pct = 87.1 + frac * 1.3;
                on_progress(ProgressEvent {
                    event: "progress",
                    stage: "radiometric_and_gpu_overviews",
                    percent: (pct * 10.0).round() / 10.0,
                    message: detail,
                });
            })?;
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

    // Refine scene `footprint` & `bbox` directly from the orthorectified valid-pixel mask so dual-camera
    // FOV differences (e.g. GF-7 PAN vs MSS) and raw L1A border nodata never leave a gap between footprint and COG pixels.
    if let Some(refined_fp) = refine_footprint_from_ortho_outputs(
        &u16_pyramid,
        &rgba_pyramid,
        &analytic_staging_path,
        &grid,
        footprint.estimated_gsd_m,
    ) {
        info!(
            scene = %scene.scene_name,
            old_bbox = ?footprint.bbox,
            new_bbox = ?refined_fp.bbox,
            area_km2 = format!("{:.2}", refined_fp.area_km2),
            "Refined scene footprint from actual orthorectified valid-pixel mask"
        );
        footprint = refined_fp;
    }

    let tag_input = CanglingCogTagInput {
        scene_id: &scene.scene_name,
        source_path: Some(&cfg.input_path),
        meta: &scene.metadata,
        footprint: &footprint,
        grid: &grid,
        target_epsg,
        dem: &dem,
        dem_path: effective_dem_path.as_deref(),
        ref_raster_path: effective_ref_path.as_deref(),
        coreg: coreg_report.as_ref(),
        pan_fusion: &pan_fusion,
        radiometric: &rad_model,
        compute_backend_used: &compute_backend_used,
        cog_compression: cfg.cog_compression,
    };

    on_progress(ProgressEvent {
        event: "progress",
        stage: "radiometric_and_gpu_overviews",
        percent: 88.5,
        message: "正在注入 CANGLING 扩展元数据 TAG 并刷盘 16-bit 多光谱暂存缓存".to_string(),
    });
    analytic_staging
        .apply_cangling_tags(&tag_input, true)
        .context("failed to write CANGLING GeoTIFF tags onto analytic staging dataset")?;
    analytic_staging.flush();
    if let Some(mut vs) = visual_staging {
        on_progress(ProgressEvent {
            event: "progress",
            stage: "radiometric_and_gpu_overviews",
            percent: 88.8,
            message: "正在注入 CANGLING 扩展元数据 TAG 并刷盘 8-bit 真彩色暂存缓存".to_string(),
        });
        vs.apply_cangling_tags(&tag_input, false)
            .context("failed to write CANGLING GeoTIFF tags onto visual staging dataset")?;
        vs.flush();
    }

    let comp_label = cfg.cog_compression.gdal_name();
    on_progress(ProgressEvent {
        event: "progress",
        stage: "encode_cog_and_quicklook",
        percent: 89.0,
        message: format!("正在使用 {comp_label} 压缩写出 16-bit 多光谱 analytic_cog.tif"),
    });

    let analytic_staging_bytes = fs::metadata(&analytic_staging_path)
        .map(|m| m.len())
        .unwrap_or(0);
    // ZSTD 16-bit PREDICTOR=2 typically compresses satellite imagery to ~25-40% of raw staging size
    let est_analytic_cog_bytes = (analytic_staging_bytes / 3).max(16 * 1024 * 1024);
    let analytic_cog_path = cfg.output_dir.join("analytic_cog.tif");
    transcode_staging_to_cog_with_progress(
        &analytic_staging_path,
        &analytic_cog_path,
        true,
        cfg.cog_compression,
        !u16_pyramid.is_empty(),
        target_epsg,
        grid.target_gsd_m,
        |written_bytes, elapsed_s| {
            let ratio = if written_bytes > 0 {
                (written_bytes as f32 / est_analytic_cog_bytes as f32).clamp(0.02, 0.96)
            } else {
                ((elapsed_s as f32) / 45.0).clamp(0.02, 0.85)
            };
            let pct = 89.0 + ratio * 4.8;
            let mb = written_bytes as f64 / (1024.0 * 1024.0);
            on_progress(ProgressEvent {
                event: "progress",
                stage: "encode_cog_and_quicklook",
                percent: (pct * 10.0).round() / 10.0,
                message: if written_bytes > 0 {
                    format!(
                        "正在压缩写出 16-bit analytic_cog.tif (已写出 {mb:.0} MB · {elapsed_s:.0}s)"
                    )
                } else {
                    format!("正在压缩重排 16-bit analytic_cog.tif ({elapsed_s:.0}s)")
                },
            });
        },
    )?;

    on_progress(ProgressEvent {
        event: "progress",
        stage: "encode_cog_and_quicklook",
        percent: 94.0,
        message: if cfg.emit_visual_cog {
            format!("16-bit 分析 COG 已完成，正在使用 {comp_label} 压缩写出 8-bit visual_cog.tif")
        } else {
            "16-bit 分析 COG 已完成，正在导出透明 WebP 快视图与单页 HTML 精度报告".to_string()
        },
    });

    let visual_cog_path = cfg.output_dir.join("visual_cog.tif");
    if cfg.emit_visual_cog {
        let visual_staging_bytes = fs::metadata(&visual_staging_path)
            .map(|m| m.len())
            .unwrap_or(0);
        let est_visual_cog_bytes = (visual_staging_bytes / 3).max(8 * 1024 * 1024);
        transcode_staging_to_cog_with_progress(
            &visual_staging_path,
            &visual_cog_path,
            false,
            cfg.cog_compression,
            need_overviews && !rgba_pyramid.is_empty(),
            target_epsg,
            grid.target_gsd_m,
            |written_bytes, elapsed_s| {
                let ratio = if written_bytes > 0 {
                    (written_bytes as f32 / est_visual_cog_bytes as f32).clamp(0.02, 0.96)
                } else {
                    ((elapsed_s as f32) / 30.0).clamp(0.02, 0.85)
                };
                let pct = 94.0 + ratio * 4.2;
                let mb = written_bytes as f64 / (1024.0 * 1024.0);
                on_progress(ProgressEvent {
                    event: "progress",
                    stage: "encode_cog_and_quicklook",
                    percent: (pct * 10.0).round() / 10.0,
                    message: if written_bytes > 0 {
                        format!(
                            "正在压缩写出 8-bit visual_cog.tif (已写出 {mb:.0} MB · {elapsed_s:.0}s)"
                        )
                    } else {
                        format!("正在压缩重排 8-bit visual_cog.tif ({elapsed_s:.0}s)")
                    },
                });
            },
        )?;
        on_progress(ProgressEvent {
            event: "progress",
            stage: "encode_cog_and_quicklook",
            percent: 98.5,
            message: "双轨 COG 已写出，正在导出透明 WebP 快视图与单页 HTML 精度报告".to_string(),
        });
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
        dem_path: effective_dem_path.as_deref(),
        ref_raster_path: effective_ref_path.as_deref(),
        coregistration: coreg_report.as_ref(),
        ref_skip_reason: ref_skip_reason.as_deref(),
        pan_sharpen_mode: pan_fusion.mode,
        radiometric_mode: rad_model.mode,
        cog_compression: cfg.cog_compression,
        emit_visual_cog: cfg.emit_visual_cog,
        compute_backend_used: &compute_backend_used,
        total_ms,
    });
    let accuracy_json_path = cfg.output_dir.join("accuracy_report.json");
    let accuracy_md_path = cfg.output_dir.join("accuracy_report.md");
    let accuracy_html_path = cfg.output_dir.join("accuracy_report.html");
    write_accuracy_report_files(&accuracy_json_path, &accuracy_md_path, &accuracy_report)?;
    write_accuracy_report_html(&accuracy_html_path, &accuracy_report, Some(&quicklook_path))?;

    let mut assets = Vec::new();
    assets.push(describe_asset("analytic", &analytic_cog_path)?);
    if cfg.emit_visual_cog {
        assets.push(describe_asset("visual", &visual_cog_path)?);
    }
    assets.push(describe_asset("thumbnail", &quicklook_path)?);
    assets.push(describe_asset("stac_item", &stac_path)?);
    assets.push(describe_asset("accuracy_report_html", &accuracy_html_path)?);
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

fn snap_footprint_corners_to_level0(
    coarse_ring: &[[f64; 2]],
    analytic_staging_path: &Path,
    grid: &OrthoGridSpec,
    overview_scale: f64,
) -> Vec<[f64; 2]> {
    let Ok(ds) = Dataset::open(analytic_staging_path) else {
        return coarse_ring.to_vec();
    };
    let (full_w, full_h) = ds.raster_size();
    if full_w < 16 || full_h < 16 || coarse_ring.len() < 3 {
        return coarse_ring.to_vec();
    }
    let check_bands = ds.raster_count().clamp(1, 4);
    let half_win = ((overview_scale * 3.5).round() as isize).clamp(48, 160);
    let min_edge_px = overview_scale.max(1.0) * 8.0;

    let to_l0 = |g: [f64; 2]| -> (f64, f64) {
        (
            (g[0] - grid.origin_lon) / grid.pixel_dlon,
            (grid.origin_lat - g[1]) / grid.pixel_dlat,
        )
    };

    let n = coarse_ring.len();
    let mut refined = Vec::with_capacity(n);
    for idx in 0..n {
        let prev_g = coarse_ring[(idx + n - 1) % n];
        let cur_g = coarse_ring[idx];
        let next_g = coarse_ring[(idx + 1) % n];
        let p_prev = to_l0(prev_g);
        let p_cur = to_l0(cur_g);
        let p_next = to_l0(next_g);
        let (u1x, u1y) = (p_cur.0 - p_prev.0, p_cur.1 - p_prev.1);
        let l1 = u1x.hypot(u1y);
        let (u2x, u2y) = (p_cur.0 - p_next.0, p_cur.1 - p_next.1);
        let l2 = u2x.hypot(u2y);
        if l1 < min_edge_px || l2 < min_edge_px {
            refined.push(cur_g);
            continue;
        }
        let (u1x, u1y) = (u1x / l1, u1y / l1);
        let (u2x, u2y) = (u2x / l2, u2y / l2);
        let (bx, by) = (u1x + u2x, u1y + u2y);
        let bl = bx.hypot(by);
        // Only snap genuine macro corners (turn angle >= ~44 deg)
        if bl < 0.75 {
            refined.push(cur_g);
            continue;
        }
        let (bx, by) = (bx / bl, by / bl);

        let wx0 = (p_cur.0.round() as isize - half_win).clamp(0, (full_w - 1) as isize);
        let wy0 = (p_cur.1.round() as isize - half_win).clamp(0, (full_h - 1) as isize);
        let wx1 = (wx0 + 2 * half_win).min(full_w as isize);
        let wy1 = (wy0 + 2 * half_win).min(full_h as isize);
        let ww = (wx1 - wx0).max(0) as usize;
        let wh = (wy1 - wy0).max(0) as usize;
        if ww < 8 || wh < 8 {
            refined.push(cur_g);
            continue;
        }

        let mut win_mask = vec![false; ww * wh];
        let mut read_ok = false;
        for b in 1..=check_bands {
            if let Ok(rb) = ds.rasterband(b)
                && let Ok(buf) = rb.read_as::<u16>((wx0, wy0), (ww, wh), (ww, wh), None)
            {
                read_ok = true;
                for (m, &v) in win_mask.iter_mut().zip(buf.data().iter()) {
                    if v > 0 {
                        *m = true;
                    }
                }
            }
        }
        if !read_ok {
            refined.push(cur_g);
            continue;
        }

        let mut best_score = f64::NEG_INFINITY;
        let mut best_xy: Option<(f64, f64)> = None;
        for ly in 0..wh {
            let ro = ly * ww;
            for lx in 0..ww {
                if !win_mask[ro + lx] {
                    continue;
                }
                let mut nc = 0u8;
                for ny in ly.saturating_sub(1)..=(ly + 1).min(wh - 1) {
                    let nro = ny * ww;
                    for nx in lx.saturating_sub(1)..=(lx + 1).min(ww - 1) {
                        if (nx != lx || ny != ly) && win_mask[nro + nx] {
                            nc += 1;
                        }
                    }
                }
                if nc < 2 {
                    continue;
                }
                let ox = (wx0 as f64) + (lx as f64) + if bx >= 0.0 { 1.0 } else { 0.0 };
                let oy = (wy0 as f64) + (ly as f64) + if by >= 0.0 { 1.0 } else { 0.0 };
                let score = ox * bx + oy * by;
                if score > best_score {
                    best_score = score;
                    best_xy = Some((ox, oy));
                }
            }
        }

        if let Some((ox, oy)) = best_xy {
            refined.push([
                grid.origin_lon + ox * grid.pixel_dlon,
                grid.origin_lat - oy * grid.pixel_dlat,
            ]);
        } else {
            refined.push(cur_g);
        }
    }
    refined
}

fn refine_footprint_from_ortho_outputs(
    u16_pyramid: &[PyramidLevel<u16>],
    rgba_pyramid: &[PyramidLevel<u8>],
    analytic_staging_path: &Path,
    grid: &OrthoGridSpec,
    estimated_gsd_m: f64,
) -> Option<FootprintSummary> {
    let level_bbox = |factor: i32, w: usize, h: usize| -> [f64; 4] {
        let f = (factor.max(1)) as f64;
        let dx = grid.pixel_dlon * f;
        let dy = grid.pixel_dlat * f;
        [
            grid.origin_lon,
            grid.origin_lat - (h as f64) * dy,
            grid.origin_lon + (w as f64) * dx,
            grid.origin_lat,
        ]
    };

    // Prefer 8-bit RGBA pyramid 50%-coverage alpha contour (`alpha >= 128`) first so averaged
    // downsampled edges never bloat outward by an entire overview block, then snap corners at Level-0.
    if let Some(lvl) = rgba_pyramid
        .iter()
        .find(|l| l.width.max(l.height) <= 2048 && l.width >= 16 && l.height >= 16)
        .or_else(|| rgba_pyramid.last())
    {
        let px_count = lvl.width.saturating_mul(lvl.height);
        if lvl.pixels.len() >= px_count * 4 {
            let mask: Vec<bool> = (0..px_count)
                .map(|i| lvl.pixels[i * 4 + 3] >= 128)
                .collect();
            if let Some(coarse) = extract_coarse_footprint_ring_from_mask(
                &mask,
                lvl.width,
                lvl.height,
                level_bbox(lvl.factor, lvl.width, lvl.height),
            ) {
                let snapped = snap_footprint_corners_to_level0(
                    &coarse,
                    analytic_staging_path,
                    grid,
                    lvl.factor.max(1) as f64,
                );
                if let Some(fp) = finalize_footprint_ring(&snapped, estimated_gsd_m) {
                    return Some(fp);
                }
            }
        }
    }

    if let Some(lvl) = u16_pyramid
        .iter()
        .find(|l| l.width.max(l.height) <= 2048 && l.width >= 16 && l.height >= 16)
        .or_else(|| u16_pyramid.last())
    {
        let px_count = lvl.width.saturating_mul(lvl.height);
        if lvl.pixels.len() >= px_count * 4 {
            let mask: Vec<bool> = (0..px_count)
                .map(|i| {
                    let b = i * 4;
                    lvl.pixels[b] > 0
                        || lvl.pixels[b + 1] > 0
                        || lvl.pixels[b + 2] > 0
                        || lvl.pixels[b + 3] > 0
                })
                .collect();
            if let Some(coarse) = extract_coarse_footprint_ring_from_mask(
                &mask,
                lvl.width,
                lvl.height,
                level_bbox(lvl.factor, lvl.width, lvl.height),
            ) {
                let snapped = snap_footprint_corners_to_level0(
                    &coarse,
                    analytic_staging_path,
                    grid,
                    lvl.factor.max(1) as f64,
                );
                if let Some(fp) = finalize_footprint_ring(&snapped, estimated_gsd_m) {
                    return Some(fp);
                }
            }
        }
    }

    // Small-scene fallback (< 512 px without overviews): sample band 1..=min(4, count) directly from analytic_staging
    let ds = Dataset::open(analytic_staging_path).ok()?;
    let (sw, sh) = ds.raster_size();
    if sw < 4 || sh < 4 {
        return None;
    }
    let max_dim = 1024usize;
    let (mw, mh) = if sw.max(sh) > max_dim {
        if sw >= sh {
            (max_dim, ((sh * max_dim) / sw).max(4))
        } else {
            (((sw * max_dim) / sh).max(4), max_dim)
        }
    } else {
        (sw, sh)
    };
    let mut mask = vec![false; mw * mh];
    let check_bands = ds.raster_count().clamp(1, 4);
    for b in 1..=check_bands {
        if let Ok(rb) = ds.rasterband(b)
            && let Ok(buf) = rb.read_as::<u16>((0, 0), (sw, sh), (mw, mh), None)
        {
            for (m, &v) in mask.iter_mut().zip(buf.data().iter()) {
                if v > 0 {
                    *m = true;
                }
            }
        }
    }
    let full_bbox = [
        grid.origin_lon,
        grid.origin_lat - (grid.height as f64) * grid.pixel_dlat,
        grid.origin_lon + (grid.width as f64) * grid.pixel_dlon,
        grid.origin_lat,
    ];
    extract_valid_footprint_from_mask(&mask, mw, mh, full_bbox, estimated_gsd_m)
}
