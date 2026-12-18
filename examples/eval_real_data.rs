use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use gdal::raster::{Buffer, RasterCreationOptions, ResampleAlg};
use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};
use gdal::{Dataset, DriverManager};
use serde::Serialize;

use cangling_data::cpu_kernel::process_tile_cpu;
use cangling_data::dem::DemGrid;
use cangling_data::gpu::GpuPreprocessor;
use cangling_data::kernel_types::{
    CogCompression, ComputeDevicePreference, OrthoGridSpec, PanFusionModel, PanSharpenMode,
    SourceWindow,
};
use cangling_data::pipeline::{PreprocessConfig, StageTimingsMs, run_preprocess_pipeline};
use cangling_data::radiometric::RadiometricMode;
use cangling_data::rpc::{RpcModel, geodesic_distance_m};

#[derive(Debug, Serialize)]
struct DirectGeotiffEval {
    dataset_name: String,
    source_crs: String,
    source_dims: [usize; 2],
    output_dims: [usize; 2],
    rpc_fit_rmse_mm: f64,
    rpc_fit_max_mm: f64,
    gpu_cpu_exact_match_pct: f64,
    gpu_cpu_mean_abs_diff_dn: f64,
    gpu_timings_ms: StageTimingsMs,
    cpu_timings_ms: StageTimingsMs,
}

#[derive(Debug, Serialize)]
struct CrossSensorCalibrationCase {
    case_name: String,
    injected_shift_mss_px: [f64; 2],
    injected_shift_pan_px: [f64; 2],
    true_initial_ground_error_m: f64,
    candidates_tested: usize,
    matched_tie_points: usize,
    ransac_inliers: usize,
    coreg_runtime_ms: u64,
    independent_checkpoint_rmse_before_m: f64,
    independent_checkpoint_rmse_after_m: f64,
    independent_checkpoint_ce90_after_m: f64,
    independent_checkpoint_max_after_m: f64,
    residual_pan_px: f64,
    residual_landsat_ref_px: f64,
}

#[derive(Debug, Serialize)]
struct PanSharpenQualityEval {
    mode: String,
    valid_pixels_compared: u64,
    psnr_db: f64,
    pearson_cc_mean: f64,
    pearson_cc_per_band: [f64; 4],
    sam_deg: f64,
    ergas: f64,
}

#[derive(Debug, Serialize)]
struct FullSceneThroughputEval {
    scene_description: String,
    pan_input_dims: [usize; 2],
    mss_input_dims: [usize; 2],
    ortho_output_dims: [usize; 2],
    output_megapixels: f64,
    output_band_samples_millions: f64,
    tile_size: usize,
    pure_kernel_2048_gpu_ms: f64,
    pure_kernel_2048_cpu_ms: f64,
    pure_kernel_gpu_mpix_per_s: f64,
    pure_kernel_cpu_mpix_per_s: f64,
    pure_kernel_speedup_x: f64,
    e2e_gpu_timings_ms: StageTimingsMs,
    e2e_cpu_timings_ms: StageTimingsMs,
    e2e_ortho_stage_speedup_x: f64,
    analytic_cog_size_mb: f64,
    visual_cog_size_mb: f64,
    quicklook_webp_size_kb: f64,
}

#[derive(Debug, Serialize)]
struct FullBenchmarkSummary {
    host_cpu: String,
    host_cpu_threads: usize,
    host_gpu: String,
    direct_geotiff_eval: DirectGeotiffEval,
    cross_sensor_coreg_cases: Vec<CrossSensorCalibrationCase>,
    pansharpen_quality: Vec<PanSharpenQualityEval>,
    full_scene_throughput: FullSceneThroughputEval,
}

fn main() -> Result<()> {
    let work_root = PathBuf::from("/zjs/satway/dev/cangling-data/test-data/real-eval");
    if work_root.exists() {
        fs::remove_dir_all(&work_root)?;
    }
    fs::create_dir_all(&work_root)?;

    eprintln!(
        "=== [1/4] Evaluating Direct Projected Real GeoTIFF (Los Angeles Port, Sentinel-2C 10m) ==="
    );
    let direct_eval = eval_direct_la_port(&work_root)?;

    eprintln!(
        "=== [2/4] Evaluating Cross-Satellite / Cross-Date / Cross-UTM-Zone Position Calibration (Xinyang Sentinel-2 10m vs Landsat-9 30m) ==="
    );
    let (coreg_cases, ps_quality) = eval_xinyang_cross_sensor_and_pansharpen(&work_root)?;

    eprintln!(
        "=== [3/4] Evaluating Full-Scene 120-Megapixel (10980x10980) GPU vs 32-Thread CPU Throughput ==="
    );
    let full_throughput = eval_full_scene_120mp(&work_root)?;

    let gpu_name = GpuPreprocessor::try_new()
        .map(|g| format!("{} ({})", g.adapter_summary.name, g.adapter_summary.backend))
        .unwrap_or_else(|_| "Unavailable".to_string());

    let summary = FullBenchmarkSummary {
        host_cpu: "Intel(R) Core(TM) i9-14900HX".to_string(),
        host_cpu_threads: rayon::current_num_threads(),
        host_gpu: gpu_name,
        direct_geotiff_eval: direct_eval,
        cross_sensor_coreg_cases: coreg_cases,
        pansharpen_quality: ps_quality,
        full_scene_throughput: full_throughput,
    };

    let json_out = serde_json::to_string_pretty(&summary)?;
    let report_json_path = work_root.join("real_data_eval_summary.json");
    fs::write(&report_json_path, &json_out)?;
    println!("{json_out}");

    Ok(())
}

/// Test 1: Direct processing of `~/data/geonemo-sample/products/los-angeles-port-20261004-rgb.tif`
fn eval_direct_la_port(work_root: &Path) -> Result<DirectGeotiffEval> {
    let src_tif =
        Path::new("/zjs/satway/data/geonemo-sample/products/los-angeles-port-20261004-rgb.tif");
    let ds = Dataset::open(src_tif).context("open LA port GeoTIFF")?;
    let (sw, sh) = ds.raster_size();
    let gt = ds.geo_transform()?;
    let mut srs = ds.spatial_ref()?;
    srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    let mut wgs84 = SpatialRef::from_epsg(4326)?;
    wgs84.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    let to_wgs84 = CoordTransform::new(&srs, &wgs84)?;

    let rpc =
        RpcModel::from_georeferenced_dataset(&ds)?.context("fit quadratic RPC00B to EPSG:32611")?;

    // Check quadratic RPC00B fit accuracy at 16x16 dense checkpoints (off the 9x9 fitting nodes)
    let mut sq_err_mm = 0.0_f64;
    let mut max_err_mm = 0.0_f64;
    let mut cnt = 0usize;
    for gy in 0..16 {
        let line = ((gy as f64 + 0.37) / 16.0) * (sh - 1) as f64;
        for gx in 0..16 {
            let samp = ((gx as f64 + 0.63) / 16.0) * (sw - 1) as f64;
            let px = samp + 0.5;
            let py = line + 0.5;
            let mut xs = [gt[0] + px * gt[1] + py * gt[2]];
            let mut ys = [gt[3] + px * gt[4] + py * gt[5]];
            let mut zs = [0.0];
            to_wgs84.transform_coords(&mut xs, &mut ys, &mut zs)?;
            let (s_est, l_est) = rpc.ground_to_image(xs[0], ys[0], 150.0);
            let err_px = (s_est - samp).hypot(l_est - line);
            let err_mm = err_px * 10_000.0; // 10m pixel = 10,000 mm
            sq_err_mm += err_mm * err_mm;
            max_err_mm = max_err_mm.max(err_mm);
            cnt += 1;
        }
    }
    let rpc_fit_rmse_mm = (sq_err_mm / cnt as f64).sqrt();

    let scene_dir = work_root.join("la_port_input");
    fs::create_dir_all(&scene_dir)?;
    std::os::unix::fs::symlink(src_tif, scene_dir.join("LA_PORT_S2C_20261004-MSS1.tif"))?;

    let out_gpu = work_root.join("la_port_out_gpu");
    let out_cpu = work_root.join("la_port_out_cpu");

    let cfg_gpu = PreprocessConfig {
        input_path: scene_dir.clone(),
        output_dir: out_gpu.clone(),
        dem_path: None,
        ref_raster_path: None,
        device: ComputeDevicePreference::Gpu,
        pan_sharpen: PanSharpenMode::None,
        radiometric: RadiometricMode::AutoDos,
        cog_compression: CogCompression::Zstd,
        target_crs: "EPSG:4490".to_string(),
        target_gsd_m: Some(10.0),
        tile_size: 2048,
        emit_visual_cog: true,
        quicklook_max_dim: 1024,
    };
    let rep_gpu = run_preprocess_pipeline(&cfg_gpu, |_| {})?;

    let cfg_cpu = PreprocessConfig {
        output_dir: out_cpu.clone(),
        device: ComputeDevicePreference::Cpu,
        ..cfg_gpu
    };
    let rep_cpu = run_preprocess_pipeline(&cfg_cpu, |_| {})?;

    let (exact_pct, mean_diff) = compare_u16_cogs(
        &out_gpu.join("analytic_cog.tif"),
        &out_cpu.join("analytic_cog.tif"),
    )?;

    Ok(DirectGeotiffEval {
        dataset_name: "los-angeles-port-20261004-rgb.tif (Sentinel-2C L2A Real Port Crop)"
            .to_string(),
        source_crs: "EPSG:32611 (WGS 84 / UTM zone 11N)".to_string(),
        source_dims: [sw, sh],
        output_dims: [rep_gpu.output_grid.width, rep_gpu.output_grid.height],
        rpc_fit_rmse_mm,
        rpc_fit_max_mm: max_err_mm,
        gpu_cpu_exact_match_pct: exact_pct,
        gpu_cpu_mean_abs_diff_dn: mean_diff,
        gpu_timings_ms: rep_gpu.timings_ms,
        cpu_timings_ms: rep_cpu.timings_ms,
    })
}

/// Test 2: Real Xinyang Sentinel-2 (2024-08-31, UTM 49N, 10m) vs Real Landsat-9 (2024-08-22, UTM 50N, 30m)
/// Cross-Sensor, Cross-Date, Cross-Projection Position Calibration + 4-Band Pan-Sharpening Fidelity
fn eval_xinyang_cross_sensor_and_pansharpen(
    work_root: &Path,
) -> Result<(Vec<CrossSensorCalibrationCase>, Vec<PanSharpenQualityEval>)> {
    let s2_root = Path::new(
        "/zjs/satway/data/cis-satellite-evaluation/20261203-xinyang/xinyang/raw/sentinel2/L2A/2024/08/31/91a80c4b3e3c7816af8d744d65151edf8bdb6de441000cbaa5a6a70d9bb573f1/67addc3793a60a8e5da5b598/source",
    );
    let lc09_red = Path::new(
        "/zjs/satway/data/cis-satellite-evaluation/20261203-xinyang/xinyang/raw/landsat/C2-L2/2024/08/22/4b45d4fe4a52d7a789fb840a435e759f8c54a7b3f8e72a6fc3e767294587a5fd/bdc6bb6099d87b0643c518c4/source/red/LC09_L2SP_123038_20240822_20240823_02_T1_SR_B4.TIF",
    );

    let b02_ds = Dataset::open(s2_root.join("blue/B02.tif"))?;
    let b03_ds = Dataset::open(s2_root.join("green/B03.tif"))?;
    let b04_ds = Dataset::open(s2_root.join("red/B04.tif"))?;
    let b08_ds = Dataset::open(s2_root.join("nir/B08.tif"))?;

    // Valid eastern swath strip of MGRS 49SGR over Xinyang: col [8160..10960] (2800 px = 28 km), row [3200..7200] (4000 px = 40 km)
    let crop_x0: isize = 8160;
    let crop_y0: isize = 3200;
    let pan_w: usize = 2800;
    let pan_h: usize = 4000;
    let mss_w: usize = pan_w / 4; // 700 px @ 40m
    let mss_h: usize = pan_h / 4; // 1000 px @ 40m

    let s2_gt = b04_ds.geo_transform()?;
    let s2_srs = b04_ds.spatial_ref()?;

    // Read real 10m bands for the 28km x 40km Xinyang swath
    let b02_10m = b02_ds.rasterband(1)?.read_as::<u16>(
        (crop_x0, crop_y0),
        (pan_w, pan_h),
        (pan_w, pan_h),
        None,
    )?;
    let b03_10m = b03_ds.rasterband(1)?.read_as::<u16>(
        (crop_x0, crop_y0),
        (pan_w, pan_h),
        (pan_w, pan_h),
        None,
    )?;
    let b04_10m = b04_ds.rasterband(1)?.read_as::<u16>(
        (crop_x0, crop_y0),
        (pan_w, pan_h),
        (pan_w, pan_h),
        None,
    )?;
    let b08_10m = b08_ds.rasterband(1)?.read_as::<u16>(
        (crop_x0, crop_y0),
        (pan_w, pan_h),
        (pan_w, pan_h),
        None,
    )?;

    // Build ground-truth 10m 4-band GeoTIFF (for exact pan-sharpening PSNR/SAM/ERGAS evaluation)
    // and unreferenced L1A PAN (10m) + 4x box-downsampled MSS (40m) TIFFs
    let gt_10m_4b_dir = work_root.join("xinyang_gt_10m_input");
    fs::create_dir_all(&gt_10m_4b_dir)?;
    let gt_10m_4b_path = gt_10m_4b_dir.join("XINYANG_GT-MSS1.tif");
    let crop_gt_pan = [
        s2_gt[0] + crop_x0 as f64 * s2_gt[1],
        s2_gt[1],
        0.0,
        s2_gt[3] + crop_y0 as f64 * s2_gt[5],
        0.0,
        s2_gt[5],
    ];
    let crop_gt_mss = [
        crop_gt_pan[0],
        crop_gt_pan[1] * 4.0,
        0.0,
        crop_gt_pan[3],
        0.0,
        crop_gt_pan[5] * 4.0,
    ];

    let driver = DriverManager::get_driver_by_name("GTiff")?;
    let lzw_opts = RasterCreationOptions::from_iter(["TILED=YES", "COMPRESS=LZW"]);

    let pan_true_rpc: RpcModel;
    let mss_true_rpc: RpcModel;
    {
        let mut gt_ds = driver.create_with_band_type_with_options::<u16, _>(
            &gt_10m_4b_path,
            pan_w,
            pan_h,
            4,
            &lzw_opts,
        )?;
        gt_ds.set_geo_transform(&crop_gt_pan)?;
        gt_ds.set_spatial_ref(&s2_srs)?;
        for (idx, src) in [
            (1, b02_10m.data()),
            (2, b03_10m.data()),
            (3, b04_10m.data()),
            (4, b08_10m.data()),
        ] {
            let mut buf = Buffer::new((pan_w, pan_h), src.to_vec());
            gt_ds
                .rasterband(idx)?
                .write((0, 0), (pan_w, pan_h), &mut buf)?;
        }
        gt_ds.flush_cache().ok();
        pan_true_rpc = RpcModel::from_georeferenced_dataset(&gt_ds)?.unwrap();
    }

    // Build temporary georeferenced 40m MSS just to extract its exact true RPC, then write raw L1A files without CRS
    let base_l1a_dir = work_root.join("xinyang_l1a_base");
    fs::create_dir_all(&base_l1a_dir)?;
    let raw_mss_path = base_l1a_dir.join("GF_XINYANG_20240831-MSS1.tiff");
    let raw_pan_path = base_l1a_dir.join("GF_XINYANG_20240831-PAN1.tiff");
    {
        let tmp_mss_georef = work_root.join("tmp_mss_georef.tif");
        let mut tmp_ds =
            driver.create_with_band_type::<u16, _>(&tmp_mss_georef, mss_w, mss_h, 1)?;
        tmp_ds.set_geo_transform(&crop_gt_mss)?;
        tmp_ds.set_spatial_ref(&s2_srs)?;
        mss_true_rpc = RpcModel::from_georeferenced_dataset(&tmp_ds)?.unwrap();
        drop(tmp_ds);
        fs::remove_file(&tmp_mss_georef).ok();

        // Write raw L1A 4-band MSS (4x4 average downsampling simulating real 1:4 PMS resolution ratio)
        let mut mss_ds = driver.create_with_band_type_with_options::<u16, _>(
            &raw_mss_path,
            mss_w,
            mss_h,
            4,
            &lzw_opts,
        )?;
        for (b_idx, band_10m) in [
            (1, b02_10m.data()),
            (2, b03_10m.data()),
            (3, b04_10m.data()),
            (4, b08_10m.data()),
        ] {
            let mut low = vec![0u16; mss_w * mss_h];
            for mr in 0..mss_h {
                for mc in 0..mss_w {
                    let mut sum = 0u32;
                    let mut nz = 0u32;
                    for dy in 0..4 {
                        let row_off = (mr * 4 + dy) * pan_w + mc * 4;
                        for dx in 0..4 {
                            let v = band_10m[row_off + dx];
                            if v > 0 {
                                sum += v as u32;
                                nz += 1;
                            }
                        }
                    }
                    low[mr * mss_w + mc] = if nz == 16 { (sum / 16) as u16 } else { 0 };
                }
            }
            let mut buf = Buffer::new((mss_w, mss_h), low);
            mss_ds
                .rasterband(b_idx)?
                .write((0, 0), (mss_w, mss_h), &mut buf)?;
        }
        mss_ds.flush_cache().ok();

        // Write raw L1A 1-band 10m PAN (realistic PMS 500-850nm spectral response from real B02/B03/B04/B08)
        let mut pan_ds = driver.create_with_band_type_with_options::<u16, _>(
            &raw_pan_path,
            pan_w,
            pan_h,
            1,
            &lzw_opts,
        )?;
        let mut pan_vec = vec![0u16; pan_w * pan_h];
        for (i, slot) in pan_vec.iter_mut().enumerate() {
            let b = b02_10m.data()[i] as f64;
            let g = b03_10m.data()[i] as f64;
            let r = b04_10m.data()[i] as f64;
            let n = b08_10m.data()[i] as f64;
            if b > 0.0 && g > 0.0 && r > 0.0 && n > 0.0 {
                *slot = (0.12 * b + 0.32 * g + 0.34 * r + 0.22 * n)
                    .round()
                    .clamp(1.0, 65535.0) as u16;
            }
        }
        let mut pbuf = Buffer::new((pan_w, pan_h), pan_vec);
        pan_ds
            .rasterband(1)?
            .write((0, 0), (pan_w, pan_h), &mut pbuf)?;
        pan_ds.flush_cache().ok();
    }

    // Test 3 orbital offset cases against REAL Landsat-9 2024-08-22 (30m, UTM 50N)
    let shift_cases = [
        ("Case-A (Moderate ~160m orbital bias)", [3.2_f64, -2.4_f64]),
        ("Case-B (Large ~362m orbital bias)", [7.4_f64, -5.2_f64]),
        ("Case-C (Severe ~523m orbital bias)", [10.5_f64, -7.8_f64]),
    ];

    let mut coreg_results = Vec::new();
    let mut calibrated_zero_grid_out: Option<PathBuf> = None;

    for (case_idx, (label, mss_shift)) in shift_cases.iter().enumerate() {
        let pan_shift = [mss_shift[0] * 4.0, mss_shift[1] * 4.0];
        let case_in = work_root.join(format!("xinyang_case_{case_idx}_in"));
        let case_out = work_root.join(format!("xinyang_case_{case_idx}_out"));
        fs::create_dir_all(&case_in)?;

        std::os::unix::fs::symlink(&raw_mss_path, case_in.join("GF_XINYANG-MSS1.tiff"))?;
        std::os::unix::fs::symlink(&raw_pan_path, case_in.join("GF_XINYANG-PAN1.tiff"))?;

        // Perturb the nominal RPB lineOffset/sampOffset by -shift so raw_rpc + (+shift) == true_rpc!
        let mut perturbed_mss_rpc = mss_true_rpc.clone();
        perturbed_mss_rpc.samp_off -= mss_shift[0];
        perturbed_mss_rpc.line_off -= mss_shift[1];

        let mut perturbed_pan_rpc = pan_true_rpc.clone();
        perturbed_pan_rpc.samp_off -= pan_shift[0];
        perturbed_pan_rpc.line_off -= pan_shift[1];

        fs::write(
            case_in.join("GF_XINYANG-MSS1.rpb"),
            perturbed_mss_rpc.to_rpb_string("GF1", "Multi"),
        )?;
        fs::write(
            case_in.join("GF_XINYANG-PAN1.rpb"),
            perturbed_pan_rpc.to_rpb_string("GF1", "Panchromatic"),
        )?;
        fs::write(
            case_in.join("GF_XINYANG-MSS1.xml"),
            r#"<ProductMetaData><SatelliteID>GF1</SatelliteID><SensorID>PMS1</SensorID><CenterTime>2024-08-31 03:09:11</CenterTime><ProductLevel>LEVEL1A</ProductLevel><ImageGSD>40.0</ImageGSD><CloudPercent>15.2</CloudPercent></ProductMetaData>"#,
        )?;

        let cfg = PreprocessConfig {
            input_path: case_in,
            output_dir: case_out.clone(),
            dem_path: None,
            ref_raster_path: Some(lc09_red.to_path_buf()),
            device: ComputeDevicePreference::Gpu,
            pan_sharpen: PanSharpenMode::GramSchmidt,
            radiometric: RadiometricMode::LinearStretch,
            cog_compression: CogCompression::Zstd,
            target_crs: "EPSG:4490".to_string(),
            target_gsd_m: Some(10.0),
            tile_size: 2048,
            emit_visual_cog: false,
            quicklook_max_dim: 512,
        };
        let rep = run_preprocess_pipeline(&cfg, |_| {})?;
        let cr = rep.coregistration.as_ref().unwrap();

        // Evaluate 10x10 = 100 independent ground-truth checkpoints across the 28km x 40km swath!
        let mut calibrated_mss_rpc = perturbed_mss_rpc.clone();
        calibrated_mss_rpc.affine = cr.mss_affine;

        let mut errs_before_m = Vec::with_capacity(100);
        let mut errs_after_m = Vec::with_capacity(100);
        for gy in 0..10 {
            let l_true = ((gy as f64 + 0.5) / 10.0) * (mss_h - 1) as f64;
            for gx in 0..10 {
                let s_true = ((gx as f64 + 0.5) / 10.0) * (mss_w - 1) as f64;
                let (lon_gt, lat_gt) = mss_true_rpc.image_to_ground(s_true, l_true, 150.0)?;
                let (lon_uncal, lat_uncal) =
                    perturbed_mss_rpc.image_to_ground(s_true, l_true, 150.0)?;
                let (lon_cal, lat_cal) =
                    calibrated_mss_rpc.image_to_ground(s_true, l_true, 150.0)?;

                errs_before_m.push(geodesic_distance_m(lon_gt, lat_gt, lon_uncal, lat_uncal));
                errs_after_m.push(geodesic_distance_m(lon_gt, lat_gt, lon_cal, lat_cal));
            }
        }
        let rmse_before =
            (errs_before_m.iter().map(|e| e * e).sum::<f64>() / errs_before_m.len() as f64).sqrt();
        let rmse_after =
            (errs_after_m.iter().map(|e| e * e).sum::<f64>() / errs_after_m.len() as f64).sqrt();
        errs_after_m.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ce90_after = errs_after_m[(errs_after_m.len() * 90) / 100];
        let max_after = *errs_after_m.last().unwrap();

        coreg_results.push(CrossSensorCalibrationCase {
            case_name: label.to_string(),
            injected_shift_mss_px: *mss_shift,
            injected_shift_pan_px: pan_shift,
            true_initial_ground_error_m: (mss_shift[0] * 40.0).hypot(mss_shift[1] * 40.0),
            candidates_tested: cr.candidates_tested,
            matched_tie_points: cr.matched_tie_points,
            ransac_inliers: cr.ransac_inliers,
            coreg_runtime_ms: rep.timings_ms.coregistration_ms,
            independent_checkpoint_rmse_before_m: rmse_before,
            independent_checkpoint_rmse_after_m: rmse_after,
            independent_checkpoint_ce90_after_m: ce90_after,
            independent_checkpoint_max_after_m: max_after,
            residual_pan_px: rmse_after / 10.0,
            residual_landsat_ref_px: rmse_after / 30.0,
        });

        if case_idx == 0 {
            calibrated_zero_grid_out = Some(case_out);
        }
    }
    let _ = calibrated_zero_grid_out;

    // Evaluate Pan-Sharpening Fidelity (Gram-Schmidt vs Brovey vs Bicubic-MSS-Only)
    // using exact unshifted RPCs against the orthorectified 10m 4-band ground truth!
    let exact_l1a_dir = work_root.join("xinyang_exact_l1a");
    fs::create_dir_all(&exact_l1a_dir)?;
    std::os::unix::fs::symlink(&raw_mss_path, exact_l1a_dir.join("GF_XINYANG-MSS1.tiff"))?;
    std::os::unix::fs::symlink(&raw_pan_path, exact_l1a_dir.join("GF_XINYANG-PAN1.tiff"))?;
    fs::write(
        exact_l1a_dir.join("GF_XINYANG-MSS1.rpb"),
        mss_true_rpc.to_rpb_string("GF1", "Multi"),
    )?;
    fs::write(
        exact_l1a_dir.join("GF_XINYANG-PAN1.rpb"),
        pan_true_rpc.to_rpb_string("GF1", "Panchromatic"),
    )?;

    // Orthorectify ground-truth 10m 4-band raster with identical pipeline (Raw radiometric so no DOS shift)
    let gt_ortho_out = work_root.join("xinyang_gt_ortho");
    run_preprocess_pipeline(
        &PreprocessConfig {
            input_path: gt_10m_4b_dir,
            output_dir: gt_ortho_out.clone(),
            dem_path: None,
            ref_raster_path: None,
            device: ComputeDevicePreference::Gpu,
            pan_sharpen: PanSharpenMode::None,
            radiometric: RadiometricMode::Raw,
            cog_compression: CogCompression::Zstd,
            target_crs: "EPSG:4490".to_string(),
            target_gsd_m: Some(10.0),
            tile_size: 2048,
            emit_visual_cog: false,
            quicklook_max_dim: 512,
        },
        |_| {},
    )?;

    let mut ps_evals = Vec::new();
    for (mode_label, mode) in [
        (
            "gram-schmidt (4-band NIR-compensated)",
            PanSharpenMode::GramSchmidt,
        ),
        ("brovey (4-band NIR-compensated)", PanSharpenMode::Brovey),
        ("none (40m MSS bicubic only, no PAN)", PanSharpenMode::None),
    ] {
        let mode_out = work_root.join(format!("xinyang_ps_{:?}", mode));
        run_preprocess_pipeline(
            &PreprocessConfig {
                input_path: exact_l1a_dir.clone(),
                output_dir: mode_out.clone(),
                dem_path: None,
                ref_raster_path: None,
                device: ComputeDevicePreference::Gpu,
                pan_sharpen: mode,
                radiometric: RadiometricMode::Raw,
                cog_compression: CogCompression::Zstd,
                target_crs: "EPSG:4490".to_string(),
                target_gsd_m: Some(10.0),
                tile_size: 2048,
                emit_visual_cog: false,
                quicklook_max_dim: 512,
            },
            |_| {},
        )?;
        let metrics = compute_pansharpen_metrics(
            mode_label,
            &gt_ortho_out.join("analytic_cog.tif"),
            &mode_out.join("analytic_cog.tif"),
        )?;
        ps_evals.push(metrics);
    }

    Ok((coreg_results, ps_evals))
}

/// Test 3: Full-scene 10980x10980 (120.56 MPix PAN + 2745x2745x4 MSS -> ~140 MPix x 4 bands output)
/// GPU (RTX 4060 WGSL) vs 32-Thread i9-14900HX CPU Throughput Benchmark on Real Sentinel-2C SAFE Scene
fn eval_full_scene_120mp(work_root: &Path) -> Result<FullSceneThroughputEval> {
    let r10_dir = Path::new(
        "/zjs/satway/data/geonemo-sample/scenes/S2C_MSIL2A_20261004T183221_N0513_R027_T11SLT_20261004T230904.SAFE/GRANULE/L2A_T11SLT_A010865_20261004T184227/IMG_DATA/R10m",
    );
    let b02_jp2 = Dataset::open(r10_dir.join("T11SLT_20261004T183221_B02_10m.jp2"))?;
    let b03_jp2 = Dataset::open(r10_dir.join("T11SLT_20261004T183221_B03_10m.jp2"))?;
    let b04_jp2 = Dataset::open(r10_dir.join("T11SLT_20261004T183221_B04_10m.jp2"))?;
    let b08_jp2 = Dataset::open(r10_dir.join("T11SLT_20261004T183221_B08_10m.jp2"))?;

    let (pan_w, pan_h) = b04_jp2.raster_size(); // 10980 x 10980
    let mss_w = pan_w / 4; // 2745
    let mss_h = pan_h / 4; // 2745
    let gt_pan = b04_jp2.geo_transform()?;
    let srs = b04_jp2.spatial_ref()?;
    let pan_rpc = RpcModel::from_georeferenced_dataset(&b04_jp2)?.unwrap();

    let full_in_dir = work_root.join("full_120mp_l1a_in");
    fs::create_dir_all(&full_in_dir)?;

    let driver = DriverManager::get_driver_by_name("GTiff")?;
    let fast_opts =
        RasterCreationOptions::from_iter(["TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512"]);

    // Create 2745x2745x4 16-bit MSS GeoTIFF (using GDAL Average overview resampling from real 10m JP2s)
    let mss_path = full_in_dir.join("GF_FULL_120MP-MSS1.tiff");
    let mss_rpc: RpcModel;
    {
        let mut mss_ds = driver
            .create_with_band_type_with_options::<u16, _>(&mss_path, mss_w, mss_h, 4, &fast_opts)?;
        let gt_mss = [
            gt_pan[0],
            gt_pan[1] * 4.0,
            0.0,
            gt_pan[3],
            0.0,
            gt_pan[5] * 4.0,
        ];
        mss_ds.set_geo_transform(&gt_mss)?;
        mss_ds.set_spatial_ref(&srs)?;
        for (idx, src_ds) in [(1, &b02_jp2), (2, &b03_jp2), (3, &b04_jp2), (4, &b08_jp2)] {
            let buf = src_ds.rasterband(1)?.read_as::<u16>(
                (0, 0),
                (pan_w, pan_h),
                (mss_w, mss_h),
                Some(ResampleAlg::Average),
            )?;
            let mut out_buf = Buffer::new((mss_w, mss_h), buf.into_shape_and_vec().1);
            mss_ds
                .rasterband(idx)?
                .write((0, 0), (mss_w, mss_h), &mut out_buf)?;
        }
        mss_ds.flush_cache().ok();
        mss_rpc = RpcModel::from_georeferenced_dataset(&mss_ds)?.unwrap();
    }

    // Create 10980x10980x1 16-bit uncompressed/tiled PAN TIFF from real B04+B08 10m bands
    let pan_path = full_in_dir.join("GF_FULL_120MP-PAN1.tiff");
    {
        let mut pan_ds = driver
            .create_with_band_type_with_options::<u16, _>(&pan_path, pan_w, pan_h, 1, &fast_opts)?;
        let b4 =
            b04_jp2
                .rasterband(1)?
                .read_as::<u16>((0, 0), (pan_w, pan_h), (pan_w, pan_h), None)?;
        let b8 =
            b08_jp2
                .rasterband(1)?
                .read_as::<u16>((0, 0), (pan_w, pan_h), (pan_w, pan_h), None)?;
        let pan_data: Vec<u16> = b4
            .data()
            .iter()
            .zip(b8.data().iter())
            .map(|(&r, &n)| ((r as u32 + n as u32) / 2) as u16)
            .collect();
        let mut pbuf = Buffer::new((pan_w, pan_h), pan_data);
        pan_ds
            .rasterband(1)?
            .write((0, 0), (pan_w, pan_h), &mut pbuf)?;
        pan_ds.flush_cache().ok();
    }

    fs::write(
        full_in_dir.join("GF_FULL_120MP-MSS1.rpb"),
        mss_rpc.to_rpb_string("GF2", "Multi"),
    )?;
    fs::write(
        full_in_dir.join("GF_FULL_120MP-PAN1.rpb"),
        pan_rpc.to_rpb_string("GF2", "Panchromatic"),
    )?;
    fs::write(
        full_in_dir.join("GF_FULL_120MP-MSS1.xml"),
        r#"<ProductMetaData><SatelliteID>GF1</SatelliteID><SensorID>PMS1</SensorID><CenterTime>2026-10-04 18:32:21</CenterTime><ProductLevel>LEVEL1A</ProductLevel><ImageGSD>40.0</ImageGSD></ProductMetaData>"#,
    )?;

    // Micro-benchmark pure 2048x2048 (4.194 MPix x 4 bands) compute kernel (warmed up, 5 iterations average, zero disk I/O)
    let fp = pan_rpc.estimate_footprint_and_bbox(pan_w, pan_h, 150.0)?;
    let grid = OrthoGridSpec::from_bbox_and_gsd(fp.bbox, 10.0, 4);
    let dem = DemGrid::constant(fp.bbox, 150.0);
    let dummy_mss_win = SourceWindow {
        x0: 500,
        y0: 500,
        width: 700,
        height: 700,
        bands: 4,
        pixels: vec![1800u16; 700 * 700 * 4],
    };
    let dummy_pan_win = SourceWindow {
        x0: 2000,
        y0: 2000,
        width: 2400,
        height: 2400,
        bands: 1,
        pixels: vec![1950u16; 2400 * 2400],
    };
    let fusion = PanFusionModel {
        mode: PanSharpenMode::GramSchmidt,
        intercept: 10.0,
        syn_weights: [0.2, 0.3, 0.3, 0.2],
        gs_gains: [1.0, 1.0, 1.0, 1.0],
    };

    let mut gpu_ctx = GpuPreprocessor::try_new()?;
    gpu_ctx.upload_dem(&dem);
    // Warmup GPU
    let _ = gpu_ctx.process_tile(
        &grid,
        3000,
        3000,
        2048,
        2048,
        &dem,
        &mss_rpc,
        &dummy_mss_win,
        Some((&pan_rpc, &dummy_pan_win)),
        &fusion,
    )?;

    let iters = 5;
    let t_kgpu = Instant::now();
    for _ in 0..iters {
        let _ = gpu_ctx.process_tile(
            &grid,
            3000,
            3000,
            2048,
            2048,
            &dem,
            &mss_rpc,
            &dummy_mss_win,
            Some((&pan_rpc, &dummy_pan_win)),
            &fusion,
        )?;
    }
    let pure_gpu_ms = t_kgpu.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // Warmup CPU
    let _ = process_tile_cpu(
        &grid,
        3000,
        3000,
        2048,
        2048,
        &dem,
        &mss_rpc,
        &dummy_mss_win,
        Some((&pan_rpc, &dummy_pan_win)),
        &fusion,
    );
    let t_kcpu = Instant::now();
    for _ in 0..iters {
        let _ = process_tile_cpu(
            &grid,
            3000,
            3000,
            2048,
            2048,
            &dem,
            &mss_rpc,
            &dummy_mss_win,
            Some((&pan_rpc, &dummy_pan_win)),
            &fusion,
        );
    }
    let pure_cpu_ms = t_kcpu.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    drop(gpu_ctx);

    let tile_mpix = (2048.0 * 2048.0) / 1_000_000.0;
    let gpu_mpix_s = tile_mpix / (pure_gpu_ms / 1000.0);
    let cpu_mpix_s = tile_mpix / (pure_cpu_ms / 1000.0);

    // Full end-to-end 120-MPix scene run on GPU vs 32-thread CPU
    let full_out_gpu = work_root.join("full_120mp_out_gpu");
    let full_out_cpu = work_root.join("full_120mp_out_cpu");

    let cfg_gpu = PreprocessConfig {
        input_path: full_in_dir.clone(),
        output_dir: full_out_gpu.clone(),
        dem_path: None,
        ref_raster_path: None,
        device: ComputeDevicePreference::Gpu,
        pan_sharpen: PanSharpenMode::GramSchmidt,
        radiometric: RadiometricMode::AutoDos,
        cog_compression: CogCompression::Zstd,
        target_crs: "EPSG:4490".to_string(),
        target_gsd_m: Some(10.0),
        tile_size: 2048,
        emit_visual_cog: true,
        quicklook_max_dim: 1024,
    };
    let rep_full_gpu = run_preprocess_pipeline(&cfg_gpu, |ev| {
        if ev.stage == "ortho_and_fuse" || ev.stage == "encode_cog_and_quicklook" {
            eprintln!("  [GPU {:.0}%] {}", ev.percent, ev.message);
        }
    })?;

    let cfg_cpu = PreprocessConfig {
        output_dir: full_out_cpu,
        device: ComputeDevicePreference::Cpu,
        ..cfg_gpu
    };
    let rep_full_cpu = run_preprocess_pipeline(&cfg_cpu, |ev| {
        if ev.stage == "encode_cog_and_quicklook" {
            eprintln!("  [CPU {:.0}%] {}", ev.percent, ev.message);
        }
    })?;

    let out_w = rep_full_gpu.output_grid.width;
    let out_h = rep_full_gpu.output_grid.height;
    let out_mpix = (out_w as f64 * out_h as f64) / 1_000_000.0;

    let analytic_mb =
        fs::metadata(full_out_gpu.join("analytic_cog.tif"))?.len() as f64 / (1024.0 * 1024.0);
    let visual_mb =
        fs::metadata(full_out_gpu.join("visual_cog.tif"))?.len() as f64 / (1024.0 * 1024.0);
    let ql_kb = fs::metadata(full_out_gpu.join("quicklook.webp"))?.len() as f64 / 1024.0;

    Ok(FullSceneThroughputEval {
        scene_description: "Full-Scene Real Sentinel-2C T11SLT (10980x10980 PAN + 2745x2745x4 MSS)"
            .to_string(),
        pan_input_dims: [pan_w, pan_h],
        mss_input_dims: [mss_w, mss_h],
        ortho_output_dims: [out_w, out_h],
        output_megapixels: out_mpix,
        output_band_samples_millions: out_mpix * 4.0,
        tile_size: 2048,
        pure_kernel_2048_gpu_ms: pure_gpu_ms,
        pure_kernel_2048_cpu_ms: pure_cpu_ms,
        pure_kernel_gpu_mpix_per_s: gpu_mpix_s,
        pure_kernel_cpu_mpix_per_s: cpu_mpix_s,
        pure_kernel_speedup_x: pure_cpu_ms / pure_gpu_ms,
        e2e_ortho_stage_speedup_x: rep_full_cpu.timings_ms.ortho_and_fusion_ms as f64
            / rep_full_gpu.timings_ms.ortho_and_fusion_ms.max(1) as f64,
        e2e_gpu_timings_ms: rep_full_gpu.timings_ms,
        e2e_cpu_timings_ms: rep_full_cpu.timings_ms,
        analytic_cog_size_mb: analytic_mb,
        visual_cog_size_mb: visual_mb,
        quicklook_webp_size_kb: ql_kb,
    })
}

fn compare_u16_cogs(path_a: &Path, path_b: &Path) -> Result<(f64, f64)> {
    let ds_a = Dataset::open(path_a)?;
    let ds_b = Dataset::open(path_b)?;
    let (w, h) = ds_a.raster_size();
    let bands = ds_a.raster_count();

    let mut exact = 0u64;
    let mut valid = 0u64;
    let mut diff_sum = 0u64;

    for b in 1..=bands {
        let ba = ds_a
            .rasterband(b)?
            .read_as::<u16>((0, 0), (w, h), (w, h), None)?;
        let bb = ds_b
            .rasterband(b)?
            .read_as::<u16>((0, 0), (w, h), (w, h), None)?;
        for (&va, &vb) in ba.data().iter().zip(bb.data().iter()) {
            if va > 0 && vb > 0 {
                valid += 1;
                let d = va.abs_diff(vb);
                if d == 0 {
                    exact += 1;
                }
                diff_sum += d as u64;
            }
        }
    }
    Ok((
        (exact as f64 / valid.max(1) as f64) * 100.0,
        diff_sum as f64 / valid.max(1) as f64,
    ))
}

fn compute_pansharpen_metrics(
    label: &str,
    gt_path: &Path,
    est_path: &Path,
) -> Result<PanSharpenQualityEval> {
    let gt_ds = Dataset::open(gt_path)?;
    let est_ds = Dataset::open(est_path)?;
    let (w_gt, h_gt) = gt_ds.raster_size();
    let (w_est, h_est) = est_ds.raster_size();
    let w = w_gt.min(w_est);
    let h = h_gt.min(h_est);

    let mut gt_bands = Vec::with_capacity(4);
    let mut est_bands = Vec::with_capacity(4);
    for b in 1..=4 {
        gt_bands.push(
            gt_ds
                .rasterband(b)?
                .read_as::<u16>((0, 0), (w, h), (w, h), None)?
                .into_shape_and_vec()
                .1,
        );
        est_bands.push(
            est_ds
                .rasterband(b)?
                .read_as::<u16>((0, 0), (w, h), (w, h), None)?
                .into_shape_and_vec()
                .1,
        );
    }

    let n_px = w * h;
    let mut valid_px = 0u64;
    let mut sum_gt = [0.0_f64; 4];
    let mut sum_est = [0.0_f64; 4];
    let mut sq_err = [0.0_f64; 4];
    let mut max_val = 1.0_f64;
    let mut sam_rad_sum = 0.0_f64;

    for i in 0..n_px {
        let g = [
            gt_bands[0][i] as f64,
            gt_bands[1][i] as f64,
            gt_bands[2][i] as f64,
            gt_bands[3][i] as f64,
        ];
        let e = [
            est_bands[0][i] as f64,
            est_bands[1][i] as f64,
            est_bands[2][i] as f64,
            est_bands[3][i] as f64,
        ];
        if g.iter().any(|&v| v <= 0.0) || e.iter().any(|&v| v <= 0.0) {
            continue;
        }
        valid_px += 1;
        let mut dot = 0.0;
        let mut ng = 0.0;
        let mut ne = 0.0;
        for b in 0..4 {
            sum_gt[b] += g[b];
            sum_est[b] += e[b];
            let d = g[b] - e[b];
            sq_err[b] += d * d;
            if g[b] > max_val {
                max_val = g[b];
            }
            dot += g[b] * e[b];
            ng += g[b] * g[b];
            ne += e[b] * e[b];
        }
        let cos_theta = (dot / (ng.sqrt() * ne.sqrt()).max(1e-9)).clamp(-1.0, 1.0);
        sam_rad_sum += cos_theta.acos();
    }

    let n = valid_px.max(1) as f64;
    let mse_all = sq_err.iter().sum::<f64>() / (4.0 * n);
    let psnr_db = 10.0 * ((max_val * max_val) / mse_all.max(1e-9)).log10();
    let sam_deg = (sam_rad_sum / n).to_degrees();

    let mut mean_gt = [0.0; 4];
    let mut mean_est = [0.0; 4];
    let mut ergas_acc = 0.0;
    for b in 0..4 {
        mean_gt[b] = sum_gt[b] / n;
        mean_est[b] = sum_est[b] / n;
        let rmse_b = (sq_err[b] / n).sqrt();
        ergas_acc += (rmse_b / mean_gt[b].max(1.0)).powi(2);
    }
    // Resolution ratio h/l = 1/4 = 0.25 -> ERGAS = 100 * (h/l) * sqrt(1/N * sum((RMSE_b / mu_b)^2))
    let ergas = 100.0 * 0.25 * (ergas_acc / 4.0).sqrt();

    let mut cov = [0.0_f64; 4];
    let mut var_g = [0.0_f64; 4];
    let mut var_e = [0.0_f64; 4];
    for i in 0..n_px {
        let g = [
            gt_bands[0][i] as f64,
            gt_bands[1][i] as f64,
            gt_bands[2][i] as f64,
            gt_bands[3][i] as f64,
        ];
        let e = [
            est_bands[0][i] as f64,
            est_bands[1][i] as f64,
            est_bands[2][i] as f64,
            est_bands[3][i] as f64,
        ];
        if g.iter().any(|&v| v <= 0.0) || e.iter().any(|&v| v <= 0.0) {
            continue;
        }
        for b in 0..4 {
            let dg = g[b] - mean_gt[b];
            let de = e[b] - mean_est[b];
            cov[b] += dg * de;
            var_g[b] += dg * dg;
            var_e[b] += de * de;
        }
    }
    let mut cc_band = [0.0; 4];
    for b in 0..4 {
        cc_band[b] = cov[b] / (var_g[b] * var_e[b]).sqrt().max(1e-9);
    }
    let cc_mean = cc_band.iter().sum::<f64>() / 4.0;

    Ok(PanSharpenQualityEval {
        mode: label.to_string(),
        valid_pixels_compared: valid_px,
        psnr_db,
        pearson_cc_mean: cc_mean,
        pearson_cc_per_band: cc_band,
        sam_deg,
        ergas,
    })
}
