use gdal::{Dataset, Metadata as _};
use tempfile::tempdir;

use cangling_data::base_data::{BaseDataRegistry, set_base_data_dir_override};
use cangling_data::batch::{
    BatchOptions, BatchSceneStatus, resolve_batch_inputs, run_batch_pipeline,
};
use cangling_data::dem::DemGrid;
use cangling_data::kernel_types::{CogCompression, ComputeDevicePreference, PanSharpenMode};
use cangling_data::pipeline::{PreprocessConfig, run_preprocess_pipeline};
use cangling_data::radiometric::RadiometricMode;
use cangling_data::sample_gen::generate_synthetic_gf2_bundle;

#[test]
fn end_to_end_gf2_coregister_pansharpen_gpu_and_cpu_parity() {
    let tmp = tempdir().expect("create tempdir");
    let sample_dir = tmp.path().join("sample");
    let manifest = generate_synthetic_gf2_bundle(&sample_dir).expect("generate synthetic GF2 L1A");

    let out_gpu = tmp.path().join("out_gpu");
    let cfg_gpu = PreprocessConfig {
        input_path: manifest.archive_path.clone(),
        output_dir: out_gpu.clone(),
        dem_path: Some(manifest.dem_path.clone()),
        ref_raster_path: Some(manifest.ref_dom_path.clone()),
        device: ComputeDevicePreference::Auto,
        pan_sharpen: PanSharpenMode::GramSchmidt,
        radiometric: RadiometricMode::AutoDos,
        cog_compression: CogCompression::Zstd,
        target_crs: "EPSG:4490".to_string(),
        target_gsd_m: None,
        tile_size: 1024,
        emit_visual_cog: true,
        quicklook_max_dim: 512,
    };
    let rep_gpu = run_preprocess_pipeline(&cfg_gpu, |_| {}).expect("run auto/gpu pipeline");

    let coreg = rep_gpu
        .coregistration
        .as_ref()
        .expect("coregistration report present");
    assert!(coreg.applied, "expected auto-coregistration to be applied");
    assert!(
        coreg.ransac_inliers >= 20,
        "expected >= 20 RANSAC inliers, got {}",
        coreg.ransac_inliers
    );
    assert!(
        coreg.rmse_after_px < 1.0,
        "expected sub-pixel RMSE after calibration, got {} px",
        coreg.rmse_after_px
    );

    // Verify accuracy & provenance reports (HTML + JSON + Markdown) are emitted alongside COG outputs
    let acc_json_path = out_gpu.join("accuracy_report.json");
    let acc_md_path = out_gpu.join("accuracy_report.md");
    let acc_html_path = out_gpu.join("accuracy_report.html");
    assert!(acc_json_path.exists(), "accuracy_report.json should exist");
    assert!(acc_md_path.exists(), "accuracy_report.md should exist");
    assert!(acc_html_path.exists(), "accuracy_report.html should exist");
    let html_text = std::fs::read_to_string(&acc_html_path).expect("read accuracy_report.html");
    assert!(html_text.contains("<!DOCTYPE html>"));
    assert!(html_text.contains("data:image/webp;base64,"));
    assert!(html_text.contains("id=\"accuracy-report-data\""));
    assert!(rep_gpu.accuracy_report.dem.used_external_dem);
    assert!(
        rep_gpu
            .accuracy_report
            .reference_imagery
            .used_reference_imagery
    );
    assert!(
        rep_gpu
            .accuracy_report
            .reference_imagery
            .coregistration_applied
    );
    let md_text = std::fs::read_to_string(&acc_md_path).expect("read accuracy_report.md");
    assert!(md_text.contains("EPSG:4490"));
    assert!(md_text.contains("高程模型（DEM）使用说明"));
    assert!(md_text.contains("基准参考影像与几何精校正精度"));
    assert!(md_text.contains(manifest.dem_path.file_name().unwrap().to_str().unwrap()));
    assert!(md_text.contains(manifest.ref_dom_path.file_name().unwrap().to_str().unwrap()));

    let out_cpu = tmp.path().join("out_cpu");
    let cfg_cpu = PreprocessConfig {
        input_path: manifest.raw_dir_path.clone(),
        output_dir: out_cpu.clone(),
        device: ComputeDevicePreference::Cpu,
        ..cfg_gpu
    };
    let rep_cpu = run_preprocess_pipeline(&cfg_cpu, |_| {}).expect("run cpu pipeline");

    assert_eq!(rep_gpu.output_grid.width, rep_cpu.output_grid.width);
    assert_eq!(rep_gpu.output_grid.height, rep_cpu.output_grid.height);

    // Verify GPU vs CPU 16-bit analytic COG parity (< 0.05 DN mean absolute difference)
    let ds_a = Dataset::open(out_gpu.join("analytic_cog.tif")).expect("open gpu analytic_cog");
    let ds_v = Dataset::open(out_gpu.join("visual_cog.tif")).expect("open gpu visual_cog");

    // Verify 3-tier CANGLING GeoTIFF extension tags & LAYOUT=COG preservation
    assert_eq!(
        ds_a.metadata_item("LAYOUT", "IMAGE_STRUCTURE").as_deref(),
        Some("COG"),
        "analytic_cog.tif must preserve LAYOUT=COG"
    );
    assert_eq!(
        ds_v.metadata_item("LAYOUT", "IMAGE_STRUCTURE").as_deref(),
        Some("COG"),
        "visual_cog.tif must preserve LAYOUT=COG"
    );
    assert!(
        ds_a.metadata_item("TIFFTAG_SOFTWARE", "")
            .unwrap_or_default()
            .starts_with("cangling-data/"),
        "TIFFTAG_SOFTWARE must be present"
    );
    assert_eq!(
        ds_a.metadata_item("CANGLING_SCHEMA", "").as_deref(),
        Some("1.0")
    );
    assert_eq!(
        ds_a.metadata_item("CANGLING_ASSET_ROLE", "").as_deref(),
        Some("analytic_cog")
    );
    assert_eq!(
        ds_v.metadata_item("CANGLING_ASSET_ROLE", "").as_deref(),
        Some("visual_cog")
    );
    assert_eq!(
        ds_a.metadata_item("CANGLING_COREG_APPLIED", "").as_deref(),
        Some("true")
    );
    assert!(
        ds_a.metadata_item("CANGLING_COREG_RMSE_M", "")
            .and_then(|s| s.parse::<f64>().ok())
            .is_some_and(|v| v > 0.0 && v < 5.0),
        "CANGLING_COREG_RMSE_M must be a valid calibrated meter RMSE"
    );
    let cangling_json_raw = ds_a
        .metadata_item("CANGLING_JSON", "")
        .expect("CANGLING_JSON tag must exist");
    assert!(
        cangling_json_raw.len() < 4096,
        "CANGLING_JSON header payload must stay < 4 KB, got {} B",
        cangling_json_raw.len()
    );
    let cangling_json: serde_json::Value =
        serde_json::from_str(&cangling_json_raw).expect("parse CANGLING_JSON");
    assert_eq!(cangling_json["schema"], "cangling.cog.v1");
    assert_eq!(cangling_json["footprint_epsg4326"]["type"], "MultiPolygon");
    assert!(
        cangling_json["properties"]["cangling:coregistration_rmse_m"]
            .as_f64()
            .is_some()
    );
    let rb1 = ds_a.rasterband(1).expect("band 1");
    assert_eq!(rb1.description().unwrap(), "Blue (B1, 450-520nm)");
    assert_eq!(
        rb1.metadata_item("CANGLING_COMMON_NAME", "").as_deref(),
        Some("blue")
    );
    assert_eq!(
        rb1.metadata_item("CANGLING_WAVELENGTH_UM", "").as_deref(),
        Some("0.485")
    );
    let vb4 = ds_v.rasterband(4).expect("visual band 4");
    assert_eq!(
        vb4.metadata_item("CANGLING_COMMON_NAME", "").as_deref(),
        Some("alpha")
    );

    let ds_b = Dataset::open(out_cpu.join("analytic_cog.tif")).expect("open cpu analytic_cog");
    let (w, h) = ds_a.raster_size();
    let buf_a = ds_a
        .rasterband(1)
        .unwrap()
        .read_as::<u16>((0, 0), (w, h), (w, h), None)
        .unwrap();
    let buf_b = ds_b
        .rasterband(1)
        .unwrap()
        .read_as::<u16>((0, 0), (w, h), (w, h), None)
        .unwrap();

    let mut diff_sum = 0u64;
    let mut valid_cnt = 0u64;
    for (&va, &vb) in buf_a.data().iter().zip(buf_b.data().iter()) {
        if va > 0 && vb > 0 {
            diff_sum += va.abs_diff(vb) as u64;
            valid_cnt += 1;
        }
    }
    assert!(valid_cnt > 1_000_000);
    let mean_diff = diff_sum as f64 / valid_cnt as f64;
    assert!(
        mean_diff < 0.05,
        "expected GPU/CPU mean 16-bit DN difference < 0.05, got {mean_diff}"
    );
}

#[test]
fn batch_directory_discovers_archives_and_subdirs_and_supports_skip_existing() {
    let tmp = tempdir().expect("create tempdir");
    let sample_dir = tmp.path().join("sample");
    let manifest = generate_synthetic_gf2_bundle(&sample_dir).expect("generate synthetic GF2 L1A");

    // Create a batch input folder containing:
    //   batch_in/archive_scene.tar.gz
    //   batch_in/nested/extracted_scene/ (copied raw dir)
    let batch_in = tmp.path().join("batch_in");
    std::fs::create_dir_all(batch_in.join("nested")).unwrap();
    std::fs::copy(&manifest.archive_path, batch_in.join("scene_a.tar.gz")).unwrap();
    let dst_raw = batch_in.join("nested/scene_b");
    std::fs::create_dir_all(&dst_raw).unwrap();
    for entry in std::fs::read_dir(&manifest.raw_dir_path).unwrap() {
        let e = entry.unwrap();
        if e.path().is_file() {
            std::fs::copy(e.path(), dst_raw.join(e.file_name())).unwrap();
        }
    }

    // Single extracted dir must stay in single-scene mode (`None`)
    assert!(
        resolve_batch_inputs(&manifest.raw_dir_path)
            .unwrap()
            .is_none()
    );
    // Batch container folder must resolve to 2 scenes
    let discovered = resolve_batch_inputs(&batch_in)
        .unwrap()
        .expect("batch mode should activate for container directory");
    assert_eq!(discovered.len(), 2);

    let batch_out = tmp.path().join("batch_out");
    let base_cfg = PreprocessConfig {
        input_path: batch_in.clone(),
        output_dir: batch_out.clone(),
        dem_path: Some(manifest.dem_path.clone()),
        ref_raster_path: Some(manifest.ref_dom_path.clone()),
        device: ComputeDevicePreference::Auto,
        pan_sharpen: PanSharpenMode::GramSchmidt,
        radiometric: RadiometricMode::AutoDos,
        cog_compression: CogCompression::Zstd,
        target_crs: "EPSG:4490".to_string(),
        target_gsd_m: None,
        tile_size: 1024,
        emit_visual_cog: false,
        quicklook_max_dim: 512,
    };

    let rep1 = run_batch_pipeline(
        &base_cfg,
        &discovered,
        BatchOptions {
            skip_existing: false,
            fail_fast: true,
        },
        |_| {},
    )
    .expect("first batch run");

    assert_eq!(rep1.total_scenes, 2);
    assert_eq!(rep1.succeeded, 2);
    assert_eq!(rep1.skipped, 0);
    assert_eq!(rep1.failed, 0);
    assert!(batch_out.join("batch_report.json").is_file());
    assert!(batch_out.join("batch_report.md").is_file());
    assert!(batch_out.join("scene_a/analytic_cog.tif").is_file());
    assert!(batch_out.join("scene_a/accuracy_report.md").is_file());
    assert!(batch_out.join("nested/scene_b/analytic_cog.tif").is_file());
    assert!(
        batch_out
            .join("nested/scene_b/accuracy_report.md")
            .is_file()
    );

    // Re-run with skip_existing=true -> both scenes should be skipped immediately
    let rep2 = run_batch_pipeline(
        &base_cfg,
        &discovered,
        BatchOptions {
            skip_existing: true,
            fail_fast: true,
        },
        |_| {},
    )
    .expect("second batch run with skip_existing");
    assert_eq!(rep2.succeeded, 0);
    assert_eq!(rep2.skipped, 2);
    assert_eq!(rep2.failed, 0);
    assert!(
        rep2.scenes
            .iter()
            .all(|s| s.status == BatchSceneStatus::Skipped)
    );
}

#[test]
fn base_data_dir_auto_discovers_dem_geoid_and_ref_raster() {
    let tmp = tempdir().expect("create tempdir");
    let sample_dir = tmp.path().join("sample");
    let manifest = generate_synthetic_gf2_bundle(&sample_dir).expect("generate synthetic GF2 L1A");

    // Populate a mock cangling-base-data volume with dem/china_cop30.vrt (or .tif) and ref/ref_dom.tif
    let base_dir = tmp.path().join("cangling-base-data");
    std::fs::create_dir_all(base_dir.join("dem")).unwrap();
    std::fs::create_dir_all(base_dir.join("geoid")).unwrap();
    std::fs::create_dir_all(base_dir.join("ref")).unwrap();
    std::fs::copy(&manifest.dem_path, base_dir.join("dem/china_cop30.vrt")).unwrap();
    std::fs::copy(&manifest.ref_dom_path, base_dir.join("ref/ref_dom.tif")).unwrap();

    // If the real host base-data geoid exists, verify EGM2008 geoid shift at Shandong (117.1E, 37.4N)
    let host_base = std::path::Path::new("/zjs/satway/cangling-base-data");
    if host_base.join("dem/china_cop30.vrt").is_file()
        && host_base.join("geoid/us_nga_egm08_25.tif").is_file()
    {
        let reg = BaseDataRegistry::from_opt_or_env(Some(host_base)).unwrap();
        let cands = reg.discover_dem_candidates([117.0, 37.3, 117.3, 37.6]);
        assert!(!cands.is_empty(), "should discover china_cop30.vrt");
        let real_dem = DemGrid::from_candidates_with_base_dir(
            &cands,
            [117.0, 37.3, 117.3, 37.6],
            30.0,
            Some(host_base),
        )
        .expect("load china_cop30 + EGM2008 geoid");
        assert!(
            real_dem.geoid_corrected,
            "expected EGM2008 geoid normalization"
        );
        let n_m = real_dem.mean_geoid_undulation_m.unwrap();
        assert!(
            (-9.5..-5.5).contains(&n_m),
            "expected Shandong EGM2008 undulation around -7.5m, got {n_m}"
        );
    }

    set_base_data_dir_override(Some(base_dir.clone()));
    let out_auto = tmp.path().join("out_auto");
    let cfg_auto = PreprocessConfig {
        input_path: manifest.raw_dir_path.clone(),
        output_dir: out_auto.clone(),
        dem_path: None,
        ref_raster_path: None,
        device: ComputeDevicePreference::Auto,
        pan_sharpen: PanSharpenMode::GramSchmidt,
        radiometric: RadiometricMode::AutoDos,
        cog_compression: CogCompression::Zstd,
        target_crs: "EPSG:4490".to_string(),
        target_gsd_m: None,
        tile_size: 1024,
        emit_visual_cog: false,
        quicklook_max_dim: 512,
    };
    let rep = run_preprocess_pipeline(&cfg_auto, |_| {});
    set_base_data_dir_override(None);
    let rep = rep.expect("auto base-data pipeline run");

    assert!(
        rep.accuracy_report.dem.used_external_dem,
        "should auto-load DEM from CANGLING_BASE_DATA_DIR"
    );
    assert_eq!(rep.accuracy_report.dem.source_name, "china_cop30.vrt");
    assert!(
        rep.accuracy_report.reference_imagery.coregistration_applied,
        "should auto-match and apply reference raster from CANGLING_BASE_DATA_DIR/ref"
    );
}
