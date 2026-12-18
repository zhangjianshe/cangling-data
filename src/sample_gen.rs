use std::fs::{self, File};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use flate2::Compression;
use flate2::write::GzEncoder;
use gdal::DriverManager;
use gdal::raster::{Buffer, RasterCreationOptions};
use gdal::spatial_ref::{AxisMappingStrategy, SpatialRef};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tar::Builder;

use crate::dem::DemGrid;
use crate::rpc::{RpcAffineCorrection, RpcModel};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticSampleManifest {
    pub scene_id: String,
    pub archive_path: PathBuf,
    pub raw_dir_path: PathBuf,
    pub dem_path: PathBuf,
    pub ref_dom_path: PathBuf,
    pub injected_mss_shift_px: [f64; 2],
    pub injected_pan_shift_px: [f64; 2],
}

/// Generate a complete, physically consistent synthetic Gaofen-2 PMS L1A benchmark dataset:
/// 1. `dem_srtm30.tif` (`EPSG:4326` hilly terrain DEM, `95m..430m`)
/// 2. `ref_dom.tif` (`EPSG:4326` 8-bit RGB ground-truth reference orthophoto)
/// 3. Raw L1A scene directory & `.tar.gz` (`*-MSS1.tiff` 4-band 12-bit with Rayleigh haze +
///    `*-PAN1.tiff` 1-band 12-bit at 4x resolution + `.rpb` with injected `~60m` orbital offset + `.xml`).
pub fn generate_synthetic_gf2_bundle(out_dir: &Path) -> Result<SyntheticSampleManifest> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create sample directory {}", out_dir.display()))?;

    let scene_id = "GF2_PMS1_E113.6_N34.7_20261217_L1A0009527".to_string();
    let center_lon = 113.6500_f64;
    let center_lat = 34.7600_f64;

    // 1. Write 256x256 EPSG:4326 hilly DEM covering [113.59..113.71, 34.70..34.82]
    let dem_path = out_dir.join("dem_srtm30.tif");
    let dem_min_lon = 113.59;
    let dem_max_lat = 34.82;
    let dem_w = 256usize;
    let dem_h = 256usize;
    let dem_step = 0.12 / dem_w as f64;
    {
        let driver = DriverManager::get_driver_by_name("GTiff")?;
        let mut ds = driver.create_with_band_type::<f32, _>(&dem_path, dem_w, dem_h, 1)?;
        ds.set_geo_transform(&[dem_min_lon, dem_step, 0.0, dem_max_lat, 0.0, -dem_step])?;
        let mut srs = SpatialRef::from_epsg(4326)?;
        srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        ds.set_spatial_ref(&srs)?;

        let mut heights = vec![0.0_f32; dem_w * dem_h];
        for r in 0..dem_h {
            let lat = dem_max_lat - (r as f64 + 0.5) * dem_step;
            for c in 0..dem_w {
                let lon = dem_min_lon + (c as f64 + 0.5) * dem_step;
                heights[r * dem_w + c] = synthetic_terrain_height(lon, lat) as f32;
            }
        }
        let mut buf = Buffer::new((dem_w, dem_h), heights);
        let mut rb = ds.rasterband(1)?;
        rb.set_no_data_value(Some(-9999.0))?;
        rb.write((0, 0), (dem_w, dem_h), &mut buf)?;
        ds.flush_cache().ok();
    }

    let dem = DemGrid::from_geotiff(&dem_path, [113.60, 34.71, 113.70, 34.81], 180.0)?;

    // 2. Write 960x960 EPSG:4326 8-bit RGB reference orthophoto (ref_dom.tif, ~3.5m GSD)
    let ref_dom_path = out_dir.join("ref_dom.tif");
    let ref_min_lon = 113.615;
    let ref_max_lat = 34.790;
    let ref_w = 960usize;
    let ref_h = 960usize;
    let ref_dlon = 0.070 / ref_w as f64;
    let ref_dlat = 0.060 / ref_h as f64;
    {
        let driver = DriverManager::get_driver_by_name("GTiff")?;
        let opts = RasterCreationOptions::from_iter(["TILED=YES", "COMPRESS=LZW"]);
        let mut ds = driver.create_with_band_type_with_options::<u8, _>(
            &ref_dom_path,
            ref_w,
            ref_h,
            3,
            &opts,
        )?;
        ds.set_geo_transform(&[ref_min_lon, ref_dlon, 0.0, ref_max_lat, 0.0, -ref_dlat])?;
        let mut srs = SpatialRef::from_epsg(4326)?;
        srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        ds.set_spatial_ref(&srs)?;

        let mut r_plane = vec![0u8; ref_w * ref_h];
        let mut g_plane = vec![0u8; ref_w * ref_h];
        let mut b_plane = vec![0u8; ref_w * ref_h];

        for row in 0..ref_h {
            let lat = ref_max_lat - (row as f64 + 0.5) * ref_dlat;
            for col in 0..ref_w {
                let lon = ref_min_lon + (col as f64 + 0.5) * ref_dlon;
                let [b12, g12, r12, _nir12] = procedural_surface_reflectance_12bit(lon, lat);
                let idx = row * ref_w + col;
                r_plane[idx] = ((r12 / 2600.0).clamp(0.0, 1.0).powf(0.82) * 255.0) as u8;
                g_plane[idx] = ((g12 / 2600.0).clamp(0.0, 1.0).powf(0.82) * 255.0) as u8;
                b_plane[idx] = ((b12 / 2600.0).clamp(0.0, 1.0).powf(0.82) * 255.0) as u8;
            }
        }
        for (band_idx, plane) in [(1, r_plane), (2, g_plane), (3, b_plane)] {
            let mut buf = Buffer::new((ref_w, ref_h), plane);
            ds.rasterband(band_idx)?
                .write((0, 0), (ref_w, ref_h), &mut buf)?;
        }
        ds.flush_cache().ok();
    }

    // 3. Build uncalibrated RPB models for MSS (400x400 @ ~3.2m) and PAN (1600x1600 @ ~0.8m)
    let mss_w = 400usize;
    let mss_h = 400usize;
    let pan_w = 1600usize;
    let pan_h = 1600usize;

    let mss_rpb_text = build_gf2_rpb_text("Multi", mss_w, mss_h, center_lon, center_lat);
    let pan_rpb_text = build_gf2_rpb_text("Panchromatic", pan_w, pan_h, center_lon, center_lat);

    let mss_rpc_nominal = RpcModel::parse_text(&mss_rpb_text)?;
    let pan_rpc_nominal = RpcModel::parse_text(&pan_rpb_text)?;

    // Inject realistic orbital ephemeris/attitude RPC bias (~55m on ground):
    // +14.6 px sample, -10.4 px line in MSS; 4x in PAN (+58.4 px, -41.6 px)
    let mss_shift = [14.6_f64, -10.4_f64];
    let pan_shift = [mss_shift[0] * 4.0, mss_shift[1] * 4.0];

    let mut mss_rpc_true = mss_rpc_nominal.clone();
    mss_rpc_true.affine = RpcAffineCorrection {
        a0: mss_shift[0],
        a1: 1.0,
        a2: 0.0,
        b0: mss_shift[1],
        b1: 0.0,
        b2: 1.0,
    };

    let mut pan_rpc_true = pan_rpc_nominal.clone();
    pan_rpc_true.affine = RpcAffineCorrection {
        a0: pan_shift[0],
        a1: 1.0,
        a2: 0.0,
        b0: pan_shift[1],
        b1: 0.0,
        b2: 1.0,
    };

    let raw_dir = out_dir.join(&scene_id);
    if raw_dir.exists() {
        fs::remove_dir_all(&raw_dir)?;
    }
    fs::create_dir_all(&raw_dir)?;

    let mss_stem = format!("{scene_id}-MSS1");
    let pan_stem = format!("{scene_id}-PAN1");

    fs::write(raw_dir.join(format!("{mss_stem}.rpb")), &mss_rpb_text)?;
    fs::write(raw_dir.join(format!("{pan_stem}.rpb")), &pan_rpb_text)?;

    let fp_nominal = mss_rpc_nominal.estimate_footprint_and_bbox(mss_w, mss_h, 210.0)?;
    fs::write(
        raw_dir.join(format!("{mss_stem}.xml")),
        build_gf2_xml_text(&scene_id, "PMS1", 3.2, &fp_nominal.bbox),
    )?;
    fs::write(
        raw_dir.join(format!("{pan_stem}.xml")),
        build_gf2_xml_text(&scene_id, "PMS1", 0.8, &fp_nominal.bbox),
    )?;

    // Render 4-band 12-bit MSS L1A TIFF (with 2x2 MTF box blur + Rayleigh atmospheric haze)
    let mss_tif_path = raw_dir.join(format!("{mss_stem}.tiff"));
    {
        let driver = DriverManager::get_driver_by_name("GTiff")?;
        let opts = RasterCreationOptions::from_iter(["COMPRESS=LZW"]);
        let mut ds = driver.create_with_band_type_with_options::<u16, _>(
            &mss_tif_path,
            mss_w,
            mss_h,
            4,
            &opts,
        )?;

        let rows: Vec<Vec<[u16; 4]>> = (0..mss_h)
            .into_par_iter()
            .map(|line| {
                let mut row_vals = vec![[0u16; 4]; mss_w];
                for (samp, slot) in row_vals.iter_mut().enumerate() {
                    // 2x2 sub-pixel box integration simulating 3.2m MSS optical PSF
                    let mut acc = [0.0_f64; 4];
                    for sy in [-0.25, 0.25] {
                        for sx in [-0.25, 0.25] {
                            let (lon, lat) = ray_intersect_dem(
                                &mss_rpc_true,
                                &dem,
                                samp as f64 + sx,
                                line as f64 + sy,
                            );
                            let refl = procedural_surface_reflectance_12bit(lon, lat);
                            for b in 0..4 {
                                acc[b] += 0.25 * refl[b];
                            }
                        }
                    }
                    // Add wavelength-dependent Rayleigh path radiance haze (strongest in Blue)
                    let haze = [410.0, 260.0, 145.0, 55.0];
                    for b in 0..4 {
                        slot[b] = (acc[b] + haze[b]).round().clamp(1.0, 4095.0) as u16;
                    }
                }
                row_vals
            })
            .collect();

        for b in 0..4 {
            let mut plane = Vec::with_capacity(mss_w * mss_h);
            for r in &rows {
                for px in r {
                    plane.push(px[b]);
                }
            }
            let mut buf = Buffer::new((mss_w, mss_h), plane);
            ds.rasterband(b + 1)?
                .write((0, 0), (mss_w, mss_h), &mut buf)?;
        }
        ds.flush_cache().ok();
    }

    // Render 1-band 12-bit PAN L1A TIFF at 4x resolution (sharp 0.8m edges)
    let pan_tif_path = raw_dir.join(format!("{pan_stem}.tiff"));
    {
        let driver = DriverManager::get_driver_by_name("GTiff")?;
        let opts = RasterCreationOptions::from_iter(["COMPRESS=LZW"]);
        let mut ds = driver.create_with_band_type_with_options::<u16, _>(
            &pan_tif_path,
            pan_w,
            pan_h,
            1,
            &opts,
        )?;

        let pan_pixels: Vec<u16> = (0..pan_h)
            .into_par_iter()
            .flat_map_iter(|line| {
                let rpc_ref = &pan_rpc_true;
                let dem_ref = &dem;
                (0..pan_w).map(move |samp| {
                    let (lon, lat) = ray_intersect_dem(rpc_ref, dem_ref, samp as f64, line as f64);
                    let [b, g, r, nir] = procedural_surface_reflectance_12bit(lon, lat);
                    // Realistic GF-2 PAN spectral response (500-800 nm: green + red + partial NIR + mild haze)
                    let pan_dn = 0.14 * b + 0.32 * g + 0.34 * r + 0.20 * nir + 195.0;
                    pan_dn.round().clamp(1.0, 4095.0) as u16
                })
            })
            .collect();

        let mut buf = Buffer::new((pan_w, pan_h), pan_pixels);
        ds.rasterband(1)?.write((0, 0), (pan_w, pan_h), &mut buf)?;
        ds.flush_cache().ok();
    }

    // 4. Package raw_dir into `<scene_id>.tar.gz`
    let archive_path = out_dir.join(format!("{scene_id}.tar.gz"));
    {
        let tar_gz = File::create(&archive_path)?;
        let enc = GzEncoder::new(tar_gz, Compression::fast());
        let mut tar = Builder::new(enc);
        tar.append_dir_all(&scene_id, &raw_dir)?;
        let enc = tar.into_inner()?;
        enc.finish()?;
    }

    Ok(SyntheticSampleManifest {
        scene_id,
        archive_path,
        raw_dir_path: raw_dir,
        dem_path,
        ref_dom_path,
        injected_mss_shift_px: mss_shift,
        injected_pan_shift_px: pan_shift,
    })
}

fn ray_intersect_dem(rpc: &RpcModel, dem: &DemGrid, samp: f64, line: f64) -> (f64, f64) {
    let mut h = 200.0;
    let mut lon = rpc.long_off;
    let mut lat = rpc.lat_off;
    for _ in 0..4 {
        if let Ok((lo, la)) = rpc.image_to_ground(samp, line, h) {
            lon = lo;
            lat = la;
            h = dem.sample_height(lon, lat);
        }
    }
    (lon, lat)
}

fn synthetic_terrain_height(lon: f64, lat: f64) -> f64 {
    let u = (lon - 113.65) * 90.0;
    let v = (lat - 34.76) * 90.0;
    210.0 + 115.0 * (u * 1.1).sin() * (v * 0.9).cos() + 55.0 * (u * 2.3 + v * 1.7).cos()
}

/// Procedural high-frequency 12-bit `[Blue, Green, Red, NIR]` landscape with highways, river,
/// agricultural parcels, and fine urban blocks (so both ZNCC tie-point matching and 4x PAN fusion
/// show unmistakable physical structure).
fn procedural_surface_reflectance_12bit(lon: f64, lat: f64) -> [f64; 4] {
    let x_m = (lon - 113.6500) * 91_400.0;
    let y_m = (lat - 34.7600) * 111_132.0;

    // Winding river channel
    let river_center_y = 180.0 * (x_m / 310.0).sin() + 0.18 * x_m;
    if (y_m - river_center_y).abs() < 42.0 {
        return [420.0, 520.0, 310.0, 140.0]; // Clear deep water (low NIR)
    }

    // Dual-carriageway arterial roads & grid streets (with fine 1.6m median/lane markings visible in PAN!)
    let road_ew = (y_m + 120.0 - 0.08 * x_m).abs();
    let road_ns = (x_m - 95.0 + 0.11 * y_m).abs();
    let local_grid_x = (x_m.rem_euclid(185.0) - 92.5).abs();
    let local_grid_y = (y_m.rem_euclid(165.0) - 82.5).abs();

    if road_ew < 14.0 || road_ns < 14.0 {
        if road_ew < 1.2 || road_ns < 1.2 {
            return [1950.0, 2050.0, 2100.0, 1900.0]; // Bright lane marking (0.8m PAN resolvable!)
        }
        return [820.0, 860.0, 900.0, 840.0]; // Asphalt highway
    }
    if local_grid_x < 4.5 || local_grid_y < 4.5 {
        return [960.0, 990.0, 1030.0, 950.0]; // Secondary street
    }

    // Parcel hash for agricultural fields vs urban rooftops
    let cell_x = (x_m / 185.0).floor() as i64;
    let cell_y = (y_m / 165.0).floor() as i64;
    let hash =
        ((cell_x.wrapping_mul(73_856_093)) ^ (cell_y.wrapping_mul(19_349_663))).unsigned_abs();

    // Fine urban building blocks inside ~35% of parcels
    if hash.is_multiple_of(3) {
        let bx = x_m.rem_euclid(28.0);
        let by = y_m.rem_euclid(24.0);
        if (4.0..22.0).contains(&bx) && (4.0..18.0).contains(&by) {
            if hash.is_multiple_of(2) {
                return [1250.0, 1420.0, 1880.0, 1650.0]; // Terracotta/red roof
            } else {
                return [1680.0, 1760.0, 1820.0, 1750.0]; // Concrete bright roof
            }
        }
        if (22.0..25.5).contains(&bx) && (4.0..18.0).contains(&by) {
            return [310.0, 340.0, 350.0, 330.0]; // Crisp building shadow
        }
        return [620.0, 890.0, 680.0, 1850.0]; // Courtyard lawn
    }

    // Agricultural crop parcels with micro-furrows (high NIR vegetation vs bare soil)
    let furrow = 1.0 + 0.08 * (x_m * 1.4 + y_m * 0.5).sin();
    match hash % 4 {
        0 => [
            410.0 * furrow,
            860.0 * furrow,
            480.0 * furrow,
            2550.0 * furrow,
        ], // Dense winter wheat
        1 => [
            520.0 * furrow,
            980.0 * furrow,
            620.0 * furrow,
            2250.0 * furrow,
        ], // Orchard / light crop
        2 => [
            880.0 * furrow,
            1180.0 * furrow,
            1460.0 * furrow,
            1680.0 * furrow,
        ], // Fallow dry soil
        _ => [
            460.0 * furrow,
            760.0 * furrow,
            540.0 * furrow,
            2100.0 * furrow,
        ], // Pasture
    }
}

fn build_gf2_rpb_text(
    band_id: &str,
    width: usize,
    height: usize,
    center_lon: f64,
    center_lat: f64,
) -> String {
    let half_w = 0.5 * width as f64;
    let half_h = 0.5 * height as f64;
    // ~1.3 km x 1.3 km swatch (400 * 3.2m = 1280m, 1600 * 0.8m = 1280m) with realistic orbital inclination (~98 deg)
    let lat_scale = 0.0058;
    let long_scale = 0.0071;
    format!(
        r#"satId = "GF2";
bandId = "{band_id}";
SpecId = "RPC00B";
BEGIN_GROUP = IMAGE
    errBias = 15.0;
    errRand = 1.2;
    lineOffset = {half_h:.4};
    sampOffset = {half_w:.4};
    latOffset = {center_lat:.6};
    longOffset = {center_lon:.6};
    heightOffset = 210.0;
    lineScale = {half_h:.4};
    sampScale = {half_w:.4};
    latScale = {lat_scale:.6};
    longScale = {long_scale:.6};
    heightScale = 500.0;
    lineNumCoef = (
        0.0005, -0.1450, -0.9850, -0.0220, 0.0003,
        0.0001, 0.0002, 0.0002, 0.0001, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0);
    lineDenCoef = (
        1.0, 0.0001, -0.0001, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0);
    sampNumCoef = (
        -0.0004, 0.9850, -0.1450, 0.0260, -0.0002,
        0.0002, -0.0001, 0.0001, 0.0002, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0);
    sampDenCoef = (
        1.0, -0.0001, 0.0001, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0);
END_GROUP = IMAGE
END;
"#
    )
}

fn build_gf2_xml_text(scene_id: &str, sensor: &str, gsd: f64, bbox: &[f64; 4]) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<ProductMetaData>
    <SatelliteID>GF2</SatelliteID>
    <SensorID>{sensor}</SensorID>
    <ProduceTime>2026-12-17 03:25:10</ProduceTime>
    <ProductLevel>LEVEL1A</ProductLevel>
    <ProductFormat>GeoTIFF</ProductFormat>
    <SceneID>9527001</SceneID>
    <ProductID>{scene_id}</ProductID>
    <StartTime>2026-12-17 03:12:08</StartTime>
    <EndTime>2026-12-17 03:12:12</EndTime>
    <CenterTime>2026-12-17 03:12:10</CenterTime>
    <ImageGSD>{gsd:.2}</ImageGSD>
    <CloudPercent>2.5</CloudPercent>
    <RollViewingAngle>-6.8</RollViewingAngle>
    <PitchViewingAngle>0.4</PitchViewingAngle>
    <SolarAzimuth>161.4</SolarAzimuth>
    <SolarZenith>56.2</SolarZenith>
    <AverageAltitude>210.0</AverageAltitude>
    <TopLeftLongitude>{:.6}</TopLeftLongitude>
    <TopLeftLatitude>{:.6}</TopLeftLatitude>
    <TopRightLongitude>{:.6}</TopRightLongitude>
    <TopRightLatitude>{:.6}</TopRightLatitude>
    <BottomRightLongitude>{:.6}</BottomRightLongitude>
    <BottomRightLatitude>{:.6}</BottomRightLatitude>
    <BottomLeftLongitude>{:.6}</BottomLeftLongitude>
    <BottomLeftLatitude>{:.6}</BottomLeftLatitude>
</ProductMetaData>
"#,
        bbox[0], bbox[3], bbox[2], bbox[3], bbox[2], bbox[1], bbox[0], bbox[1]
    )
}
