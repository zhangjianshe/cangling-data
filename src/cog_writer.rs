use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use chrono::Utc;
use gdal::raster::{Buffer, ColorInterpretation, GdalType, RasterCreationOptions};
use gdal::spatial_ref::{AxisMappingStrategy, SpatialRef};
use gdal::{Dataset, DriverManager, Metadata as _};
use image::{ImageFormat, RgbaImage, imageops::FilterType};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::coregister::CoregistrationReport;
use crate::dem::DemGrid;
use crate::kernel_types::{CogCompression, OrthoGridSpec, PanFusionModel, PyramidLevel};
use crate::radiometric::RadiometricModel;
use crate::rpc::FootprintSummary;
use crate::xml_meta::GaofenXmlMetadata;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedAssetInfo {
    pub role: String,
    pub path: String,
    pub file_size_bytes: u64,
    pub sha256: String,
}

/// Uncompressed tiled GeoTIFF staging writer (`UInt16` or `Byte`) supporting direct injection
/// of GPU-downsampled pyramid overview levels (`build_overviews("NONE")` + `rb.overview(k).write`)
/// prior to a single-pass `ZSTD`/`LZW` COG write (`OVERVIEWS=FORCE_USE_EXISTING`).
pub struct TiledGeoTiffStaging {
    pub path: PathBuf,
    pub dataset: Dataset,
    pub width: usize,
    pub height: usize,
    pub bands: usize,
}

impl TiledGeoTiffStaging {
    pub fn create_u16(path: &Path, grid: &OrthoGridSpec, staging_epsg: u32) -> Result<Self> {
        let driver =
            DriverManager::get_driver_by_name("GTiff").context("GDAL GTiff driver unavailable")?;
        // Uncompressed tiled staging avoids wasting CPU on temporary compression before final COG encode
        let opts = RasterCreationOptions::from_iter([
            "TILED=YES",
            "BLOCKXSIZE=512",
            "BLOCKYSIZE=512",
            "COMPRESS=NONE",
            "BIGTIFF=IF_SAFER",
        ]);
        let mut ds = driver
            .create_with_band_type_with_options::<u16, _>(
                path,
                grid.width,
                grid.height,
                grid.band_count,
                &opts,
            )
            .with_context(|| format!("failed to create staging GeoTIFF {}", path.display()))?;

        configure_geodetic_georef(&mut ds, grid, staging_epsg)?;
        for b in 1..=grid.band_count {
            let mut rb = ds.rasterband(b)?;
            rb.set_no_data_value(Some(0.0))?;
            if grid.band_count >= 4 {
                let interp = match b {
                    1 => ColorInterpretation::BlueBand,
                    2 => ColorInterpretation::GreenBand,
                    3 => ColorInterpretation::RedBand,
                    _ => ColorInterpretation::Undefined,
                };
                rb.set_color_interpretation(interp)?;
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            dataset: ds,
            width: grid.width,
            height: grid.height,
            bands: grid.band_count,
        })
    }

    pub fn create_rgba8(path: &Path, grid: &OrthoGridSpec, staging_epsg: u32) -> Result<Self> {
        let driver =
            DriverManager::get_driver_by_name("GTiff").context("GDAL GTiff driver unavailable")?;
        let opts = RasterCreationOptions::from_iter([
            "TILED=YES",
            "BLOCKXSIZE=512",
            "BLOCKYSIZE=512",
            "COMPRESS=NONE",
            "BIGTIFF=IF_SAFER",
        ]);
        let mut ds = driver
            .create_with_band_type_with_options::<u8, _>(path, grid.width, grid.height, 4, &opts)
            .with_context(|| format!("failed to create RGBA staging GeoTIFF {}", path.display()))?;

        configure_geodetic_georef(&mut ds, grid, staging_epsg)?;
        let interps = [
            ColorInterpretation::RedBand,
            ColorInterpretation::GreenBand,
            ColorInterpretation::BlueBand,
            ColorInterpretation::AlphaBand,
        ];
        for (idx, interp) in interps.into_iter().enumerate() {
            let mut rb = ds.rasterband(idx + 1)?;
            rb.set_color_interpretation(interp)?;
        }

        Ok(Self {
            path: path.to_path_buf(),
            dataset: ds,
            width: grid.width,
            height: grid.height,
            bands: 4,
        })
    }

    /// Write a `tile_w * tile_h * 4` band-interleaved `u16` buffer at `(col0, row0)`.
    pub fn write_interleaved4_u16(
        &mut self,
        col0: usize,
        row0: usize,
        tile_w: usize,
        tile_h: usize,
        interleaved4: &[u16],
    ) -> Result<()> {
        let n = tile_w * tile_h;
        if self.bands == 4 {
            let mut p0 = vec![0u16; n];
            let mut p1 = vec![0u16; n];
            let mut p2 = vec![0u16; n];
            let mut p3 = vec![0u16; n];
            for (i, px) in interleaved4.as_chunks::<4>().0.iter().enumerate() {
                p0[i] = px[0];
                p1[i] = px[1];
                p2[i] = px[2];
                p3[i] = px[3];
            }
            for (b, plane) in [p0, p1, p2, p3].into_iter().enumerate() {
                let mut buf = Buffer::new((tile_w, tile_h), plane);
                let mut rb = self.dataset.rasterband(b + 1)?;
                rb.write((col0 as isize, row0 as isize), (tile_w, tile_h), &mut buf)?;
            }
        } else {
            for b in 0..self.bands {
                let mut band_plane = vec![0u16; n];
                for (i, px) in interleaved4.as_chunks::<4>().0.iter().enumerate() {
                    band_plane[i] = px[b];
                }
                let mut buf = Buffer::new((tile_w, tile_h), band_plane);
                let mut rb = self.dataset.rasterband(b + 1)?;
                rb.write((col0 as isize, row0 as isize), (tile_w, tile_h), &mut buf)?;
            }
        }
        Ok(())
    }

    /// Read a `tile_w * tile_h` window back as `tile_w * tile_h * 4` band-interleaved `u16`.
    pub fn read_interleaved4_u16(
        &self,
        col0: usize,
        row0: usize,
        tile_w: usize,
        tile_h: usize,
    ) -> Result<Vec<u16>> {
        let mut out = vec![0u16; tile_w * tile_h * 4];
        for b in 0..4 {
            let bi = (b + 1).min(self.bands);
            let rb = self.dataset.rasterband(bi)?;
            let buf = rb.read_as::<u16>(
                (col0 as isize, row0 as isize),
                (tile_w, tile_h),
                (tile_w, tile_h),
                None,
            )?;
            for (i, &v) in buf.data().iter().enumerate() {
                out[i * 4 + b] = v;
            }
        }
        Ok(out)
    }

    /// Write a `tile_w * tile_h * 4` RGBA8 buffer at `(col0, row0)`.
    pub fn write_rgba8(
        &mut self,
        col0: usize,
        row0: usize,
        tile_w: usize,
        tile_h: usize,
        rgba: &[u8],
    ) -> Result<()> {
        let n = tile_w * tile_h;
        let mut c0 = vec![0u8; n];
        let mut c1 = vec![0u8; n];
        let mut c2 = vec![0u8; n];
        let mut c3 = vec![0u8; n];
        for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
            c0[i] = px[0];
            c1[i] = px[1];
            c2[i] = px[2];
            c3[i] = px[3];
        }
        for (c, plane) in [c0, c1, c2, c3].into_iter().enumerate() {
            let mut buf = Buffer::new((tile_w, tile_h), plane);
            let mut rb = self.dataset.rasterband(c + 1)?;
            rb.write((col0 as isize, row0 as isize), (tile_w, tile_h), &mut buf)?;
        }
        Ok(())
    }

    /// Pre-allocate empty overview IFDs (`resampling = "NONE"`, zero CPU downsampling) and inject
    /// GPU-computed `UInt16` pyramid overview levels directly.
    pub fn attach_gpu_overviews_u16(&mut self, levels: &[PyramidLevel<u16>]) -> Result<()> {
        self.attach_gpu_overviews_u16_with_progress(levels, |_, _| {})
    }

    pub fn attach_gpu_overviews_u16_with_progress<F>(
        &mut self,
        levels: &[PyramidLevel<u16>],
        mut on_step: F,
    ) -> Result<()>
    where
        F: FnMut(f32, String),
    {
        if levels.is_empty() {
            return Ok(());
        }
        let total = levels.len();
        let total_bytes: u64 = levels
            .iter()
            .map(|l| (l.width as u64) * (l.height as u64) * (self.bands as u64) * 2)
            .sum::<u64>()
            .max(1);
        let total_mb = total_bytes as f64 / (1024.0 * 1024.0);

        on_step(
            0.02,
            format!("正在预分配 16-bit 多光谱 {total} 级金字塔目录 (共 {total_mb:.0} MB)"),
        );
        let factors: Vec<i32> = levels.iter().map(|l| l.factor).collect();
        self.dataset
            .build_overviews("NONE", &factors, &[])
            .context("failed to allocate empty UInt16 overview IFDs")?;

        let mut written_bytes: u64 = 0;
        for (ov_idx, lvl) in levels.iter().enumerate() {
            let report_per_band = lvl.width * lvl.height >= 4_000_000;
            if report_per_band {
                let frac0 =
                    (0.05 + 0.95 * (written_bytes as f32 / total_bytes as f32)).clamp(0.04, 0.99);
                on_step(
                    frac0,
                    format!(
                        "正在写入 16-bit 多光谱金字塔 1/{} 层级 · 波段 1/{} ({:.0}/{total_mb:.0} MB)",
                        lvl.factor,
                        self.bands,
                        written_bytes as f64 / (1024.0 * 1024.0)
                    ),
                );
            }
            let mut plane = vec![0u16; lvl.width * lvl.height];
            for b in 0..self.bands {
                let rb = self.dataset.rasterband(b + 1)?;
                let mut ov_band = rb.overview(ov_idx).with_context(|| {
                    format!("missing UInt16 overview {ov_idx} on band {}", b + 1)
                })?;
                let (ow, oh) = ov_band.size();
                if ow == lvl.width && oh == lvl.height {
                    for (i, px) in lvl.pixels.as_chunks::<4>().0.iter().enumerate() {
                        plane[i] = px[b];
                    }
                    let mut buf = Buffer::new((ow, oh), plane.clone());
                    ov_band.write((0, 0), (ow, oh), &mut buf)?;
                } else {
                    // Edge rounding safety if GDAL overview dims differ by 1 px
                    let mut cropped = vec![0u16; ow * oh];
                    let copy_w = ow.min(lvl.width);
                    let copy_h = oh.min(lvl.height);
                    for r in 0..copy_h {
                        for c in 0..copy_w {
                            cropped[r * ow + c] = lvl.pixels[(r * lvl.width + c) * 4 + b];
                        }
                    }
                    let mut buf = Buffer::new((ow, oh), cropped);
                    ov_band.write((0, 0), (ow, oh), &mut buf)?;
                }
                written_bytes += (lvl.width as u64) * (lvl.height as u64) * 2;
                if report_per_band {
                    let frac = (0.05 + 0.95 * (written_bytes as f32 / total_bytes as f32))
                        .clamp(0.05, 1.0);
                    let written_mb = written_bytes as f64 / (1024.0 * 1024.0);
                    on_step(
                        frac,
                        format!(
                            "正在写入 16-bit 多光谱金字塔 1/{} 层级 · 波段 {}/{} ({written_mb:.0}/{total_mb:.0} MB)",
                            lvl.factor,
                            b + 1,
                            self.bands
                        ),
                    );
                }
            }
            if !report_per_band {
                let frac =
                    (0.05 + 0.95 * (written_bytes as f32 / total_bytes as f32)).clamp(0.05, 1.0);
                let written_mb = written_bytes as f64 / (1024.0 * 1024.0);
                on_step(
                    frac,
                    format!(
                        "正在写入 16-bit 多光谱金字塔 1/{} 层级 ({}/{total} · {written_mb:.0}/{total_mb:.0} MB)",
                        lvl.factor,
                        ov_idx + 1
                    ),
                );
            }
        }
        Ok(())
    }

    /// Pre-allocate empty overview IFDs (`resampling = "NONE"`) and inject GPU-computed `RGBA8`
    /// pyramid overview levels directly.
    pub fn attach_gpu_overviews_rgba8(&mut self, levels: &[PyramidLevel<u8>]) -> Result<()> {
        self.attach_gpu_overviews_rgba8_with_progress(levels, |_, _| {})
    }

    pub fn attach_gpu_overviews_rgba8_with_progress<F>(
        &mut self,
        levels: &[PyramidLevel<u8>],
        mut on_step: F,
    ) -> Result<()>
    where
        F: FnMut(f32, String),
    {
        if levels.is_empty() {
            return Ok(());
        }
        let total = levels.len();
        let total_bytes: u64 = levels
            .iter()
            .map(|l| (l.width as u64) * (l.height as u64) * 4)
            .sum::<u64>()
            .max(1);
        let total_mb = total_bytes as f64 / (1024.0 * 1024.0);

        on_step(
            0.02,
            format!("正在预分配 8-bit 真彩色 {total} 级金字塔目录 (共 {total_mb:.0} MB)"),
        );
        let factors: Vec<i32> = levels.iter().map(|l| l.factor).collect();
        self.dataset
            .build_overviews("NONE", &factors, &[])
            .context("failed to allocate empty RGBA8 overview IFDs")?;

        let mut written_bytes: u64 = 0;
        for (ov_idx, lvl) in levels.iter().enumerate() {
            let report_per_ch = lvl.width * lvl.height >= 4_000_000;
            if report_per_ch {
                let frac0 =
                    (0.05 + 0.95 * (written_bytes as f32 / total_bytes as f32)).clamp(0.04, 0.99);
                on_step(
                    frac0,
                    format!(
                        "正在写入 8-bit 真彩色金字塔 1/{} 层级 · 通道 1/4 ({:.0}/{total_mb:.0} MB)",
                        lvl.factor,
                        written_bytes as f64 / (1024.0 * 1024.0)
                    ),
                );
            }
            let mut plane = vec![0u8; lvl.width * lvl.height];
            for ch in 0..4 {
                let rb = self.dataset.rasterband(ch + 1)?;
                let mut ov_band = rb.overview(ov_idx).with_context(|| {
                    format!("missing RGBA8 overview {ov_idx} on channel {}", ch + 1)
                })?;
                let (ow, oh) = ov_band.size();
                if ow == lvl.width && oh == lvl.height {
                    for (i, px) in lvl.pixels.as_chunks::<4>().0.iter().enumerate() {
                        plane[i] = px[ch];
                    }
                    let mut buf = Buffer::new((ow, oh), plane.clone());
                    ov_band.write((0, 0), (ow, oh), &mut buf)?;
                } else {
                    let mut cropped = vec![0u8; ow * oh];
                    let copy_w = ow.min(lvl.width);
                    let copy_h = oh.min(lvl.height);
                    for r in 0..copy_h {
                        for c in 0..copy_w {
                            cropped[r * ow + c] = lvl.pixels[(r * lvl.width + c) * 4 + ch];
                        }
                    }
                    let mut buf = Buffer::new((ow, oh), cropped);
                    ov_band.write((0, 0), (ow, oh), &mut buf)?;
                }
                written_bytes += (lvl.width as u64) * (lvl.height as u64);
                if report_per_ch {
                    let frac = (0.05 + 0.95 * (written_bytes as f32 / total_bytes as f32))
                        .clamp(0.05, 1.0);
                    let written_mb = written_bytes as f64 / (1024.0 * 1024.0);
                    on_step(
                        frac,
                        format!(
                            "正在写入 8-bit 真彩色金字塔 1/{} 层级 · 通道 {}/4 ({written_mb:.0}/{total_mb:.0} MB)",
                            lvl.factor,
                            ch + 1
                        ),
                    );
                }
            }
            if !report_per_ch {
                let frac =
                    (0.05 + 0.95 * (written_bytes as f32 / total_bytes as f32)).clamp(0.05, 1.0);
                let written_mb = written_bytes as f64 / (1024.0 * 1024.0);
                on_step(
                    frac,
                    format!(
                        "正在写入 8-bit 真彩色金字塔 1/{} 层级 ({}/{total} · {written_mb:.0}/{total_mb:.0} MB)",
                        lvl.factor,
                        ov_idx + 1
                    ),
                );
            }
        }
        Ok(())
    }

    pub fn apply_cangling_tags(
        &mut self,
        input: &CanglingCogTagInput<'_>,
        is_analytic: bool,
    ) -> Result<()> {
        apply_cangling_geotiff_tags(&mut self.dataset, input, is_analytic)
    }

    pub fn flush(mut self) {
        self.dataset.flush_cache().ok();
    }
}

/// Complete provenance, geometric/elevation accuracy, footprint, and spectral calibration context
/// injected into staging GeoTIFFs prior to single-pass Cloud-Optimized GeoTIFF (`LAYOUT=COG`) encoding.
pub struct CanglingCogTagInput<'a> {
    pub scene_id: &'a str,
    pub source_path: Option<&'a Path>,
    pub meta: &'a GaofenXmlMetadata,
    pub footprint: &'a FootprintSummary,
    pub grid: &'a OrthoGridSpec,
    pub target_epsg: u32,
    pub dem: &'a DemGrid,
    pub dem_path: Option<&'a Path>,
    pub ref_raster_path: Option<&'a Path>,
    pub coreg: Option<&'a CoregistrationReport>,
    pub pan_fusion: &'a PanFusionModel,
    pub radiometric: &'a RadiometricModel,
    pub compute_backend_used: &'a str,
    pub cog_compression: CogCompression,
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn compute_dem_elevation_stats_m(dem: &DemGrid) -> [f64; 3] {
    if let Some([min_h, max_h, mean_h]) = dem.orthometric_stats_m {
        return [round1(min_h), round1(max_h), round1(mean_h)];
    }
    if dem.data.is_empty() {
        let h = round1(dem.fallback_height_m as f64);
        return [h, h, h];
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum_v = 0.0_f64;
    let mut cnt = 0usize;
    for &v in &dem.data {
        let vf = v as f64;
        if vf.is_finite() {
            min_v = min_v.min(vf);
            max_v = max_v.max(vf);
            sum_v += vf;
            cnt += 1;
        }
    }
    if cnt == 0 {
        let h = round1(dem.fallback_height_m as f64);
        [h, h, h]
    } else {
        [round1(min_v), round1(max_v), round1(sum_v / cnt as f64)]
    }
}

/// Inject three-tier `CANGLING` extension metadata tags (`cangling.cog.v1`) into an open GeoTIFF dataset:
/// 1. Standard TIFF baseline tags (`TIFFTAG_SOFTWARE`, `TIFFTAG_DATETIME`, `TIFFTAG_IMAGEDESCRIPTION`);
/// 2. Dataset-level `TIFF Tag 42112 (GDAL_METADATA)` default-domain `CANGLING_*` flat keys + `CANGLING_JSON`;
/// 3. Per-band descriptions and `CANGLING_*` spectral/radiometric calibration attributes.
pub fn apply_cangling_geotiff_tags(
    ds: &mut Dataset,
    input: &CanglingCogTagInput<'_>,
    is_analytic: bool,
) -> Result<()> {
    let asset_role = if is_analytic {
        "analytic_cog"
    } else {
        "visual_cog"
    };
    let processor_ver = format!("cangling-data/{}", env!("CARGO_PKG_VERSION"));
    let software_tag = format!("{processor_ver} ({})", input.compute_backend_used);
    let tiff_dt = input
        .meta
        .acquisition_time
        .format("%Y:%m:%d %H:%M:%S")
        .to_string();
    let acq_rfc3339 = input.meta.acquisition_time.to_rfc3339();

    let coreg_applied = input.coreg.is_some_and(|c| c.applied);
    let coreg_summary_for_desc = match input.coreg {
        Some(c) if c.applied => format!("Coreg RMSE {:.2}m", c.rmse_after_m),
        _ => "RPC Ortho".to_string(),
    };
    let img_desc = format!(
        "Cangling Ortho COG ({asset_role}) | {} {} | {} | GSD {:.2}m | EPSG:{} | {}",
        input.meta.satellite_id,
        input.meta.sensor_id,
        acq_rfc3339,
        input.grid.target_gsd_m,
        input.target_epsg,
        coreg_summary_for_desc
    );

    // Tier 1: Standard baseline TIFF tags
    ds.set_metadata_item("TIFFTAG_SOFTWARE", &software_tag, "")?;
    ds.set_metadata_item("TIFFTAG_DATETIME", &tiff_dt, "")?;
    ds.set_metadata_item("TIFFTAG_IMAGEDESCRIPTION", &img_desc, "")?;

    // Resolve DEM & reference source basenames
    let dem_base = input
        .dem
        .source_path
        .as_deref()
        .or(input.dem_path)
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("constant_elevation");
    let dem_source_label = if input.dem.geoid_corrected {
        format!("{dem_base} (+EGM2008)")
    } else {
        dem_base.to_string()
    };
    let [elev_min_m, elev_max_m, elev_mean_m] = compute_dem_elevation_stats_m(input.dem);

    let coreg_ref_name = input
        .ref_raster_path
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(ToString::to_string)
        .or_else(|| {
            input.coreg.and_then(|c| {
                Path::new(&c.reference_raster)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(ToString::to_string)
            })
        });

    let pan_mode_str = serde_json::to_value(input.pan_fusion.mode)
        .ok()
        .and_then(|v| v.as_str().map(ToString::to_string))
        .unwrap_or_else(|| format!("{:?}", input.pan_fusion.mode).to_ascii_lowercase());
    let rad_mode_raw = serde_json::to_value(input.radiometric.mode)
        .ok()
        .and_then(|v| v.as_str().map(ToString::to_string))
        .unwrap_or_else(|| format!("{:?}", input.radiometric.mode).to_ascii_lowercase());
    let rad_mode_for_asset = if is_analytic {
        "dn_uint16_ortho".to_string()
    } else {
        format!("{rad_mode_raw}_srgb8")
    };

    // Tier 2: Dataset-level default-domain CANGLING_* flat keys (directly visible in QGIS / ArcGIS / gdalinfo)
    ds.set_metadata_item("CANGLING_SCHEMA", "1.0", "")?;
    ds.set_metadata_item("CANGLING_SCENE_ID", input.scene_id, "")?;
    ds.set_metadata_item("CANGLING_ASSET_ROLE", asset_role, "")?;
    ds.set_metadata_item("CANGLING_PROCESSOR", &processor_ver, "")?;
    ds.set_metadata_item("CANGLING_COMPUTE_BACKEND", input.compute_backend_used, "")?;
    ds.set_metadata_item("CANGLING_SATELLITE", &input.meta.satellite_id, "")?;
    ds.set_metadata_item("CANGLING_SENSOR", &input.meta.sensor_id, "")?;
    ds.set_metadata_item("CANGLING_SOURCE_LEVEL", &input.meta.product_level, "")?;
    ds.set_metadata_item("CANGLING_PRODUCT_LEVEL", "L2A_ORTHO", "")?;
    ds.set_metadata_item("CANGLING_ACQ_TIME_UTC", &acq_rfc3339, "")?;
    ds.set_metadata_item(
        "CANGLING_TARGET_CRS",
        &format!("EPSG:{}", input.target_epsg),
        "",
    )?;
    ds.set_metadata_item(
        "CANGLING_GSD_M",
        &format!("{:.4}", input.grid.target_gsd_m),
        "",
    )?;
    ds.set_metadata_item(
        "CANGLING_AREA_KM2",
        &format!("{:.2}", input.footprint.area_km2),
        "",
    )?;
    if let Some(src_p) = input.source_path {
        if let Some(fname) = src_p.file_name().and_then(|s| s.to_str()) {
            ds.set_metadata_item("CANGLING_SOURCE_NAME", fname, "")?;
        }
        if let Ok(md) = fs::metadata(src_p)
            && md.is_file()
        {
            ds.set_metadata_item("CANGLING_SOURCE_BYTES", &md.len().to_string(), "")?;
        }
    }
    if let Some(cc) = input.meta.cloud_cover {
        ds.set_metadata_item("CANGLING_CLOUD_COVER_PCT", &format!("{cc:.2}"), "")?;
    }
    if let Some(on) = input.meta.off_nadir {
        ds.set_metadata_item("CANGLING_OFF_NADIR_DEG", &format!("{on:.2}"), "")?;
    }
    if let Some(se) = input.meta.sun_elevation {
        ds.set_metadata_item("CANGLING_SUN_ELEV_DEG", &format!("{se:.2}"), "")?;
    }
    if let Some(sa) = input.meta.sun_azimuth {
        ds.set_metadata_item("CANGLING_SUN_AZIM_DEG", &format!("{sa:.2}"), "")?;
    }
    ds.set_metadata_item("CANGLING_DEM_SOURCE", &dem_source_label, "")?;
    ds.set_metadata_item(
        "CANGLING_GEOID_APPLIED",
        if input.dem.geoid_corrected {
            "true"
        } else {
            "false"
        },
        "",
    )?;
    ds.set_metadata_item(
        "CANGLING_ELEV_MIN_MAX_MEAN_M",
        &format!("{elev_min_m:.1},{elev_max_m:.1},{elev_mean_m:.1}"),
        "",
    )?;
    ds.set_metadata_item(
        "CANGLING_COREG_APPLIED",
        if coreg_applied { "true" } else { "false" },
        "",
    )?;
    if let Some(ref ref_lbl) = coreg_ref_name {
        ds.set_metadata_item("CANGLING_COREG_REF", ref_lbl, "")?;
    }
    if let Some(c) = input.coreg {
        ds.set_metadata_item(
            "CANGLING_COREG_INLIERS",
            &format!("{}/{}", c.ransac_inliers, c.matched_tie_points),
            "",
        )?;
        ds.set_metadata_item(
            "CANGLING_COREG_RMSE_BEFORE_M",
            &format!("{:.2}", c.rmse_before_m),
            "",
        )?;
        if c.applied {
            ds.set_metadata_item(
                "CANGLING_COREG_RMSE_M",
                &format!("{:.2}", c.rmse_after_m),
                "",
            )?;
            ds.set_metadata_item(
                "CANGLING_COREG_RMSE_PX",
                &format!("{:.2}", c.rmse_after_px),
                "",
            )?;
        }
    }
    ds.set_metadata_item("CANGLING_PAN_SHARPEN", &pan_mode_str, "")?;
    ds.set_metadata_item("CANGLING_RADIOMETRIC", &rad_mode_for_asset, "")?;
    ds.set_metadata_item(
        "CANGLING_COG_COMPRESS",
        input.cog_compression.gdal_name(),
        "",
    )?;

    // Compact rounded WGS84 [lon, lat] MultiPolygon for CANGLING_JSON (< 3 KB)
    let rounded_bbox = [
        round6(input.footprint.bbox[0]),
        round6(input.footprint.bbox[1]),
        round6(input.footprint.bbox[2]),
        round6(input.footprint.bbox[3]),
    ];
    let rounded_mp: Vec<Vec<Vec<[f64; 2]>>> = input
        .footprint
        .multipolygon
        .iter()
        .map(|poly| {
            poly.iter()
                .map(|ring| {
                    ring.iter()
                        .map(|pt| [round6(pt[0]), round6(pt[1])])
                        .collect()
                })
                .collect()
        })
        .collect();

    let payload = json!({
        "schema": "cangling.cog.v1",
        "scene_id": input.scene_id,
        "asset_role": asset_role,
        "datetime": acq_rfc3339,
        "start_datetime": input.meta.start_datetime.unwrap_or(input.meta.acquisition_time).to_rfc3339(),
        "end_datetime": input.meta.end_datetime.unwrap_or(input.meta.acquisition_time).to_rfc3339(),
        "bbox_epsg4326": rounded_bbox,
        "footprint_epsg4326": {
            "type": "MultiPolygon",
            "coordinates": rounded_mp
        },
        "properties": {
            "platform": input.meta.satellite_id,
            "instruments": [input.meta.sensor_id],
            "gsd": round6(input.grid.target_gsd_m),
            "eo:cloud_cover": input.meta.cloud_cover.map(round2),
            "view:off_nadir": input.meta.off_nadir.map(round2),
            "view:sun_elevation": input.meta.sun_elevation.map(round2),
            "view:sun_azimuth": input.meta.sun_azimuth.map(round2),
            "proj:epsg": input.target_epsg,
            "cangling:target_crs": format!("EPSG:{}", input.target_epsg),
            "cangling:area_km2": round2(input.footprint.area_km2),
            "cangling:source_product_level": input.meta.product_level,
            "cangling:product_level": "L2A_ORTHO",
            "cangling:processor": processor_ver,
            "cangling:compute_backend": input.compute_backend_used,
            "cangling:cog_compression": input.cog_compression.gdal_name(),
            "cangling:pan_sharpen_mode": pan_mode_str,
            "cangling:radiometric_mode": rad_mode_for_asset,
            "cangling:dem_source": dem_base,
            "cangling:geoid_applied": input.dem.geoid_corrected,
            "cangling:elev_min_m": elev_min_m,
            "cangling:elev_max_m": elev_max_m,
            "cangling:elev_mean_m": elev_mean_m,
            "cangling:coregistered": coreg_applied,
            "cangling:coregistration_ref": coreg_ref_name,
            "cangling:coregistration_model": input.coreg.map(|c| c.diagnostics.transform_model.as_str()),
            "cangling:coregistration_skip_reason": input.coreg.and_then(|c| c.skip_reason.as_deref()),
            "cangling:coregistration_inliers": input.coreg.map(|c| c.ransac_inliers),
            "cangling:coregistration_tie_points": input.coreg.map(|c| c.matched_tie_points),
            "cangling:coregistration_rmse_before_m": input.coreg.filter(|c| c.applied).map(|c| round2(c.rmse_before_m)),
            "cangling:coregistration_rmse_m": input.coreg.filter(|c| c.applied).map(|c| round2(c.rmse_after_m)),
            "cangling:coregistration_rmse_px": input.coreg.filter(|c| c.applied).map(|c| round2(c.rmse_after_px)),
        }
    });
    let compact_json = serde_json::to_string(&payload)?;
    ds.set_metadata_item("CANGLING_JSON", &compact_json, "")?;

    // Tier 3: Per-band descriptions & CANGLING_* spectral/radiometric metadata
    let band_count = ds.raster_count();
    if is_analytic {
        if band_count >= 4 {
            let specs = [
                ("Blue (B1, 450-520nm)", "blue", "0.485", "0.070", "450-520"),
                (
                    "Green (B2, 520-590nm)",
                    "green",
                    "0.555",
                    "0.070",
                    "520-590",
                ),
                ("Red (B3, 630-690nm)", "red", "0.660", "0.060", "630-690"),
                ("NIR (B4, 770-890nm)", "nir", "0.830", "0.120", "770-890"),
            ];
            for (i, (desc, cn, wl, fwhm, rng)) in specs.iter().enumerate() {
                let mut rb = ds.rasterband(i + 1)?;
                rb.set_description(desc)?;
                rb.set_metadata_item("CANGLING_COMMON_NAME", cn, "")?;
                rb.set_metadata_item("CANGLING_WAVELENGTH_UM", wl, "")?;
                rb.set_metadata_item("CANGLING_FWHM_UM", fwhm, "")?;
                rb.set_metadata_item("CANGLING_BAND_RANGE_NM", rng, "")?;
                rb.set_metadata_item("CANGLING_UNIT", "DN_UInt16", "")?;
                if let Some(bs) = input.radiometric.bands.get(i) {
                    rb.set_metadata_item(
                        "CANGLING_HAZE_FLOOR_DN",
                        &bs.haze_floor_dn.to_string(),
                        "",
                    )?;
                    rb.set_metadata_item(
                        "CANGLING_STRETCH_RANGE_DN",
                        &format!("{}-{}", bs.low_stretch_dn, bs.high_stretch_dn),
                        "",
                    )?;
                }
            }
        } else if band_count == 1 {
            let mut rb = ds.rasterband(1)?;
            rb.set_description("Panchromatic (B1, 450-900nm)")?;
            rb.set_metadata_item("CANGLING_COMMON_NAME", "pan", "")?;
            rb.set_metadata_item("CANGLING_WAVELENGTH_UM", "0.675", "")?;
            rb.set_metadata_item("CANGLING_FWHM_UM", "0.450", "")?;
            rb.set_metadata_item("CANGLING_BAND_RANGE_NM", "450-900", "")?;
            rb.set_metadata_item("CANGLING_UNIT", "DN_UInt16", "")?;
        }
    } else if band_count >= 4 {
        let visual_specs = [
            (
                "Red (TrueColor 8-bit, 630-690nm)",
                "red",
                Some("0.660"),
                "sRGB_UInt8",
            ),
            (
                "Green (TrueColor 8-bit, 520-590nm)",
                "green",
                Some("0.555"),
                "sRGB_UInt8",
            ),
            (
                "Blue (TrueColor 8-bit, 450-520nm)",
                "blue",
                Some("0.485"),
                "sRGB_UInt8",
            ),
            ("Alpha (Valid Data Opacity)", "alpha", None, "Opacity_UInt8"),
        ];
        for (i, (desc, cn, wl_opt, unit)) in visual_specs.iter().enumerate() {
            let mut rb = ds.rasterband(i + 1)?;
            rb.set_description(desc)?;
            rb.set_metadata_item("CANGLING_COMMON_NAME", cn, "")?;
            if let Some(wl) = wl_opt {
                rb.set_metadata_item("CANGLING_WAVELENGTH_UM", wl, "")?;
            }
            rb.set_metadata_item("CANGLING_UNIT", unit, "")?;
        }
    }

    Ok(())
}

/// Write a standard Cloud-Optimized GeoTIFF (`COG`) in a single pass using `ZSTD` / `LZW` / `DEFLATE`.
/// - For geodetic target CRSs (`EPSG:4490` CGCS2000 or `EPSG:4326` WGS84), packs pre-computed
///   pyramid overviews directly (`OVERVIEWS=FORCE_USE_EXISTING`) with zero reprojection overhead.
/// - For projected target CRSs (e.g. CGCS2000 3°/6° Gauss-Krüger, UTM, EPSG:3857), warps directly
///   into the projected COG via multi-threaded `gdalwarp -of COG`.
#[allow(clippy::too_many_arguments)]
pub fn transcode_staging_to_cog(
    staging_path: &Path,
    cog_dest_path: &Path,
    is_uint16_analytic: bool,
    compression: CogCompression,
    has_gpu_overviews: bool,
    target_epsg: u32,
    target_gsd_m: f64,
) -> Result<()> {
    transcode_staging_to_cog_with_progress(
        staging_path,
        cog_dest_path,
        is_uint16_analytic,
        compression,
        has_gpu_overviews,
        target_epsg,
        target_gsd_m,
        |_, _| {},
    )
}

fn probe_growing_cog_bytes(cog_dest_path: &Path) -> u64 {
    let direct = fs::metadata(cog_dest_path).map(|m| m.len()).unwrap_or(0);
    let tmp_path = PathBuf::from(format!("{}.tmp", cog_dest_path.display()));
    let tmp_len = fs::metadata(&tmp_path).map(|m| m.len()).unwrap_or(0);
    let ovr_tmp_path = PathBuf::from(format!("{}.ovr.tmp", cog_dest_path.display()));
    let ovr_len = fs::metadata(&ovr_tmp_path).map(|m| m.len()).unwrap_or(0);
    direct.max(tmp_len.saturating_add(ovr_len))
}

#[allow(clippy::too_many_arguments)]
pub fn transcode_staging_to_cog_with_progress<F>(
    staging_path: &Path,
    cog_dest_path: &Path,
    is_uint16_analytic: bool,
    compression: CogCompression,
    has_gpu_overviews: bool,
    target_epsg: u32,
    target_gsd_m: f64,
    mut on_tick: F,
) -> Result<()>
where
    F: FnMut(u64, f64),
{
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        let done_ref = &done;
        let worker = s.spawn(move || {
            let res = transcode_staging_to_cog_inner(
                staging_path,
                cog_dest_path,
                is_uint16_analytic,
                compression,
                has_gpu_overviews,
                target_epsg,
                target_gsd_m,
            );
            done_ref.store(true, Ordering::Relaxed);
            res
        });

        let started = Instant::now();
        let mut ticks: u64 = 0;
        while !done.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(250));
            if done.load(Ordering::Relaxed) {
                break;
            }
            ticks += 1;
            if ticks.is_multiple_of(4) {
                let bytes = probe_growing_cog_bytes(cog_dest_path);
                on_tick(bytes, started.elapsed().as_secs_f64());
            }
        }
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("COG writer thread panicked"))?
    })
}

#[allow(clippy::too_many_arguments)]
fn transcode_staging_to_cog_inner(
    staging_path: &Path,
    cog_dest_path: &Path,
    is_uint16_analytic: bool,
    compression: CogCompression,
    has_gpu_overviews: bool,
    target_epsg: u32,
    target_gsd_m: f64,
) -> Result<()> {
    if cog_dest_path.exists() {
        fs::remove_file(cog_dest_path).ok();
    }

    if target_epsg != 4490 && target_epsg != 4326 {
        let comp_str = compression.gdal_name();
        let mut cmd = Command::new("gdalwarp");
        cmd.arg("-of")
            .arg("COG")
            .arg("-t_srs")
            .arg(format!("EPSG:{target_epsg}"))
            .arg("-r")
            .arg("bilinear")
            .arg("-multi")
            .arg("-wo")
            .arg("NUM_THREADS=ALL_CPUS")
            .arg("-co")
            .arg(format!("COMPRESS={comp_str}"))
            .arg("-co")
            .arg(format!("OVERVIEW_COMPRESS={comp_str}"))
            .arg("-co")
            .arg("BLOCKSIZE=512")
            .arg("-co")
            .arg("OVERVIEWS=AUTO")
            .arg("-co")
            .arg("NUM_THREADS=ALL_CPUS")
            .arg("-co")
            .arg("BIGTIFF=IF_SAFER");

        if let Ok(srs) = SpatialRef::from_epsg(target_epsg)
            && srs.is_projected()
            && target_gsd_m > 0.0
        {
            let res_str = format!("{target_gsd_m:.6}");
            cmd.arg("-tr").arg(&res_str).arg(&res_str);
        }
        if compression == CogCompression::Zstd {
            cmd.arg("-co").arg("LEVEL=3");
        }
        if is_uint16_analytic {
            cmd.arg("-srcnodata")
                .arg("0")
                .arg("-dstnodata")
                .arg("0")
                .arg("-co")
                .arg("PREDICTOR=2")
                .arg("-co")
                .arg("OVERVIEW_PREDICTOR=2");
        }
        cmd.arg(staging_path).arg(cog_dest_path);

        let output = cmd
            .output()
            .with_context(|| format!("failed to spawn gdalwarp for EPSG:{target_epsg}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "gdalwarp to EPSG:{target_epsg} failed (status {:?}): {}",
                output.status.code(),
                stderr.trim()
            );
        }
        return Ok(());
    }

    let src_ds = Dataset::open(staging_path)
        .with_context(|| format!("failed to open staging GeoTIFF {}", staging_path.display()))?;
    let cog_driver = DriverManager::get_driver_by_name("COG")
        .context("GDAL COG driver is not enabled in this build")?;

    let comp_str = compression.gdal_name();
    let comp_opt = format!("COMPRESS={comp_str}");
    let ov_comp_opt = format!("OVERVIEW_COMPRESS={comp_str}");
    let overviews_mode = if has_gpu_overviews {
        "OVERVIEWS=FORCE_USE_EXISTING"
    } else {
        "OVERVIEWS=AUTO"
    };

    let mut opts_vec: Vec<&str> = vec![
        &comp_opt,
        &ov_comp_opt,
        "BLOCKSIZE=512",
        overviews_mode,
        "NUM_THREADS=ALL_CPUS",
        "BIGTIFF=IF_SAFER",
    ];
    if compression == CogCompression::Zstd {
        opts_vec.push("LEVEL=3");
    }
    if is_uint16_analytic {
        opts_vec.push("PREDICTOR=2");
        opts_vec.push("OVERVIEW_PREDICTOR=2");
    }

    let cog_opts = RasterCreationOptions::from_iter(opts_vec);
    let mut cog_ds = src_ds
        .create_copy(&cog_driver, cog_dest_path, &cog_opts)
        .with_context(|| format!("failed to create COG {}", cog_dest_path.display()))?;
    cog_ds.flush_cache().ok();
    Ok(())
}

/// Encode `quicklook.webp` directly from the in-memory GPU-downsampled RGBA8 pyramid levels
/// (zero disk re-read!), falling back to `rgba_staging_path` only when pyramid levels are empty
/// (e.g. tiny scenes `<= 512 px`).
pub fn export_quicklook_webp_from_pyramid(
    pyramid: &[PyramidLevel<u8>],
    rgba_staging_path: &Path,
    webp_dest_path: &Path,
    max_dim: usize,
) -> Result<()> {
    if let Some(chosen) = pyramid
        .iter()
        .find(|lvl| lvl.width.max(lvl.height) <= max_dim * 2)
        .or_else(|| pyramid.last())
    {
        let img = RgbaImage::from_raw(
            chosen.width as u32,
            chosen.height as u32,
            chosen.pixels.clone(),
        )
        .context("failed to build RgbaImage from GPU pyramid level")?;
        let final_img = if chosen.width.max(chosen.height) > max_dim {
            let scale = max_dim as f64 / (chosen.width.max(chosen.height) as f64);
            let nw = ((chosen.width as f64 * scale).round() as u32).max(1);
            let nh = ((chosen.height as f64 * scale).round() as u32).max(1);
            image::imageops::resize(&img, nw, nh, FilterType::Triangle)
        } else {
            img
        };
        final_img
            .save_with_format(webp_dest_path, ImageFormat::WebP)
            .with_context(|| {
                format!(
                    "failed to encode WebP quicklook {}",
                    webp_dest_path.display()
                )
            })?;
        return Ok(());
    }

    export_quicklook_webp(rgba_staging_path, webp_dest_path, max_dim)
}

/// Fallback quicklook encoder reading directly from a small (`<= 512 px`) staging GeoTIFF.
pub fn export_quicklook_webp(
    rgba_staging_path: &Path,
    webp_dest_path: &Path,
    max_dim: usize,
) -> Result<()> {
    let ds = Dataset::open(rgba_staging_path)?;
    let (w, h) = ds.raster_size();
    let scale = (max_dim as f64 / (w.max(h) as f64)).min(1.0);
    let out_w = ((w as f64 * scale).round() as usize).max(1);
    let out_h = ((h as f64 * scale).round() as usize).max(1);

    let mut rgba = vec![0u8; out_w * out_h * 4];
    for c in 0..4 {
        let rb = ds.rasterband(c + 1)?;
        let buf = rb.read_as::<u8>(
            (0, 0),
            (w, h),
            (out_w, out_h),
            Some(gdal::raster::ResampleAlg::Bilinear),
        )?;
        for (i, &v) in buf.data().iter().enumerate() {
            rgba[i * 4 + c] = v;
        }
    }

    let img = RgbaImage::from_raw(out_w as u32, out_h as u32, rgba)
        .context("failed to construct RgbaImage for quicklook")?;
    img.save_with_format(webp_dest_path, ImageFormat::WebP)
        .with_context(|| {
            format!(
                "failed to encode WebP quicklook {}",
                webp_dest_path.display()
            )
        })?;
    Ok(())
}

/// Write a STAC 1.0.0 compliant `stac_item.json` following `AGENTS.md` mandatory geospatial invariants
/// (WGS84 `EPSG:4326` `[lon, lat]`, `MultiPolygon`, UTC `TIMESTAMPTZ`, `eo:*`, `view:*`, `cangling:*`).
#[allow(clippy::too_many_arguments)]
pub fn write_stac_item_json(
    dest_path: &Path,
    scene_id: &str,
    meta: &GaofenXmlMetadata,
    footprint: &FootprintSummary,
    grid: &OrthoGridSpec,
    pan_fusion: &PanFusionModel,
    radiometric: &RadiometricModel,
    coreg: Option<&CoregistrationReport>,
    compute_backend_used: &str,
    cog_compression: CogCompression,
    has_visual_cog: bool,
    target_epsg: u32,
) -> Result<()> {
    let band_defs = if grid.band_count >= 4 {
        json!([
            {"name": "B1", "common_name": "blue",  "center_wavelength": 0.485},
            {"name": "B2", "common_name": "green", "center_wavelength": 0.555},
            {"name": "B3", "common_name": "red",   "center_wavelength": 0.660},
            {"name": "B4", "common_name": "nir",   "center_wavelength": 0.830}
        ])
    } else {
        json!([{"name": "B1", "common_name": "pan"}])
    };

    let mut assets = serde_json::Map::new();
    assets.insert(
        "analytic".to_string(),
        json!({
            "href": "./analytic_cog.tif",
            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            "title": "16-bit Orthorectified Analytic COG",
            "roles": ["data", "analytic"],
            "eo:bands": band_defs
        }),
    );
    if has_visual_cog {
        assets.insert(
            "visual".to_string(),
            json!({
                "href": "./visual_cog.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "title": "8-bit True-Color Dehazed Visual COG",
                "roles": ["visual"]
            }),
        );
    }
    assets.insert(
        "thumbnail".to_string(),
        json!({
            "href": "./quicklook.webp",
            "type": "image/webp",
            "title": "Transparent RGBA WebP Quicklook",
            "roles": ["thumbnail", "overview"]
        }),
    );
    assets.insert(
        "metadata".to_string(),
        json!({
            "href": "./preprocess_report.json",
            "type": "application/json",
            "title": "cangling-data Preprocessing Provenance Report",
            "roles": ["metadata"]
        }),
    );
    assets.insert(
        "accuracy_report_html".to_string(),
        json!({
            "href": "./accuracy_report.html",
            "type": "text/html; charset=utf-8",
            "title": "Self-Contained Geometric & Elevation Accuracy Report (HTML)",
            "roles": ["metadata"]
        }),
    );
    assets.insert(
        "accuracy_report".to_string(),
        json!({
            "href": "./accuracy_report.md",
            "type": "text/markdown; charset=utf-8",
            "title": "Geometric & Elevation Accuracy Report (Markdown)",
            "roles": ["metadata"]
        }),
    );
    assets.insert(
        "accuracy_report_json".to_string(),
        json!({
            "href": "./accuracy_report.json",
            "type": "application/json",
            "title": "Geometric & Elevation Accuracy Report (JSON)",
            "roles": ["metadata"]
        }),
    );

    let stac = json!({
        "stac_version": "1.0.0",
        "stac_extensions": [
            "https://stac-extensions.github.io/eo/v1.1.0/schema.json",
            "https://stac-extensions.github.io/view/v1.0.0/schema.json",
            "https://stac-extensions.github.io/projection/v1.1.0/schema.json"
        ],
        "type": "Feature",
        "id": scene_id,
        "bbox": footprint.bbox,
        "geometry": {
            "type": "MultiPolygon",
            "coordinates": footprint.multipolygon
        },
        "properties": {
            "datetime": meta.acquisition_time.to_rfc3339(),
            "start_datetime": meta.start_datetime.unwrap_or(meta.acquisition_time).to_rfc3339(),
            "end_datetime": meta.end_datetime.unwrap_or(meta.acquisition_time).to_rfc3339(),
            "created": Utc::now().to_rfc3339(),
            "platform": meta.satellite_id,
            "instruments": [meta.sensor_id],
            "gsd": grid.target_gsd_m,
            "eo:cloud_cover": meta.cloud_cover,
            "view:off_nadir": meta.off_nadir,
            "view:sun_azimuth": meta.sun_azimuth,
            "view:sun_elevation": meta.sun_elevation,
            "proj:epsg": target_epsg,
            "proj:shape": [grid.height, grid.width],
            "proj:transform": grid.geo_transform(),
            "cangling:target_crs": format!("EPSG:{target_epsg}"),
            "cangling:area_km2": footprint.area_km2,
            "cangling:source_product_level": meta.product_level,
            "cangling:processor": format!("cangling-data/{}", env!("CARGO_PKG_VERSION")),
            "cangling:compute_backend": compute_backend_used,
            "cangling:cog_compression": cog_compression.gdal_name(),
            "cangling:gpu_overviews": true,
            "cangling:pan_sharpen_mode": pan_fusion.mode,
            "cangling:radiometric_mode": radiometric.mode,
            "cangling:coregistered": coreg.is_some_and(|c| c.applied),
            "cangling:coregistration_rmse_m": coreg.filter(|c| c.applied).map(|c| c.rmse_after_m)
        },
        "assets": assets,
        "links": []
    });

    let pretty = serde_json::to_string_pretty(&stac)?;
    fs::write(dest_path, pretty)
        .with_context(|| format!("failed to write STAC item {}", dest_path.display()))?;
    Ok(())
}

pub fn describe_asset(role: &str, path: &Path) -> Result<GeneratedAssetInfo> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open output asset {}", path.display()))?;
    let meta = file.metadata()?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let sha256 = format!("{:x}", hasher.finalize());
    Ok(GeneratedAssetInfo {
        role: role.to_string(),
        path: path.display().to_string(),
        file_size_bytes: meta.len(),
        sha256,
    })
}

fn configure_geodetic_georef(ds: &mut Dataset, grid: &OrthoGridSpec, epsg_code: u32) -> Result<()> {
    ds.set_geo_transform(&grid.geo_transform())
        .context("failed to set GeoTransform")?;
    let mut srs = SpatialRef::from_epsg(epsg_code)
        .with_context(|| format!("failed to build EPSG:{epsg_code} SpatialRef"))?;
    srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    ds.set_spatial_ref(&srs)
        .with_context(|| format!("failed to assign EPSG:{epsg_code} SpatialRef"))?;
    Ok(())
}

#[allow(dead_code)]
fn _assert_gdal_types<T: GdalType>() {}
