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
use gdal::{Dataset, DriverManager};
use image::{ImageFormat, RgbaImage, imageops::FilterType};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::coregister::CoregistrationReport;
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

    pub fn flush(mut self) {
        self.dataset.flush_cache().ok();
    }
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
