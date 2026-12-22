use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};
use gdal::{Dataset, Metadata as _};

use crate::base_data::BaseDataRegistry;

/// Bilinear elevation sampler backed either by a constant fallback height or a WGS84 (`EPSG:4326`)
/// float32 elevation grid extracted from a DEM GeoTIFF / VRT and normalized to WGS84/CGCS2000
/// ellipsoidal height (`h = H_orthometric + N_geoid`) required by satellite RPC models.
#[derive(Debug, Clone)]
pub struct DemGrid {
    /// West-most top-left corner longitude (degrees, EPSG:4326)
    pub origin_lon: f64,
    /// North-most top-left corner latitude (degrees, EPSG:4326)
    pub origin_lat: f64,
    /// Positive longitude step per column (degrees/px)
    pub pixel_dlon: f64,
    /// Positive latitude step per row going south (degrees/px)
    pub pixel_dlat: f64,
    pub width: usize,
    pub height: usize,
    pub fallback_height_m: f32,
    pub data: Vec<f32>,
    /// Actual primary DEM path used (helpful when resolved automatically from `cangling-base-data`)
    pub source_path: Option<PathBuf>,
    /// Fraction `[0.0..1.0]` of DEM posts populated from valid primary DEM pixels before fallback
    pub valid_coverage_ratio: f64,
    /// Whether orthometric/geoid heights were converted to WGS84 ellipsoidal heights (`h = H + N`)
    pub geoid_corrected: bool,
    /// Geoid undulation model name (e.g. `EGM2008 (us_nga_egm08_25.tif)`) when applied
    pub geoid_model_name: Option<String>,
    /// Mean geoid undulation `N` (meters) added across the scene DEM window
    pub mean_geoid_undulation_m: Option<f64>,
    /// Pre-conversion orthometric/sea-level elevation stats `[min_m, max_m, mean_m]` over the scene window
    pub orthometric_stats_m: Option<[f64; 3]>,
}

impl DemGrid {
    /// Create a trivial 2x2 constant-elevation DEM covering any bounding box.
    pub fn constant(bbox_wgs84: [f64; 4], height_m: f64) -> Self {
        let min_lon = bbox_wgs84[0] - 0.5;
        let min_lat = bbox_wgs84[1] - 0.5;
        let max_lon = bbox_wgs84[2] + 0.5;
        let max_lat = bbox_wgs84[3] + 0.5;
        let h = height_m as f32;
        Self {
            origin_lon: min_lon,
            origin_lat: max_lat,
            pixel_dlon: (max_lon - min_lon).max(1e-3),
            pixel_dlat: (max_lat - min_lat).max(1e-3),
            width: 2,
            height: 2,
            fallback_height_m: h,
            data: vec![h; 4],
            source_path: None,
            valid_coverage_ratio: 0.0,
            geoid_corrected: false,
            geoid_model_name: None,
            mean_geoid_undulation_m: None,
            orthometric_stats_m: None,
        }
    }

    /// Load a DEM subset covering `bbox_wgs84` (`[min_lon, min_lat, max_lon, max_lat]`) with margin,
    /// automatically converting orthometric/geoid heights (EGM2008 / EGM96) to WGS84/CGCS2000
    /// ellipsoidal heights when a geoid grid is available.
    pub fn from_geotiff(path: &Path, bbox_wgs84: [f64; 4], fallback_height_m: f64) -> Result<Self> {
        Self::from_candidates_with_base_dir(
            std::slice::from_ref(&path.to_path_buf()),
            bbox_wgs84,
            fallback_height_m,
            None,
        )
    }

    /// Load the optimal DEM from an ordered list of candidate paths (e.g. `[custom_5m, china_cop30.vrt, global_etopo2022.vrt]`).
    /// - If the primary candidate has `< 2%` valid non-NoData pixels over `bbox_wgs84` (e.g. scene outside China),
    ///   seamlessly falls back to the next candidate.
    /// - If the primary candidate partially covers the scene (e.g. coastal China where open ocean is VRT NoData),
    ///   fills missing NoData posts from the global fallback DEM (clamping negative ocean bathymetry to `0.0 m` sea surface)
    ///   before applying EGM geoid-to-ellipsoid height conversion.
    pub fn from_candidates_with_base_dir(
        candidates: &[PathBuf],
        bbox_wgs84: [f64; 4],
        fallback_height_m: f64,
        explicit_base_dir: Option<&Path>,
    ) -> Result<Self> {
        if candidates.is_empty() {
            return Ok(Self::constant(bbox_wgs84, fallback_height_m));
        }

        let mut loaded_primary: Option<(RawDemWindow, PathBuf)> = None;
        let mut primary_idx = 0usize;

        for (idx, cand) in candidates.iter().enumerate() {
            match load_raw_dem_window(cand, bbox_wgs84) {
                Ok(win) if win.valid_ratio >= 0.02 || idx + 1 == candidates.len() => {
                    loaded_primary = Some((win, cand.clone()));
                    primary_idx = idx;
                    break;
                }
                Ok(_) => continue,
                Err(err) => {
                    if candidates.len() == 1 {
                        return Err(err);
                    }
                }
            }
        }

        let Some((mut raw_win, chosen_path)) = loaded_primary else {
            return Ok(Self::constant(bbox_wgs84, fallback_height_m));
        };

        if raw_win.valid_ratio < 0.001 {
            return Ok(Self::constant(bbox_wgs84, fallback_height_m));
        }

        // Fill partial NoData gaps (e.g. coastal ocean cells outside China COP-30 land tiles)
        // from lower-priority fallback DEMs (clamping negative bathymetry to 0.0m mean sea level),
        // or fallback_height_m when no secondary DEM is available.
        if raw_win.valid_ratio < 0.999 {
            let mut secondary_win: Option<(RawDemWindow, bool)> = None;
            for sec_path in candidates.iter().skip(primary_idx + 1) {
                if let Ok(mut sec) = load_raw_dem_window(sec_path, bbox_wgs84)
                    && sec.valid_ratio > 0.01
                {
                    let is_bathy = sec_path
                        .to_string_lossy()
                        .to_ascii_lowercase()
                        .contains("etopo");
                    fill_remaining_nans(&mut sec.data, 0.0);
                    secondary_win = Some((sec, is_bathy));
                    break;
                }
            }

            if let Some((sec, is_bathy)) = secondary_win {
                for r in 0..raw_win.height {
                    let lat = raw_win.origin_lat - (r as f64 + 0.5) * raw_win.pixel_dlat;
                    for c in 0..raw_win.width {
                        let idx = r * raw_win.width + c;
                        if !raw_win.data[idx].is_finite() {
                            let lon = raw_win.origin_lon + (c as f64 + 0.5) * raw_win.pixel_dlon;
                            let mut h = sec.sample_height(lon, lat);
                            if is_bathy && h < 0.0 {
                                // Optical satellites image the sea surface (~0m EGM2008), not seafloor bathymetry
                                h = 0.0;
                            }
                            raw_win.data[idx] = h;
                        }
                    }
                }
            } else {
                // In coastal COP-30 scenes without ETOPO fallback, sea level 0.0m is safer if minimum land elevation is near sea level
                let min_valid = raw_win
                    .data
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f32::INFINITY, f32::min);
                let fill_val = if min_valid.is_finite() && min_valid <= 35.0 {
                    0.0_f32
                } else {
                    fallback_height_m as f32
                };
                fill_remaining_nans(&mut raw_win.data, fill_val);
            }
        }

        // Clamp ocean bathymetry when global ETOPO2022 itself was selected as primary over open ocean/islands
        if chosen_path
            .to_string_lossy()
            .to_ascii_lowercase()
            .contains("etopo")
        {
            for v in &mut raw_win.data {
                if v.is_finite() && *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
        fill_remaining_nans(&mut raw_win.data, fallback_height_m as f32);

        let mut grid = Self {
            origin_lon: raw_win.origin_lon,
            origin_lat: raw_win.origin_lat,
            pixel_dlon: raw_win.pixel_dlon,
            pixel_dlat: raw_win.pixel_dlat,
            width: raw_win.width,
            height: raw_win.height,
            fallback_height_m: fallback_height_m as f32,
            data: raw_win.data,
            source_path: Some(chosen_path.clone()),
            valid_coverage_ratio: raw_win.valid_ratio,
            geoid_corrected: false,
            geoid_model_name: None,
            mean_geoid_undulation_m: None,
            orthometric_stats_m: None,
        };

        // Convert orthometric/geoid heights (EGM2008 / EGM96) -> WGS84/CGCS2000 ellipsoidal heights (h = H + N)
        if !raw_win.is_already_ellipsoidal
            && !env_requests_raw_ellipsoid_datum()
            && let Some(geoid_path) = BaseDataRegistry::discover_geoid_grid(explicit_base_dir)
            && let Ok(geoid) = GeoidWindow::load(&geoid_path, bbox_wgs84)
        {
            let (o_min, o_max, o_mean) = grid.elevation_stats();
            grid.orthometric_stats_m = Some([o_min, o_max, o_mean]);

            let mut sum_n = 0.0_f64;
            let total = grid.width * grid.height;
            for r in 0..grid.height {
                let lat = grid.origin_lat - (r as f64 + 0.5) * grid.pixel_dlat;
                for c in 0..grid.width {
                    let lon = grid.origin_lon + (c as f64 + 0.5) * grid.pixel_dlon;
                    let n_m = geoid.sample_undulation(lon, lat);
                    grid.data[r * grid.width + c] += n_m as f32;
                    sum_n += n_m;
                }
            }
            if total > 0 {
                let mean_n = sum_n / total as f64;
                grid.fallback_height_m += mean_n as f32;
                grid.geoid_corrected = true;
                grid.geoid_model_name = Some(geoid.model_label);
                grid.mean_geoid_undulation_m = Some(mean_n);
            }
        }

        Ok(grid)
    }

    /// Sample terrain elevation (meters, WGS84 ellipsoidal height) at WGS84 `(lon_deg, lat_deg)` via bilinear interpolation.
    #[inline]
    pub fn sample_height(&self, lon_deg: f64, lat_deg: f64) -> f64 {
        let fx = (lon_deg - self.origin_lon) / self.pixel_dlon - 0.5;
        let fy = (self.origin_lat - lat_deg) / self.pixel_dlat - 0.5;
        sample_bilinear_clamped(&self.data, self.width, self.height, fx, fy) as f64
    }

    /// Compute `(min_m, max_m, mean_m)` elevation statistics over the loaded DEM grid.
    pub fn elevation_stats(&self) -> (f64, f64, f64) {
        if self.data.is_empty() {
            let h = self.fallback_height_m as f64;
            return (h, h, h);
        }
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for &v in &self.data {
            if v.is_finite() {
                let f = v as f64;
                if f < min_v {
                    min_v = f;
                }
                if f > max_v {
                    max_v = f;
                }
                sum += f;
                count += 1;
            }
        }
        if count == 0 {
            let h = self.fallback_height_m as f64;
            (h, h, h)
        } else {
            (min_v, max_v, sum / count as f64)
        }
    }
}

struct RawDemWindow {
    origin_lon: f64,
    origin_lat: f64,
    pixel_dlon: f64,
    pixel_dlat: f64,
    width: usize,
    height: usize,
    /// Invalid / NoData posts are marked as `f32::NAN` so callers can cascade multi-tier DEMs cleanly.
    data: Vec<f32>,
    valid_ratio: f64,
    is_already_ellipsoidal: bool,
}

impl RawDemWindow {
    #[inline]
    fn sample_height(&self, lon_deg: f64, lat_deg: f64) -> f32 {
        let fx = (lon_deg - self.origin_lon) / self.pixel_dlon - 0.5;
        let fy = (self.origin_lat - lat_deg) / self.pixel_dlat - 0.5;
        sample_bilinear_clamped(&self.data, self.width, self.height, fx, fy)
    }
}

fn env_requests_raw_ellipsoid_datum() -> bool {
    for key in ["CANGLING_DEM_DATUM", "GF_DEM_DATUM"] {
        if let Ok(v) = std::env::var(key) {
            let norm = v.trim().to_ascii_lowercase();
            if matches!(
                norm.as_str(),
                "ellipsoid" | "ellipsoidal" | "wgs84_ellipsoid"
            ) {
                return true;
            }
        }
    }
    false
}

fn dataset_is_explicitly_ellipsoidal(ds: &Dataset) -> bool {
    if let Some(v) = ds.metadata_item("VERTICAL_DATUM", "")
        && v.to_ascii_uppercase().contains("ELLIPSOID")
    {
        return true;
    }
    if let Ok(srs) = ds.spatial_ref()
        && let Ok(wkt) = srs.to_wkt()
    {
        let upper = wkt.to_ascii_uppercase();
        // EPSG:4979 / 3D geographic CRS with explicit ellipsoidal vertical axis and no geoid VERTCRS
        if (upper.contains("AUTHORITY[\"EPSG\",\"4979\"]") || upper.contains("ID[\"EPSG\",4979]"))
            && !upper.contains("EGM")
            && !upper.contains("VERTCRS")
        {
            return true;
        }
    }
    false
}

fn load_raw_dem_window(path: &Path, bbox_wgs84: [f64; 4]) -> Result<RawDemWindow> {
    let ds = Dataset::open(path)
        .with_context(|| format!("failed to open DEM dataset {}", path.display()))?;
    let (ds_w, ds_h) = ds.raster_size();
    if ds_w < 2 || ds_h < 2 {
        bail!("DEM raster {} is too small ({ds_w}x{ds_h})", path.display());
    }
    let gt = ds
        .geo_transform()
        .with_context(|| format!("DEM {} lacks GeoTransform", path.display()))?;
    let band = ds.rasterband(1).context("failed to read DEM band 1")?;
    let nodata = band.no_data_value();
    let is_already_ellipsoidal = dataset_is_explicitly_ellipsoidal(&ds);

    let margin = 0.03_f64;
    let min_lon = bbox_wgs84[0] - margin;
    let min_lat = bbox_wgs84[1] - margin;
    let max_lon = bbox_wgs84[2] + margin;
    let max_lat = bbox_wgs84[3] + margin;

    let mut wgs84 = SpatialRef::from_epsg(4326).context("create EPSG:4326 SpatialRef")?;
    wgs84.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);

    let is_geographic_4326 = if let Ok(mut srs) = ds.spatial_ref() {
        srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        srs.is_geographic() && gt[2].abs() < 1e-12 && gt[4].abs() < 1e-12 && gt[5] < 0.0
    } else {
        gt[2].abs() < 1e-12 && gt[4].abs() < 1e-12 && gt[5] < 0.0 && gt[0].abs() <= 180.5
    };

    if is_geographic_4326 {
        let dlon = gt[1];
        let dlat = -gt[5];
        let raw_c0 = ((min_lon - gt[0]) / dlon).floor() as isize;
        let raw_c1 = ((max_lon - gt[0]) / dlon).ceil() as isize;
        let raw_r0 = ((gt[3] - max_lat) / dlat).floor() as isize;
        let raw_r1 = ((gt[3] - min_lat) / dlat).ceil() as isize;

        if raw_c1 <= 0 || raw_c0 >= ds_w as isize || raw_r1 <= 0 || raw_r0 >= ds_h as isize {
            return Ok(RawDemWindow {
                origin_lon: min_lon,
                origin_lat: max_lat,
                pixel_dlon: dlon,
                pixel_dlat: dlat,
                width: 2,
                height: 2,
                data: vec![f32::NAN; 4],
                valid_ratio: 0.0,
                is_already_ellipsoidal,
            });
        }

        let col0 = raw_c0.clamp(0, ds_w as isize - 1) as usize;
        let col1 = raw_c1.clamp(1, ds_w as isize) as usize;
        let row0 = raw_r0.clamp(0, ds_h as isize - 1) as usize;
        let row1 = raw_r1.clamp(1, ds_h as isize) as usize;

        if col1 <= col0 || row1 <= row0 {
            return Ok(RawDemWindow {
                origin_lon: min_lon,
                origin_lat: max_lat,
                pixel_dlon: dlon,
                pixel_dlat: dlat,
                width: 2,
                height: 2,
                data: vec![f32::NAN; 4],
                valid_ratio: 0.0,
                is_already_ellipsoidal,
            });
        }

        let win_w = (col1 - col0).max(2).min(ds_w - col0);
        let win_h = (row1 - row0).max(2).min(ds_h - row0);
        let buf_w = win_w.min(4096);
        let buf_h = win_h.min(4096);
        let buf = band
            .read_as::<f32>(
                (col0 as isize, row0 as isize),
                (win_w, win_h),
                (buf_w, buf_h),
                None,
            )
            .context("failed to read DEM elevation window")?;
        let mut data = buf.into_shape_and_vec().1;
        let valid_ratio = mark_invalid_dem_as_nan(&mut data, nodata);

        let eff_dlon = dlon * (win_w as f64 / buf_w as f64);
        let eff_dlat = dlat * (win_h as f64 / buf_h as f64);

        return Ok(RawDemWindow {
            origin_lon: gt[0] + col0 as f64 * dlon,
            origin_lat: gt[3] - row0 as f64 * dlat,
            pixel_dlon: eff_dlon,
            pixel_dlat: eff_dlat,
            width: buf_w,
            height: buf_h,
            data,
            valid_ratio,
            is_already_ellipsoidal,
        });
    }

    // Projected DEM (e.g. CGCS2000 Gauss-Kruger / UTM): read ONLY the overlapping sub-window!
    let mut dem_srs = ds
        .spatial_ref()
        .context("projected DEM requires a valid CRS")?;
    dem_srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    let ct = CoordTransform::new(&wgs84, &dem_srs)
        .context("failed to create WGS84 -> DEM CRS transform")?;

    let det = gt[1] * gt[5] - gt[2] * gt[4];
    if det.abs() < 1e-15 {
        bail!("singular DEM GeoTransform");
    }

    // Probe 3x3 WGS84 points to bound the required projected source pixel window
    let mut bx = Vec::with_capacity(9);
    let mut by = Vec::with_capacity(9);
    let mut bz = vec![0.0_f64; 9];
    for ry in 0..3 {
        let lat = min_lat + (ry as f64 * 0.5) * (max_lat - min_lat);
        for rx in 0..3 {
            let lon = min_lon + (rx as f64 * 0.5) * (max_lon - min_lon);
            bx.push(lon);
            by.push(lat);
        }
    }
    ct.transform_coords(&mut bx, &mut by, &mut bz)
        .context("failed to transform scene bbox into DEM CRS")?;

    let mut min_px = f64::INFINITY;
    let mut max_px = f64::NEG_INFINITY;
    let mut min_py = f64::INFINITY;
    let mut max_py = f64::NEG_INFINITY;
    for i in 0..9 {
        let dx = bx[i] - gt[0];
        let dy = by[i] - gt[3];
        let px = (gt[5] * dx - gt[2] * dy) / det;
        let py = (-gt[4] * dx + gt[1] * dy) / det;
        min_px = min_px.min(px);
        max_px = max_px.max(px);
        min_py = min_py.min(py);
        max_py = max_py.max(py);
    }

    if max_px <= 0.0 || min_px >= ds_w as f64 || max_py <= 0.0 || min_py >= ds_h as f64 {
        return Ok(RawDemWindow {
            origin_lon: min_lon,
            origin_lat: max_lat,
            pixel_dlon: (max_lon - min_lon).max(1e-3),
            pixel_dlat: (max_lat - min_lat).max(1e-3),
            width: 2,
            height: 2,
            data: vec![f32::NAN; 4],
            valid_ratio: 0.0,
            is_already_ellipsoidal,
        });
    }

    let pad = 6.0;
    let col0 = ((min_px - pad).floor() as isize).clamp(0, ds_w as isize - 1) as usize;
    let col1 = ((max_px + pad).ceil() as isize).clamp(1, ds_w as isize) as usize;
    let row0 = ((min_py - pad).floor() as isize).clamp(0, ds_h as isize - 1) as usize;
    let row1 = ((max_py + pad).ceil() as isize).clamp(1, ds_h as isize) as usize;
    let win_w = (col1 - col0).max(2).min(ds_w - col0);
    let win_h = (row1 - row0).max(2).min(ds_h - row0);
    let buf_w = win_w.min(4096);
    let buf_h = win_h.min(4096);
    let scale_x = buf_w as f64 / win_w as f64;
    let scale_y = buf_h as f64 / win_h as f64;

    let sub_buf = band
        .read_as::<f32>(
            (col0 as isize, row0 as isize),
            (win_w, win_h),
            (buf_w, buf_h),
            None,
        )
        .context("failed to read projected DEM window")?;
    let mut src_data = sub_buf.into_shape_and_vec().1;
    let _ = mark_invalid_dem_as_nan(&mut src_data, nodata);

    let proj_gsd_m = 0.5 * (gt[1].hypot(gt[2]) + gt[4].hypot(gt[5]));
    let step_deg = (proj_gsd_m / 111_132.92).clamp(0.000_045, 0.000_277_777_8);
    let grid_w = (((max_lon - min_lon) / step_deg).ceil() as usize).clamp(4, 4096);
    let grid_h = (((max_lat - min_lat) / step_deg).ceil() as usize).clamp(4, 4096);
    let pixel_dlon = (max_lon - min_lon) / grid_w as f64;
    let pixel_dlat = (max_lat - min_lat) / grid_h as f64;

    let mut xs = Vec::with_capacity(grid_w * grid_h);
    let mut ys = Vec::with_capacity(grid_w * grid_h);
    let mut zs = vec![0.0_f64; grid_w * grid_h];
    for r in 0..grid_h {
        let lat = max_lat - (r as f64 + 0.5) * pixel_dlat;
        for c in 0..grid_w {
            let lon = min_lon + (c as f64 + 0.5) * pixel_dlon;
            xs.push(lon);
            ys.push(lat);
        }
    }
    ct.transform_coords(&mut xs, &mut ys, &mut zs)
        .context("failed to transform WGS84 grid into DEM CRS")?;

    let mut data = Vec::with_capacity(grid_w * grid_h);
    let mut valid_cnt = 0usize;
    for i in 0..(grid_w * grid_h) {
        let dx = xs[i] - gt[0];
        let dy = ys[i] - gt[3];
        let full_px = (gt[5] * dx - gt[2] * dy) / det;
        let full_py = (-gt[4] * dx + gt[1] * dy) / det;
        let local_px = (full_px - col0 as f64) * scale_x - 0.5;
        let local_py = (full_py - row0 as f64) * scale_y - 0.5;
        if local_px >= -0.5
            && local_py >= -0.5
            && local_px <= buf_w as f64 - 0.5
            && local_py <= buf_h as f64 - 0.5
        {
            let v = sample_bilinear_nan_aware(&src_data, buf_w, buf_h, local_px, local_py);
            if v.is_finite() {
                valid_cnt += 1;
            }
            data.push(v);
        } else {
            data.push(f32::NAN);
        }
    }

    let valid_ratio = valid_cnt as f64 / (grid_w * grid_h).max(1) as f64;
    Ok(RawDemWindow {
        origin_lon: min_lon,
        origin_lat: max_lat,
        pixel_dlon,
        pixel_dlat,
        width: grid_w,
        height: grid_h,
        data,
        valid_ratio,
        is_already_ellipsoidal,
    })
}

/// Lightweight windowed geoid undulation sampler (`N = h_ellipsoid - H_orthometric` in meters).
struct GeoidWindow {
    model_label: String,
    origin_lon: f64,
    origin_lat: f64,
    dlon: f64,
    dlat: f64,
    width: usize,
    height: usize,
    uses_0_360_lon: bool,
    data: Vec<f32>,
}

impl GeoidWindow {
    fn load(path: &Path, bbox_wgs84: [f64; 4]) -> Result<Self> {
        let ds = Dataset::open(path)
            .with_context(|| format!("failed to open geoid grid {}", path.display()))?;
        let (ds_w, ds_h) = ds.raster_size();
        let gt = ds.geo_transform()?;
        let band = ds.rasterband(1)?;
        let nodata = band.no_data_value();

        let dlon = gt[1];
        let dlat = -gt[5];
        if dlon <= 0.0 || dlat <= 0.0 {
            bail!("unsupported geoid GeoTransform {:?}", gt);
        }

        let max_grid_lon = gt[0] + ds_w as f64 * dlon;
        let uses_0_360_lon = gt[0] >= -1.0 && max_grid_lon > 185.0;

        let map_lon = |lon: f64| -> f64 {
            if uses_0_360_lon && lon < 0.0 {
                lon + 360.0
            } else {
                lon
            }
        };

        let pad = (dlon.max(dlat) * 3.0).max(0.25);
        let q_min_lon = map_lon(bbox_wgs84[0]) - pad;
        let q_max_lon = map_lon(bbox_wgs84[2]) + pad;
        let q_min_lat = (bbox_wgs84[1] - pad).clamp(-90.0, 90.0);
        let q_max_lat = (bbox_wgs84[3] + pad).clamp(-90.0, 90.0);

        let col0 =
            (((q_min_lon - gt[0]) / dlon).floor() as isize).clamp(0, ds_w as isize - 1) as usize;
        let col1 = (((q_max_lon - gt[0]) / dlon).ceil() as isize).clamp(1, ds_w as isize) as usize;
        let row0 =
            (((gt[3] - q_max_lat) / dlat).floor() as isize).clamp(0, ds_h as isize - 1) as usize;
        let row1 = (((gt[3] - q_min_lat) / dlat).ceil() as isize).clamp(1, ds_h as isize) as usize;

        let win_w = (col1 - col0).max(2).min(ds_w - col0);
        let win_h = (row1 - row0).max(2).min(ds_h - row0);
        let buf = band.read_as::<f32>(
            (col0 as isize, row0 as isize),
            (win_w, win_h),
            (win_w, win_h),
            None,
        )?;
        let mut data = buf.into_shape_and_vec().1;
        let nd = nodata.map(|v| v as f32);
        for v in &mut data {
            if !v.is_finite() || v.abs() > 200.0 || nd.is_some_and(|n| (*v - n).abs() < 1e-2) {
                *v = 0.0;
            }
        }

        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("geoid");
        let lower = fname.to_ascii_lowercase();
        let model_label = if lower.contains("egm08") || lower.contains("egm2008") {
            format!("EGM2008 ({fname})")
        } else if lower.contains("egm96") {
            format!("EGM96 ({fname})")
        } else {
            fname.to_string()
        };

        Ok(Self {
            model_label,
            origin_lon: gt[0] + col0 as f64 * dlon,
            origin_lat: gt[3] - row0 as f64 * dlat,
            dlon,
            dlat,
            width: win_w,
            height: win_h,
            uses_0_360_lon,
            data,
        })
    }

    #[inline]
    fn sample_undulation(&self, mut lon_deg: f64, lat_deg: f64) -> f64 {
        if self.uses_0_360_lon && lon_deg < 0.0 {
            lon_deg += 360.0;
        }
        let fx = (lon_deg - self.origin_lon) / self.dlon - 0.5;
        let fy = (self.origin_lat - lat_deg) / self.dlat - 0.5;
        sample_bilinear_clamped(&self.data, self.width, self.height, fx, fy) as f64
    }
}

/// Marks invalid / NoData DEM values as `f32::NAN` and returns the fraction `[0.0..1.0]` of valid posts.
fn mark_invalid_dem_as_nan(data: &mut [f32], nodata: Option<f64>) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let nd = nodata.map(|v| v as f32);
    let mut valid = 0usize;
    for v in data.iter_mut() {
        if !v.is_finite()
            || *v < -11_500.0
            || *v > 10_000.0
            || nd.is_some_and(|n| (*v - n).abs() < 1e-2)
        {
            *v = f32::NAN;
        } else {
            valid += 1;
        }
    }
    valid as f64 / data.len() as f64
}

fn fill_remaining_nans(data: &mut [f32], fallback: f32) {
    for v in data.iter_mut() {
        if !v.is_finite() {
            *v = fallback;
        }
    }
}

#[inline]
fn sample_bilinear_nan_aware(data: &[f32], width: usize, height: usize, fx: f64, fy: f64) -> f32 {
    let max_x = (width - 1) as f64;
    let max_y = (height - 1) as f64;
    let cx = fx.clamp(0.0, max_x);
    let cy = fy.clamp(0.0, max_y);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = (cx - x0 as f64) as f32;
    let ty = (cy - y0 as f64) as f32;

    let v00 = data[y0 * width + x0];
    let v10 = data[y0 * width + x1];
    let v01 = data[y1 * width + x0];
    let v11 = data[y1 * width + x1];
    if v00.is_finite() && v10.is_finite() && v01.is_finite() && v11.is_finite() {
        let top = v00 + tx * (v10 - v00);
        let bot = v01 + tx * (v11 - v01);
        top + ty * (bot - top)
    } else {
        let mut wsum = 0.0_f32;
        let mut vsum = 0.0_f32;
        for (val, w) in [
            (v00, (1.0 - tx) * (1.0 - ty)),
            (v10, tx * (1.0 - ty)),
            (v01, (1.0 - tx) * ty),
            (v11, tx * ty),
        ] {
            if val.is_finite() && w > 0.0 {
                vsum += val * w;
                wsum += w;
            }
        }
        if wsum > 1e-5 { vsum / wsum } else { f32::NAN }
    }
}

#[inline]
fn sample_bilinear_clamped(data: &[f32], width: usize, height: usize, fx: f64, fy: f64) -> f32 {
    let max_x = (width - 1) as f64;
    let max_y = (height - 1) as f64;
    let cx = fx.clamp(0.0, max_x);
    let cy = fy.clamp(0.0, max_y);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = (cx - x0 as f64) as f32;
    let ty = (cy - y0 as f64) as f32;

    let v00 = data[y0 * width + x0];
    let v10 = data[y0 * width + x1];
    let v01 = data[y1 * width + x0];
    let v11 = data[y1 * width + x1];

    let top = v00 + tx * (v10 - v00);
    let bot = v01 + tx * (v11 - v01);
    top + ty * (bot - top)
}
