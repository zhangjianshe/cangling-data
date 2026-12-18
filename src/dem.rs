use std::path::Path;

use anyhow::{Context, Result, bail};
use gdal::Dataset;
use gdal::spatial_ref::{CoordTransform, SpatialRef};

/// Bilinear elevation sampler backed either by a constant fallback height or a WGS84 (`EPSG:4326`)
/// float32 elevation grid extracted from a DEM GeoTIFF.
#[derive(Debug, Clone)]
pub struct DemGrid {
    /// West-most cell center or top-left corner longitude (degrees, EPSG:4326)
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
        }
    }

    /// Load a DEM subset covering `bbox_wgs84` (`[min_lon, min_lat, max_lon, max_lat]`) with margin.
    /// Supports both native `EPSG:4326` DEMs and projected DEMs (resampled onto a regular WGS84 grid).
    pub fn from_geotiff(path: &Path, bbox_wgs84: [f64; 4], fallback_height_m: f64) -> Result<Self> {
        let ds = Dataset::open(path)
            .with_context(|| format!("failed to open DEM GeoTIFF {}", path.display()))?;
        let (ds_w, ds_h) = ds.raster_size();
        if ds_w < 2 || ds_h < 2 {
            bail!("DEM raster {} is too small ({ds_w}x{ds_h})", path.display());
        }
        let gt = ds
            .geo_transform()
            .with_context(|| format!("DEM {} lacks GeoTransform", path.display()))?;
        let band = ds.rasterband(1).context("failed to read DEM band 1")?;
        let nodata = band.no_data_value();
        let fallback_f32 = fallback_height_m as f32;

        let margin = 0.03_f64;
        let min_lon = bbox_wgs84[0] - margin;
        let min_lat = bbox_wgs84[1] - margin;
        let max_lon = bbox_wgs84[2] + margin;
        let max_lat = bbox_wgs84[3] + margin;

        let mut wgs84 = SpatialRef::from_epsg(4326).context("create EPSG:4326 SpatialRef")?;
        wgs84
            .set_axis_mapping_strategy(gdal::spatial_ref::AxisMappingStrategy::TraditionalGisOrder);

        let is_geographic_4326 = if let Ok(mut srs) = ds.spatial_ref() {
            srs.set_axis_mapping_strategy(
                gdal::spatial_ref::AxisMappingStrategy::TraditionalGisOrder,
            );
            srs.is_geographic() && gt[2].abs() < 1e-12 && gt[4].abs() < 1e-12 && gt[5] < 0.0
        } else {
            gt[2].abs() < 1e-12 && gt[4].abs() < 1e-12 && gt[5] < 0.0 && gt[0].abs() <= 180.0
        };

        if is_geographic_4326 {
            let dlon = gt[1];
            let dlat = -gt[5];
            let col0 =
                (((min_lon - gt[0]) / dlon).floor() as isize).clamp(0, ds_w as isize - 1) as usize;
            let col1 =
                (((max_lon - gt[0]) / dlon).ceil() as isize).clamp(1, ds_w as isize) as usize;
            let row0 =
                (((gt[3] - max_lat) / dlat).floor() as isize).clamp(0, ds_h as isize - 1) as usize;
            let row1 =
                (((gt[3] - min_lat) / dlat).ceil() as isize).clamp(1, ds_h as isize) as usize;

            if col1 <= col0 || row1 <= row0 {
                return Ok(Self::constant(bbox_wgs84, fallback_height_m));
            }
            let win_w = (col1 - col0).max(2).min(ds_w - col0);
            let win_h = (row1 - row0).max(2).min(ds_h - row0);
            let buf = band
                .read_as::<f32>(
                    (col0 as isize, row0 as isize),
                    (win_w, win_h),
                    (win_w, win_h),
                    None,
                )
                .context("failed to read DEM elevation window")?;
            let mut data = buf.into_shape_and_vec().1;
            sanitize_dem_values(&mut data, nodata, fallback_f32);

            return Ok(Self {
                origin_lon: gt[0] + col0 as f64 * dlon,
                origin_lat: gt[3] - row0 as f64 * dlat,
                pixel_dlon: dlon,
                pixel_dlat: dlat,
                width: win_w,
                height: win_h,
                fallback_height_m: fallback_f32,
                data,
            });
        }

        // Non-EPSG:4326 projected DEM: sample onto an ~1-arcsecond (0.0002777 deg, ~30m) WGS84 grid
        let mut dem_srs = ds
            .spatial_ref()
            .context("projected DEM requires a valid CRS")?;
        dem_srs
            .set_axis_mapping_strategy(gdal::spatial_ref::AxisMappingStrategy::TraditionalGisOrder);
        let ct = CoordTransform::new(&wgs84, &dem_srs)
            .context("failed to create WGS84 -> DEM CRS transform")?;

        let step_deg = 0.000_277_777_8_f64;
        let grid_w = (((max_lon - min_lon) / step_deg).ceil() as usize).clamp(4, 4096);
        let grid_h = (((max_lat - min_lat) / step_deg).ceil() as usize).clamp(4, 4096);
        let pixel_dlon = (max_lon - min_lon) / (grid_w - 1) as f64;
        let pixel_dlat = (max_lat - min_lat) / (grid_h - 1) as f64;

        let full_buf = band
            .read_as::<f32>((0, 0), (ds_w, ds_h), (ds_w, ds_h), None)
            .context("failed to read projected DEM")?;
        let mut src_data = full_buf.into_shape_and_vec().1;
        sanitize_dem_values(&mut src_data, nodata, fallback_f32);

        let det = gt[1] * gt[5] - gt[2] * gt[4];
        if det.abs() < 1e-15 {
            bail!("singular DEM GeoTransform");
        }

        let mut xs = Vec::with_capacity(grid_w * grid_h);
        let mut ys = Vec::with_capacity(grid_w * grid_h);
        let mut zs = vec![0.0_f64; grid_w * grid_h];
        for r in 0..grid_h {
            let lat = max_lat - r as f64 * pixel_dlat;
            for c in 0..grid_w {
                let lon = min_lon + c as f64 * pixel_dlon;
                xs.push(lon);
                ys.push(lat);
            }
        }
        ct.transform_coords(&mut xs, &mut ys, &mut zs)
            .context("failed to transform WGS84 grid into DEM CRS")?;

        let mut data = Vec::with_capacity(grid_w * grid_h);
        for i in 0..(grid_w * grid_h) {
            let dx = xs[i] - gt[0];
            let dy = ys[i] - gt[3];
            let px = (gt[5] * dx - gt[2] * dy) / det - 0.5;
            let py = (-gt[4] * dx + gt[1] * dy) / det - 0.5;
            data.push(sample_bilinear_clamped(&src_data, ds_w, ds_h, px, py));
        }

        Ok(Self {
            origin_lon: min_lon,
            origin_lat: max_lat,
            pixel_dlon,
            pixel_dlat,
            width: grid_w,
            height: grid_h,
            fallback_height_m: fallback_f32,
            data,
        })
    }

    /// Sample terrain elevation (meters) at WGS84 `(lon_deg, lat_deg)` via bilinear interpolation.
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

fn sanitize_dem_values(data: &mut [f32], nodata: Option<f64>, fallback: f32) {
    let nd = nodata.map(|v| v as f32);
    for v in data.iter_mut() {
        if !v.is_finite()
            || *v < -1000.0
            || *v > 10_000.0
            || nd.is_some_and(|n| (*v - n).abs() < 1e-3)
        {
            *v = fallback;
        }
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
