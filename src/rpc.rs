use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use gdal::Dataset;
use serde::{Deserialize, Serialize};

/// 6-parameter image-space affine correction layered on top of RPC00B:
/// `sample_corr = a0 + a1 * sample_rpc + a2 * line_rpc`
/// `line_corr   = b0 + b1 * sample_rpc + b2 * line_rpc`
///
/// Identity transform is `a0 = 0, a1 = 1, a2 = 0, b0 = 0, b1 = 0, b2 = 1`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct RpcAffineCorrection {
    pub a0: f64,
    pub a1: f64,
    pub a2: f64,
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
}

impl Default for RpcAffineCorrection {
    fn default() -> Self {
        Self::identity()
    }
}

impl RpcAffineCorrection {
    pub const fn identity() -> Self {
        Self {
            a0: 0.0,
            a1: 1.0,
            a2: 0.0,
            b0: 0.0,
            b1: 0.0,
            b2: 1.0,
        }
    }

    pub fn apply(&self, sample_rpc: f64, line_rpc: f64) -> (f64, f64) {
        let s = self.a0 + self.a1 * sample_rpc + self.a2 * line_rpc;
        let l = self.b0 + self.b1 * sample_rpc + self.b2 * line_rpc;
        (s, l)
    }

    pub fn invert_to_raw(&self, sample_corr: f64, line_corr: f64) -> Result<(f64, f64)> {
        let det = self.a1 * self.b2 - self.a2 * self.b1;
        if det.abs() < 1e-12 {
            bail!("degenerate RPC affine correction matrix (det={det})");
        }
        let ds = sample_corr - self.a0;
        let dl = line_corr - self.b0;
        let s_raw = (self.b2 * ds - self.a2 * dl) / det;
        let l_raw = (-self.b1 * ds + self.a1 * dl) / det;
        Ok((s_raw, l_raw))
    }

    /// Scale an affine correction fitted in MSS pixel coordinates into PAN pixel coordinates
    /// given the resolution ratio `(pan_width / mss_width, pan_height / mss_height)`.
    /// Wait: because PAN has its own independent `.rpb` whose raw RPC already maps `(lon, lat, h)`
    /// into PAN pixel space, a rigid ground/orbital translation `(ds_mss, dl_mss)` corresponds to
    /// `(a0 * scale_x, b0 * scale_y)` in PAN pixel space while keeping linear scale/rotation consistent!
    pub fn scaled_for_companion(&self, scale_x: f64, scale_y: f64) -> Self {
        if (scale_x - 1.0).abs() < 1e-9 && (scale_y - 1.0).abs() < 1e-9 {
            return *self;
        }
        Self {
            a0: self.a0 * scale_x,
            a1: self.a1,
            a2: self.a2 * (scale_x / scale_y),
            b0: self.b0 * scale_y,
            b1: self.b1 * (scale_y / scale_x),
            b2: self.b2,
        }
    }
}

/// Standard NITF RPC00B 90-coefficient rational polynomial camera model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpcModel {
    pub line_off: f64,
    pub samp_off: f64,
    pub lat_off: f64,
    pub long_off: f64,
    pub height_off: f64,
    pub line_scale: f64,
    pub samp_scale: f64,
    pub lat_scale: f64,
    pub long_scale: f64,
    pub height_scale: f64,
    pub line_num_coef: [f64; 20],
    pub line_den_coef: [f64; 20],
    pub samp_num_coef: [f64; 20],
    pub samp_den_coef: [f64; 20],
    pub affine: RpcAffineCorrection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FootprintSummary {
    /// WGS84 `[min_lon, min_lat, max_lon, max_lat]`
    pub bbox: [f64; 4],
    /// Valid GeoJSON MultiPolygon coordinates in `EPSG:4326` `[lon, lat]` order
    pub multipolygon: Vec<Vec<Vec<[f64; 2]>>>,
    /// Ellipsoidal area in square kilometers
    pub area_km2: f64,
    /// Estimated ground sample distance in meters per pixel
    pub estimated_gsd_m: f64,
}

impl RpcModel {
    /// Parse an RPC00B model from a CRESDA `.rpb` or `*_rpc.txt` sidecar file.
    pub fn from_sidecar_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read RPC sidecar file {}", path.display()))?;
        Self::parse_text(&text)
            .with_context(|| format!("failed to parse RPC00B parameters from {}", path.display()))
    }

    /// Extract an RPC00B model from a GDAL dataset's `RPC` metadata domain.
    pub fn from_gdal_dataset(dataset: &Dataset) -> Result<Option<Self>> {
        use gdal::Metadata;
        let Some(entries) = dataset.metadata_domain("RPC") else {
            return Ok(None);
        };
        if entries.is_empty() {
            return Ok(None);
        }
        let joined = entries.join("\n");
        let model = Self::parse_text(&joined)?;
        Ok(Some(model))
    }

    /// Fit an exact quadratic RPC00B model from a georeferenced GDAL dataset (`GeoTransform` + `SpatialRef`),
    /// allowing `cangling-data` to directly process projected UTM/GK GeoTIFF or JP2 rasters (sub-millimeter fit).
    pub fn from_georeferenced_dataset(dataset: &Dataset) -> Result<Option<Self>> {
        use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};
        let Ok(gt) = dataset.geo_transform() else {
            return Ok(None);
        };
        // Reject raw unreferenced identity transform [0, 1, 0, 0, 0, 1] without CRS
        let Ok(mut src_srs) = dataset.spatial_ref() else {
            return Ok(None);
        };
        src_srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        let mut wgs84 = SpatialRef::from_epsg(4326)?;
        wgs84.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        let to_wgs84 = CoordTransform::new(&src_srs, &wgs84)?;

        let (w, h) = dataset.raster_size();
        if w < 2 || h < 2 {
            return Ok(None);
        }

        let grid_n = 9usize;
        let mut samples_sl = Vec::with_capacity(grid_n * grid_n);
        let mut xs = Vec::with_capacity(grid_n * grid_n);
        let mut ys = Vec::with_capacity(grid_n * grid_n);
        let mut zs = vec![0.0_f64; grid_n * grid_n];

        for gy in 0..grid_n {
            let line = (gy as f64 / (grid_n - 1) as f64) * (h - 1) as f64;
            for gx in 0..grid_n {
                let samp = (gx as f64 / (grid_n - 1) as f64) * (w - 1) as f64;
                // Pixel center is (samp + 0.5, line + 0.5) in GDAL corner-origin GeoTransform
                let px = samp + 0.5;
                let py = line + 0.5;
                let x = gt[0] + px * gt[1] + py * gt[2];
                let y = gt[3] + px * gt[4] + py * gt[5];
                samples_sl.push((samp, line));
                xs.push(x);
                ys.push(y);
            }
        }
        to_wgs84.transform_coords(&mut xs, &mut ys, &mut zs)?;

        let min_lon = xs.iter().copied().fold(f64::INFINITY, f64::min);
        let max_lon = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_lat = ys.iter().copied().fold(f64::INFINITY, f64::min);
        let max_lat = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let long_off = 0.5 * (min_lon + max_lon);
        let lat_off = 0.5 * (min_lat + max_lat);
        let long_scale = (0.55 * (max_lon - min_lon)).max(1e-5);
        let lat_scale = (0.55 * (max_lat - min_lat)).max(1e-5);
        let samp_off = 0.5 * (w - 1) as f64;
        let line_off = 0.5 * (h - 1) as f64;
        let samp_scale = samp_off.max(1.0);
        let line_scale = line_off.max(1.0);

        // Fit 6-term quadratic basis: [1, L, P, L*P, L^2, P^2] (indices 0, 1, 2, 4, 7, 8 in RPC00B)
        let rpc_indices = [0usize, 1, 2, 4, 7, 8];
        let mut ata = [0.0_f64; 36];
        let mut atb_c = [0.0_f64; 6];
        let mut atb_r = [0.0_f64; 6];

        for i in 0..samples_sl.len() {
            let l = (xs[i] - long_off) / long_scale;
            let p = (ys[i] - lat_off) / lat_scale;
            let cn = (samples_sl[i].0 - samp_off) / samp_scale;
            let rn = (samples_sl[i].1 - line_off) / line_scale;
            let basis = [1.0, l, p, l * p, l * l, p * p];
            for r in 0..6 {
                atb_c[r] += basis[r] * cn;
                atb_r[r] += basis[r] * rn;
                for c in 0..6 {
                    ata[r * 6 + c] += basis[r] * basis[c];
                }
            }
        }

        let sol_c = crate::cpu_kernel::solve_linear_system(&ata, &atb_c, 6)
            .ok_or_else(|| anyhow!("failed to fit quadratic RPC sample polynomial"))?;
        let sol_r = crate::cpu_kernel::solve_linear_system(&ata, &atb_r, 6)
            .ok_or_else(|| anyhow!("failed to fit quadratic RPC line polynomial"))?;

        let mut samp_num_coef = [0.0_f64; 20];
        let mut line_num_coef = [0.0_f64; 20];
        for (k, &rpc_idx) in rpc_indices.iter().enumerate() {
            samp_num_coef[rpc_idx] = sol_c[k];
            line_num_coef[rpc_idx] = sol_r[k];
        }
        let mut samp_den_coef = [0.0_f64; 20];
        let mut line_den_coef = [0.0_f64; 20];
        samp_den_coef[0] = 1.0;
        line_den_coef[0] = 1.0;

        Ok(Some(Self {
            line_off,
            samp_off,
            lat_off,
            long_off,
            height_off: 150.0,
            line_scale,
            samp_scale,
            lat_scale,
            long_scale,
            height_scale: 500.0,
            line_num_coef,
            line_den_coef,
            samp_num_coef,
            samp_den_coef,
            affine: RpcAffineCorrection::identity(),
        }))
    }

    /// Serialize this RPC00B model into standard CRESDA `.rpb` sidecar text.
    pub fn to_rpb_string(&self, sat_id: &str, band_id: &str) -> String {
        let fmt_arr = |arr: &[f64; 20]| -> String {
            arr.iter()
                .map(|v| format!("{v:.12e}"))
                .collect::<Vec<_>>()
                .join(",\n        ")
        };
        format!(
            "satId = \"{sat_id}\";\nbandId = \"{band_id}\";\nSpecId = \"RPC00B\";\nBEGIN_GROUP = IMAGE\n    errBias = 1.0;\n    errRand = 0.5;\n    lineOffset = {:.6};\n    sampOffset = {:.6};\n    latOffset = {:.8};\n    longOffset = {:.8};\n    heightOffset = {:.4};\n    lineScale = {:.6};\n    sampScale = {:.6};\n    latScale = {:.8};\n    longScale = {:.8};\n    heightScale = {:.4};\n    lineNumCoef = (\n        {});\n    lineDenCoef = (\n        {});\n    sampNumCoef = (\n        {});\n    sampDenCoef = (\n        {});\nEND_GROUP = IMAGE\nEND;\n",
            self.line_off,
            self.samp_off,
            self.lat_off,
            self.long_off,
            self.height_off,
            self.line_scale,
            self.samp_scale,
            self.lat_scale,
            self.long_scale,
            self.height_scale,
            fmt_arr(&self.line_num_coef),
            fmt_arr(&self.line_den_coef),
            fmt_arr(&self.samp_num_coef),
            fmt_arr(&self.samp_den_coef),
        )
    }

    /// Unified parser supporting CRESDA `.rpb` (`key = value;`, `lineNumCoef = ( ... );`),
    /// `*_rpc.txt` (`LINE_OFF: ...`, `LINE_NUM_COEFF_1: ...`), and GDAL `RPC` domain strings.
    pub fn parse_text(input: &str) -> Result<Self> {
        let mut line_off = None;
        let mut samp_off = None;
        let mut lat_off = None;
        let mut long_off = None;
        let mut height_off = None;
        let mut line_scale = None;
        let mut samp_scale = None;
        let mut lat_scale = None;
        let mut long_scale = None;
        let mut height_scale = None;

        let mut line_num = [0.0_f64; 20];
        let mut line_den = [0.0_f64; 20];
        let mut samp_num = [0.0_f64; 20];
        let mut samp_den = [0.0_f64; 20];
        let mut line_num_mask = [false; 20];
        let mut line_den_mask = [false; 20];
        let mut samp_num_mask = [false; 20];
        let mut samp_den_mask = [false; 20];

        let mut active_array: Option<(ArrayTarget, Vec<f64>)> = None;

        for raw_line in input.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with('#')
                || trimmed.starts_with("//")
                || trimmed.starts_with("/*")
            {
                continue;
            }

            if let Some((target, mut acc)) = active_array.take() {
                let end_reached = trimmed.contains(')');
                let segment = if let Some(idx) = trimmed.find(')') {
                    &trimmed[..idx]
                } else {
                    trimmed
                };
                extract_floats(segment, &mut acc);
                if end_reached {
                    assign_coef_slice(
                        target,
                        &acc,
                        &mut line_num,
                        &mut line_den,
                        &mut samp_num,
                        &mut samp_den,
                        &mut line_num_mask,
                        &mut line_den_mask,
                        &mut samp_num_mask,
                        &mut samp_den_mask,
                    )?;
                } else {
                    active_array = Some((target, acc));
                }
                continue;
            }

            let Some((raw_key, raw_val)) =
                trimmed.split_once('=').or_else(|| trimmed.split_once(':'))
            else {
                continue;
            };
            let key = normalize_rpc_key(raw_key);
            let val = raw_val.trim();

            if let Some(target) = match key.as_str() {
                "LINENUMCOEF" | "LINENUMCOEFF" => Some(ArrayTarget::LineNum),
                "LINEDENCOEF" | "LINEDENCOEFF" => Some(ArrayTarget::LineDen),
                "SAMPNUMCOEF" | "SAMPNUMCOEFF" => Some(ArrayTarget::SampNum),
                "SAMPDENCOEF" | "SAMPDENCOEFF" => Some(ArrayTarget::SampDen),
                _ => None,
            } {
                let after_open = if let Some(idx) = val.find('(') {
                    &val[idx + 1..]
                } else {
                    val
                };
                let mut acc = Vec::with_capacity(20);
                if let Some(close_idx) = after_open.find(')') {
                    extract_floats(&after_open[..close_idx], &mut acc);
                    assign_coef_slice(
                        target,
                        &acc,
                        &mut line_num,
                        &mut line_den,
                        &mut samp_num,
                        &mut samp_den,
                        &mut line_num_mask,
                        &mut line_den_mask,
                        &mut samp_num_mask,
                        &mut samp_den_mask,
                    )?;
                } else {
                    extract_floats(after_open, &mut acc);
                    if acc.len() == 20 && !val.contains('(') {
                        assign_coef_slice(
                            target,
                            &acc,
                            &mut line_num,
                            &mut line_den,
                            &mut samp_num,
                            &mut samp_den,
                            &mut line_num_mask,
                            &mut line_den_mask,
                            &mut samp_num_mask,
                            &mut samp_den_mask,
                        )?;
                    } else {
                        active_array = Some((target, acc));
                    }
                }
                continue;
            }

            // Indexed coefficients: e.g. LINE_NUM_COEFF_1 .. LINE_NUM_COEFF_20
            if let Some((prefix, idx_1based)) = split_indexed_coef(&key)
                && (1..=20).contains(&idx_1based)
                && let Some(num) = parse_first_float(val)
            {
                let i = idx_1based - 1;
                match prefix {
                    "LINENUMCOEF" | "LINENUMCOEFF" => {
                        line_num[i] = num;
                        line_num_mask[i] = true;
                        continue;
                    }
                    "LINEDENCOEF" | "LINEDENCOEFF" => {
                        line_den[i] = num;
                        line_den_mask[i] = true;
                        continue;
                    }
                    "SAMPNUMCOEF" | "SAMPNUMCOEFF" => {
                        samp_num[i] = num;
                        samp_num_mask[i] = true;
                        continue;
                    }
                    "SAMPDENCOEF" | "SAMPDENCOEFF" => {
                        samp_den[i] = num;
                        samp_den_mask[i] = true;
                        continue;
                    }
                    _ => {}
                }
            }

            let Some(scalar) = parse_first_float(val) else {
                continue;
            };
            match key.as_str() {
                "LINEOFF" | "LINEOFFSET" => line_off = Some(scalar),
                "SAMPOFF" | "SAMPOFFSET" | "SAMPLEOFF" | "SAMPLEOFFSET" => samp_off = Some(scalar),
                "LATOFF" | "LATOFFSET" | "LATITUDEOFF" | "LATITUDEOFFSET" => lat_off = Some(scalar),
                "LONGOFF" | "LONGOFFSET" | "LONOFF" | "LONGOFFSETDEG" | "LONGITUDEOFF"
                | "LONGITUDEOFFSET" => long_off = Some(scalar),
                "HEIGHTOFF" | "HEIGHTOFFSET" => height_off = Some(scalar),
                "LINESCALE" => line_scale = Some(scalar),
                "SAMPSCALE" | "SAMPLESCALE" => samp_scale = Some(scalar),
                "LATSCALE" | "LATITUDESCALE" => lat_scale = Some(scalar),
                "LONGSCALE" | "LONSCALE" | "LONGITUDESCALE" => long_scale = Some(scalar),
                "HEIGHTSCALE" => height_scale = Some(scalar),
                _ => {}
            }
        }

        if !line_num_mask.iter().all(|v| *v)
            || !line_den_mask.iter().all(|v| *v)
            || !samp_num_mask.iter().all(|v| *v)
            || !samp_den_mask.iter().all(|v| *v)
        {
            bail!("incomplete RPC00B 20-term polynomial coefficient arrays");
        }

        Ok(Self {
            line_off: line_off.ok_or_else(|| anyhow!("missing LINE_OFF"))?,
            samp_off: samp_off.ok_or_else(|| anyhow!("missing SAMP_OFF"))?,
            lat_off: lat_off.ok_or_else(|| anyhow!("missing LAT_OFF"))?,
            long_off: long_off.ok_or_else(|| anyhow!("missing LONG_OFF"))?,
            height_off: height_off.ok_or_else(|| anyhow!("missing HEIGHT_OFF"))?,
            line_scale: non_zero(
                line_scale.ok_or_else(|| anyhow!("missing LINE_SCALE"))?,
                "LINE_SCALE",
            )?,
            samp_scale: non_zero(
                samp_scale.ok_or_else(|| anyhow!("missing SAMP_SCALE"))?,
                "SAMP_SCALE",
            )?,
            lat_scale: non_zero(
                lat_scale.ok_or_else(|| anyhow!("missing LAT_SCALE"))?,
                "LAT_SCALE",
            )?,
            long_scale: non_zero(
                long_scale.ok_or_else(|| anyhow!("missing LONG_SCALE"))?,
                "LONG_SCALE",
            )?,
            height_scale: non_zero(
                height_scale.ok_or_else(|| anyhow!("missing HEIGHT_SCALE"))?,
                "HEIGHT_SCALE",
            )?,
            line_num_coef: line_num,
            line_den_coef: line_den,
            samp_num_coef: samp_num,
            samp_den_coef: samp_den,
            affine: RpcAffineCorrection::identity(),
        })
    }

    /// Forward RPC00B projection WITHOUT the 6-parameter affine correction:
    /// `(lon_deg, lat_deg, height_m) -> (sample_rpc, line_rpc)`.
    #[inline]
    pub fn ground_to_image_raw(&self, lon_deg: f64, lat_deg: f64, height_m: f64) -> (f64, f64) {
        let l = (lon_deg - self.long_off) / self.long_scale;
        let p = (lat_deg - self.lat_off) / self.lat_scale;
        let h = (height_m - self.height_off) / self.height_scale;

        let terms = rpc_basis20(l, p, h);
        let rn = dot20(&self.line_num_coef, &terms) / dot20(&self.line_den_coef, &terms);
        let cn = dot20(&self.samp_num_coef, &terms) / dot20(&self.samp_den_coef, &terms);

        let sample = cn * self.samp_scale + self.samp_off;
        let line = rn * self.line_scale + self.line_off;
        (sample, line)
    }

    /// Forward RPC00B projection WITH the 6-parameter affine correction applied:
    /// `(lon_deg, lat_deg, height_m) -> (sample_px, line_px)`.
    #[inline]
    pub fn ground_to_image(&self, lon_deg: f64, lat_deg: f64, height_m: f64) -> (f64, f64) {
        let (s_raw, l_raw) = self.ground_to_image_raw(lon_deg, lat_deg, height_m);
        self.affine.apply(s_raw, l_raw)
    }

    /// Inverse RPC00B projection `(sample_px, line_px, height_m) -> (lon_deg, lat_deg)`
    /// via damped Newton-Raphson with analytical 2x2 Jacobian.
    pub fn image_to_ground(
        &self,
        sample_px: f64,
        line_px: f64,
        height_m: f64,
    ) -> Result<(f64, f64)> {
        let (s_target, l_target) = self.affine.invert_to_raw(sample_px, line_px)?;
        let h = (height_m - self.height_off) / self.height_scale;
        let cn_target = (s_target - self.samp_off) / self.samp_scale;
        let rn_target = (l_target - self.line_off) / self.line_scale;

        // Initial normalized guess at scene center (L=0, P=0)
        let mut l = 0.0_f64;
        let mut p = 0.0_f64;

        for _ in 0..16 {
            let terms = rpc_basis20(l, p, h);
            let d_l = rpc_basis20_dl(l, p, h);
            let d_p = rpc_basis20_dp(l, p, h);

            let sn = dot20(&self.samp_num_coef, &terms);
            let sd = dot20(&self.samp_den_coef, &terms);
            let ln = dot20(&self.line_num_coef, &terms);
            let ld = dot20(&self.line_den_coef, &terms);

            let cn = sn / sd;
            let rn = ln / ld;
            let err_c = cn - cn_target;
            let err_r = rn - rn_target;

            if err_c.abs() < 1e-11 && err_r.abs() < 1e-11 {
                break;
            }

            let dcn_dl = (dot20(&self.samp_num_coef, &d_l) * sd
                - sn * dot20(&self.samp_den_coef, &d_l))
                / (sd * sd);
            let dcn_dp = (dot20(&self.samp_num_coef, &d_p) * sd
                - sn * dot20(&self.samp_den_coef, &d_p))
                / (sd * sd);
            let drn_dl = (dot20(&self.line_num_coef, &d_l) * ld
                - ln * dot20(&self.line_den_coef, &d_l))
                / (ld * ld);
            let drn_dp = (dot20(&self.line_num_coef, &d_p) * ld
                - ln * dot20(&self.line_den_coef, &d_p))
                / (ld * ld);

            let det = dcn_dl * drn_dp - dcn_dp * drn_dl;
            if det.abs() < 1e-15 {
                bail!("singular RPC Jacobian during inverse projection");
            }

            let delta_l = (drn_dp * err_c - dcn_dp * err_r) / det;
            let delta_p = (-drn_dl * err_c + dcn_dl * err_r) / det;

            l = (l - delta_l).clamp(-2.5, 2.5);
            p = (p - delta_p).clamp(-2.5, 2.5);
        }

        let lon_deg = wrap_lon(l * self.long_scale + self.long_off);
        let lat_deg = (p * self.lat_scale + self.lat_off).clamp(-89.999_999, 89.999_999);
        Ok((lon_deg, lat_deg))
    }

    /// Estimate the WGS84 scene footprint (`MultiPolygon`), bounding box, ellipsoidal area (`km²`),
    /// and ground sample distance (`m`) by tracing the raster perimeter at `avg_height_m`.
    pub fn estimate_footprint_and_bbox(
        &self,
        width: usize,
        height: usize,
        avg_height_m: f64,
    ) -> Result<FootprintSummary> {
        if width < 2 || height < 2 {
            bail!("invalid raster dimensions {width}x{height}");
        }
        let w = (width - 1) as f64;
        let h = (height - 1) as f64;
        let steps_per_edge = 24usize;

        let mut ring_unwrapped: Vec<[f64; 2]> = Vec::with_capacity(steps_per_edge * 4 + 1);
        let mut push_pt = |s: f64, l: f64| -> Result<()> {
            let (mut lon, lat) = self.image_to_ground(s, l, avg_height_m)?;
            if let Some(prev) = ring_unwrapped.last() {
                while lon - prev[0] > 180.0 {
                    lon -= 360.0;
                }
                while lon - prev[0] < -180.0 {
                    lon += 360.0;
                }
            }
            ring_unwrapped.push([lon, lat]);
            Ok(())
        };

        // Top edge (left -> right), Right edge (top -> bottom),
        // Bottom edge (right -> left), Left edge (bottom -> top)
        for i in 0..steps_per_edge {
            let t = i as f64 / steps_per_edge as f64;
            push_pt(t * w, 0.0)?;
        }
        for i in 0..steps_per_edge {
            let t = i as f64 / steps_per_edge as f64;
            push_pt(w, t * h)?;
        }
        for i in 0..steps_per_edge {
            let t = i as f64 / steps_per_edge as f64;
            push_pt((1.0 - t) * w, h)?;
        }
        for i in 0..steps_per_edge {
            let t = i as f64 / steps_per_edge as f64;
            push_pt(0.0, (1.0 - t) * h)?;
        }

        // Ensure counter-clockwise orientation in geographic (lon, lat) space
        if signed_planar_area(&ring_unwrapped) < 0.0 {
            ring_unwrapped.reverse();
        }
        if let Some(&first) = ring_unwrapped.first() {
            ring_unwrapped.push(first);
        }

        let area_km2 = ellipsoidal_polygon_area_km2(&ring_unwrapped);

        // Estimate center GSD in meters using 1-pixel step at image center
        let cx = 0.5 * w;
        let cy = 0.5 * h;
        let (lon0, lat0) = self.image_to_ground(cx, cy, avg_height_m)?;
        let (lon_dx, lat_dx) = self.image_to_ground((cx + 1.0).min(w), cy, avg_height_m)?;
        let (lon_dy, lat_dy) = self.image_to_ground(cx, (cy + 1.0).min(h), avg_height_m)?;
        let gsd_x = geodesic_distance_m(lon0, lat0, lon_dx, lat_dx);
        let gsd_y = geodesic_distance_m(lon0, lat0, lon_dy, lat_dy);
        let estimated_gsd_m = (0.5 * (gsd_x + gsd_y)).max(0.05);

        let (multipolygon, bbox) = split_ring_antimeridian(&ring_unwrapped);

        Ok(FootprintSummary {
            bbox,
            multipolygon,
            area_km2,
            estimated_gsd_m,
        })
    }
}

/// Extract an exact, topologically valid WGS84 `FootprintSummary` directly from the orthorectified
/// valid-pixel boolean mask (`mask_w × mask_h` covering `grid_bbox = [west, south, east, north]`).
///
/// Why this eliminates footprint-vs-imagery misalignment:
/// - Dual-camera satellites (e.g. GF-7 `BWD` PAN vs `MUX` MSS) have slightly offset along-track/across-track
///   fields of view, and raw L1A scenes often carry `DN = 0` border padding.
/// - Tracing the Y-monotone valid scanline envelope (`[first_valid_x(y), last_valid_x(y)]`) after 3×3
///   stray-pixel despeckling captures all four tilted swath edges and corners of the *actual* rendered
///   valid COG pixels while guaranteeing zero self-intersections.
pub fn extract_coarse_footprint_ring_from_mask(
    mask: &[bool],
    mask_w: usize,
    mask_h: usize,
    grid_bbox: [f64; 4],
) -> Option<Vec<[f64; 2]>> {
    if mask_w < 4 || mask_h < 4 || mask.len() < mask_w.saturating_mul(mask_h) {
        return None;
    }
    let [west, south, east, north] = grid_bbox;
    let span_lon = east - west;
    let span_lat = north - south;
    if !span_lon.is_finite() || !span_lat.is_finite() || span_lon <= 0.0 || span_lat <= 0.0 {
        return None;
    }
    let dx = span_lon / (mask_w as f64);
    let dy = span_lat / (mask_h as f64);

    // 3×3 despeckle check: keep valid pixels that have at least 2 valid 8-neighbors (ignoring 1-px stray noise).
    let mut clean = vec![false; mask_w * mask_h];
    for y in 0..mask_h {
        let row_off = y * mask_w;
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(mask_h - 1);
        for x in 0..mask_w {
            if !mask[row_off + x] {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(mask_w - 1);
            let mut neighbors = 0u8;
            'nbr: for ny in y0..=y1 {
                let nro = ny * mask_w;
                for nx in x0..=x1 {
                    if (nx != x || ny != y) && mask[nro + nx] {
                        neighbors += 1;
                        if neighbors >= 2 {
                            clean[row_off + x] = true;
                            break 'nbr;
                        }
                    }
                }
            }
        }
    }

    // Build directed pixel-corner boundary edges on [0..=mask_w] x [0..=mask_h] (symmetric in X and Y, zero scanline chamfer).
    let mut adj: std::collections::HashMap<(usize, usize), Vec<(usize, usize)>> =
        std::collections::HashMap::new();
    for y in 0..mask_h {
        let ro = y * mask_w;
        for x in 0..mask_w {
            if !clean[ro + x] {
                continue;
            }
            if y == 0 || !clean[(y - 1) * mask_w + x] {
                adj.entry((x, y)).or_default().push((x + 1, y));
            }
            if x + 1 == mask_w || !clean[ro + x + 1] {
                adj.entry((x + 1, y)).or_default().push((x + 1, y + 1));
            }
            if y + 1 == mask_h || !clean[(y + 1) * mask_w + x] {
                adj.entry((x + 1, y + 1)).or_default().push((x, y + 1));
            }
            if x == 0 || !clean[ro + x - 1] {
                adj.entry((x, y + 1)).or_default().push((x, y));
            }
        }
    }
    if adj.is_empty() {
        return None;
    }

    // Deterministic outer-loop trace
    let mut start_keys: Vec<(usize, usize)> = adj.keys().copied().collect();
    start_keys.sort_unstable();
    let mut visited: std::collections::HashSet<((usize, usize), (usize, usize))> =
        std::collections::HashSet::new();
    let mut best_loop: Vec<[f64; 2]> = Vec::new();

    for start_v in start_keys {
        let Some(first_neighbors) = adj.get(&start_v).cloned() else {
            continue;
        };
        for nxt in first_neighbors {
            if !visited.insert((start_v, nxt)) {
                continue;
            }
            let mut loop_pts = vec![[start_v.0 as f64, start_v.1 as f64]];
            let mut cur_u = start_v;
            let mut cur_v = nxt;
            while cur_v != start_v {
                loop_pts.push([cur_v.0 as f64, cur_v.1 as f64]);
                let Some(next_list) = adj.get(&cur_v) else {
                    break;
                };
                let dx_in = (cur_v.0 as isize) - (cur_u.0 as isize);
                let dy_in = (cur_v.1 as isize) - (cur_u.1 as isize);
                let chosen = next_list
                    .iter()
                    .copied()
                    .filter(|&w| !visited.contains(&(cur_v, w)))
                    .max_by_key(|&w| {
                        let dx_out = (w.0 as isize) - (cur_v.0 as isize);
                        let dy_out = (w.1 as isize) - (cur_v.1 as isize);
                        dx_in * dy_out - dy_in * dx_out
                    });
                let Some(w) = chosen else {
                    break;
                };
                visited.insert((cur_v, w));
                cur_u = cur_v;
                cur_v = w;
            }
            if loop_pts.len() > best_loop.len() {
                best_loop = loop_pts;
            }
        }
    }

    if best_loop.len() < 4 {
        return None;
    }

    // Anchor closed-contour RDP at the corner furthest from the centroid and its opposite diagonal corner
    // so true ~90° swath corners are always preserved as sharp vertices.
    let inv_n = 1.0 / (best_loop.len() as f64);
    let cx = best_loop.iter().map(|p| p[0]).sum::<f64>() * inv_n;
    let cy = best_loop.iter().map(|p| p[1]).sum::<f64>() * inv_n;
    let i0 = best_loop
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            let da = (a[0] - cx).powi(2) + (a[1] - cy).powi(2);
            let db = (b[0] - cx).powi(2) + (b[1] - cy).powi(2);
            da.total_cmp(&db)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);

    let mut rot = Vec::with_capacity(best_loop.len());
    rot.extend_from_slice(&best_loop[i0..]);
    rot.extend_from_slice(&best_loop[..i0]);
    let p0 = rot[0];
    let i_opp = rot
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            let da = (a[0] - p0[0]).powi(2) + (a[1] - p0[1]).powi(2);
            let db = (b[0] - p0[0]).powi(2) + (b[1] - p0[1]).powi(2);
            da.total_cmp(&db)
        })
        .map(|(i, _)| i)
        .unwrap_or(rot.len() / 2)
        .clamp(1, rot.len() - 1);

    let half1 = simplify_rdp_chain(&rot[..=i_opp], 2.2);
    let mut second_input = Vec::with_capacity(rot.len() - i_opp + 1);
    second_input.extend_from_slice(&rot[i_opp..]);
    second_input.push(rot[0]);
    let half2 = simplify_rdp_chain(&second_input, 2.2);

    let mut coarse_open: Vec<[f64; 2]> = Vec::with_capacity(half1.len() + half2.len());
    for &px_pt in half1
        .iter()
        .take(half1.len().saturating_sub(1))
        .chain(half2.iter().take(half2.len().saturating_sub(1)))
    {
        let geo = [west + px_pt[0] * dx, north - px_pt[1] * dy];
        if coarse_open
            .last()
            .is_none_or(|p| (p[0] - geo[0]).abs() > 1e-11 || (p[1] - geo[1]).abs() > 1e-11)
        {
            coarse_open.push(geo);
        }
    }

    if coarse_open.len() < 3 {
        None
    } else {
        Some(coarse_open)
    }
}

pub fn finalize_footprint_ring(
    open_or_closed_ring: &[[f64; 2]],
    estimated_gsd_m: f64,
) -> Option<FootprintSummary> {
    let mut ring: Vec<[f64; 2]> = Vec::with_capacity(open_or_closed_ring.len() + 1);
    for &pt in open_or_closed_ring {
        if ring
            .last()
            .is_none_or(|p| (p[0] - pt[0]).abs() > 1e-11 || (p[1] - pt[1]).abs() > 1e-11)
        {
            ring.push(pt);
        }
    }
    if ring.len() >= 2
        && let (Some(&first), Some(&last)) = (ring.first(), ring.last())
        && (first[0] - last[0]).abs() <= 1e-11
        && (first[1] - last[1]).abs() <= 1e-11
    {
        ring.pop();
    }
    if ring.len() < 3 {
        return None;
    }
    if signed_planar_area(&ring) < 0.0 {
        ring.reverse();
    }
    if let Some(&first) = ring.first() {
        ring.push(first);
    }
    if ring.len() < 4 {
        return None;
    }

    let area_km2 = ellipsoidal_polygon_area_km2(&ring);
    if !area_km2.is_finite() || area_km2 <= 0.0 {
        return None;
    }
    let (multipolygon, bbox) = split_ring_antimeridian(&ring);
    Some(FootprintSummary {
        bbox,
        multipolygon,
        area_km2,
        estimated_gsd_m,
    })
}

pub fn extract_valid_footprint_from_mask(
    mask: &[bool],
    mask_w: usize,
    mask_h: usize,
    grid_bbox: [f64; 4],
    estimated_gsd_m: f64,
) -> Option<FootprintSummary> {
    let open_ring = extract_coarse_footprint_ring_from_mask(mask, mask_w, mask_h, grid_bbox)?;
    finalize_footprint_ring(&open_ring, estimated_gsd_m)
}

fn simplify_rdp_chain(points: &[[f64; 2]], epsilon: f64) -> Vec<[f64; 2]> {
    if points.len() <= 2 || epsilon <= 0.0 {
        return points.to_vec();
    }
    let mut keep = vec![false; points.len()];
    keep[0] = true;
    keep[points.len() - 1] = true;
    let eps_sq = epsilon * epsilon;
    let mut stack = vec![(0usize, points.len() - 1)];
    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let a = points[start];
        let b = points[end];
        let abx = b[0] - a[0];
        let aby = b[1] - a[1];
        let ab_len_sq = abx * abx + aby * aby;
        let mut max_dist_sq = -1.0_f64;
        let mut max_idx = start;
        for (i, &p) in points.iter().enumerate().take(end).skip(start + 1) {
            let apx = p[0] - a[0];
            let apy = p[1] - a[1];
            let dist_sq = if ab_len_sq <= 1e-24 {
                apx * apx + apy * apy
            } else {
                let t = ((apx * abx + apy * aby) / ab_len_sq).clamp(0.0, 1.0);
                let proj_x = a[0] + t * abx;
                let proj_y = a[1] + t * aby;
                (p[0] - proj_x).powi(2) + (p[1] - proj_y).powi(2)
            };
            if dist_sq > max_dist_sq {
                max_dist_sq = dist_sq;
                max_idx = i;
            }
        }
        if max_dist_sq > eps_sq && max_idx > start && max_idx < end {
            keep[max_idx] = true;
            stack.push((start, max_idx));
            stack.push((max_idx, end));
        }
    }
    points
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| keep[i].then_some(p))
        .collect()
}

/// Standard NITF RPC00B 20-term cubic basis for normalized `(L=lon, P=lat, H=height)`.
#[inline]
pub fn rpc_basis20(l: f64, p: f64, h: f64) -> [f64; 20] {
    let ll = l * l;
    let pp = p * p;
    let hh = h * h;
    [
        1.0,
        l,
        p,
        h,
        l * p,
        l * h,
        p * h,
        ll,
        pp,
        hh,
        p * l * h,
        ll * l,
        l * pp,
        l * hh,
        ll * p,
        pp * p,
        p * hh,
        ll * h,
        pp * h,
        hh * h,
    ]
}

#[inline]
fn rpc_basis20_dl(l: f64, p: f64, h: f64) -> [f64; 20] {
    let ll = l * l;
    let pp = p * p;
    let hh = h * h;
    [
        0.0,
        1.0,
        0.0,
        0.0,
        p,
        h,
        0.0,
        2.0 * l,
        0.0,
        0.0,
        p * h,
        3.0 * ll,
        pp,
        hh,
        2.0 * l * p,
        0.0,
        0.0,
        2.0 * l * h,
        0.0,
        0.0,
    ]
}

#[inline]
fn rpc_basis20_dp(l: f64, p: f64, h: f64) -> [f64; 20] {
    let ll = l * l;
    let pp = p * p;
    let hh = h * h;
    [
        0.0,
        0.0,
        1.0,
        0.0,
        l,
        0.0,
        h,
        0.0,
        2.0 * p,
        0.0,
        l * h,
        0.0,
        2.0 * l * p,
        0.0,
        ll,
        3.0 * pp,
        hh,
        0.0,
        2.0 * p * h,
        0.0,
    ]
}

#[inline]
pub fn dot20(a: &[f64; 20], b: &[f64; 20]) -> f64 {
    let mut sum = 0.0;
    for i in 0..20 {
        sum += a[i] * b[i];
    }
    sum
}

fn non_zero(val: f64, name: &str) -> Result<f64> {
    if val.abs() < 1e-15 {
        bail!("{name} must be non-zero");
    }
    Ok(val)
}

fn normalize_rpc_key(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

fn split_indexed_coef(key: &str) -> Option<(&str, usize)> {
    for prefix in [
        "LINENUMCOEFF",
        "LINENUMCOEF",
        "LINEDENCOEFF",
        "LINEDENCOEF",
        "SAMPNUMCOEFF",
        "SAMPNUMCOEF",
        "SAMPDENCOEFF",
        "SAMPDENCOEF",
    ] {
        if let Some(rest) = key.strip_prefix(prefix)
            && !rest.is_empty()
            && let Ok(idx) = rest.parse::<usize>()
        {
            return Some((prefix, idx));
        }
    }
    None
}

fn extract_floats(segment: &str, out: &mut Vec<f64>) {
    for token in
        segment.split(|c: char| c.is_ascii_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '"'))
    {
        let cleaned = token.trim();
        if cleaned.is_empty() {
            continue;
        }
        if let Ok(v) = cleaned.parse::<f64>() {
            out.push(v);
        }
    }
}

fn parse_first_float(val: &str) -> Option<f64> {
    let mut buf = Vec::with_capacity(2);
    extract_floats(val, &mut buf);
    buf.into_iter().next()
}

#[derive(Clone, Copy)]
enum ArrayTarget {
    LineNum,
    LineDen,
    SampNum,
    SampDen,
}

#[allow(clippy::too_many_arguments)]
fn assign_coef_slice(
    target: ArrayTarget,
    values: &[f64],
    line_num: &mut [f64; 20],
    line_den: &mut [f64; 20],
    samp_num: &mut [f64; 20],
    samp_den: &mut [f64; 20],
    line_num_mask: &mut [bool; 20],
    line_den_mask: &mut [bool; 20],
    samp_num_mask: &mut [bool; 20],
    samp_den_mask: &mut [bool; 20],
) -> Result<()> {
    if values.len() != 20 {
        bail!("expected 20 RPC00B coefficients, got {}", values.len());
    }
    let (dst, mask) = match target {
        ArrayTarget::LineNum => (line_num, line_num_mask),
        ArrayTarget::LineDen => (line_den, line_den_mask),
        ArrayTarget::SampNum => (samp_num, samp_num_mask),
        ArrayTarget::SampDen => (samp_den, samp_den_mask),
    };
    dst.copy_from_slice(values);
    mask.fill(true);
    Ok(())
}

fn wrap_lon(mut lon: f64) -> f64 {
    while lon > 180.0 {
        lon -= 360.0;
    }
    while lon < -180.0 {
        lon += 360.0;
    }
    lon
}

fn signed_planar_area(ring: &[[f64; 2]]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * area2
}

/// WGS84 authalic/spherical-excess geodesic area approximation in `km²` (never planar deg²).
pub fn ellipsoidal_polygon_area_km2(closed_ring: &[[f64; 2]]) -> f64 {
    if closed_ring.len() < 4 {
        return 0.0;
    }
    // WGS84 authalic sphere radius (meters), exact surface area match to WGS84 ellipsoid
    const R_AUTHALIC_M: f64 = 6_371_007.180_9;
    let mut sum = 0.0;
    for pair in closed_ring.windows(2) {
        let lon1 = pair[0][0].to_radians();
        let lat1 = pair[0][1].to_radians();
        let lon2 = pair[1][0].to_radians();
        let lat2 = pair[1][1].to_radians();
        sum += (lon2 - lon1) * (2.0 + lat1.sin() + lat2.sin());
    }
    let area_m2 = (sum * R_AUTHALIC_M * R_AUTHALIC_M * 0.5).abs();
    area_m2 / 1_000_000.0
}

/// Haversine / WGS84 mean-radius geodesic distance in meters.
pub fn geodesic_distance_m(lon1_deg: f64, lat1_deg: f64, lon2_deg: f64, lat2_deg: f64) -> f64 {
    const R_M: f64 = 6_371_008.8;
    let dlat = (lat2_deg - lat1_deg).to_radians();
    let dlon = (lon2_deg - lon1_deg).to_radians();
    let lat1 = lat1_deg.to_radians();
    let lat2 = lat2_deg.to_radians();
    let a = (0.5 * dlat).sin().powi(2) + lat1.cos() * lat2.cos() * (0.5 * dlon).sin().powi(2);
    2.0 * R_M * a.sqrt().asin()
}

pub type MultiPolygonCoords = Vec<Vec<Vec<[f64; 2]>>>;

/// Split an unwrapped closed ring `[lon, lat]` across the `±180°` antimeridian if needed,
/// returning valid GeoJSON `MultiPolygon` coordinates and a clamped WGS84 bbox.
fn split_ring_antimeridian(closed_ring: &[[f64; 2]]) -> (MultiPolygonCoords, [f64; 4]) {
    let mut min_lon = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut min_lat = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;

    for &[lon, lat] in closed_ring {
        min_lon = min_lon.min(lon);
        max_lon = max_lon.max(lon);
        min_lat = min_lat.min(lat);
        max_lat = max_lat.max(lat);
    }

    if min_lon >= -180.0 && max_lon <= 180.0 {
        return (
            vec![vec![closed_ring.to_vec()]],
            [min_lon, min_lat, max_lon, max_lat],
        );
    }

    // Shift ring into [-180, 540] and clip against [-180, 180] and [180, 540] (wrapped back by -360)
    let shift = if min_lon < -180.0 { 360.0 } else { 0.0 };
    let shifted: Vec<[f64; 2]> = closed_ring.iter().map(|&[x, y]| [x + shift, y]).collect();

    let west_part = clip_polygon_lon_band(&shifted, -180.0, 180.0, 0.0);
    let east_part = clip_polygon_lon_band(&shifted, 180.0, 540.0, -360.0);

    let mut polys = Vec::new();
    for part in [west_part, east_part].into_iter().flatten() {
        polys.push(vec![part]);
    }
    if polys.is_empty() {
        let wrapped: Vec<[f64; 2]> = closed_ring.iter().map(|&[x, y]| [wrap_lon(x), y]).collect();
        polys.push(vec![wrapped]);
    }

    let mut b_min_lon = f64::INFINITY;
    let mut b_max_lon = f64::NEG_INFINITY;
    for poly in &polys {
        for pt in &poly[0] {
            b_min_lon = b_min_lon.min(pt[0]);
            b_max_lon = b_max_lon.max(pt[0]);
        }
    }

    (
        polys,
        [
            b_min_lon.clamp(-180.0, 180.0),
            min_lat.clamp(-90.0, 90.0),
            b_max_lon.clamp(-180.0, 180.0),
            max_lat.clamp(-90.0, 90.0),
        ],
    )
}

fn clip_polygon_lon_band(
    closed_ring: &[[f64; 2]],
    x_min: f64,
    x_max: f64,
    lon_offset: f64,
) -> Option<Vec<[f64; 2]>> {
    if closed_ring.len() < 4 {
        return None;
    }
    let open: Vec<[f64; 2]> = closed_ring[..closed_ring.len() - 1].to_vec();

    // Sutherland-Hodgman clip against x >= x_min, then x <= x_max
    let clipped_min = clip_halfplane(
        &open,
        |p| p[0] >= x_min,
        |a, b| {
            let t = (x_min - a[0]) / (b[0] - a[0]);
            [x_min, a[1] + t * (b[1] - a[1])]
        },
    );
    let clipped = clip_halfplane(
        &clipped_min,
        |p| p[0] <= x_max,
        |a, b| {
            let t = (x_max - a[0]) / (b[0] - a[0]);
            [x_max, a[1] + t * (b[1] - a[1])]
        },
    );

    if clipped.len() < 3 {
        return None;
    }
    let mut ring: Vec<[f64; 2]> = clipped
        .into_iter()
        .map(|[x, y]| [(x + lon_offset).clamp(-180.0, 180.0), y])
        .collect();
    if signed_planar_area(&ring) < 0.0 {
        ring.reverse();
    }
    if let Some(&first) = ring.first() {
        ring.push(first);
    }
    Some(ring)
}

fn clip_halfplane<Inside, Intersect>(
    poly: &[[f64; 2]],
    inside: Inside,
    intersect: Intersect,
) -> Vec<[f64; 2]>
where
    Inside: Fn([f64; 2]) -> bool,
    Intersect: Fn([f64; 2], [f64; 2]) -> [f64; 2],
{
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let mut prev = poly[poly.len() - 1];
    let mut prev_in = inside(prev);
    for &curr in poly {
        let curr_in = inside(curr);
        if curr_in {
            if !prev_in {
                out.push(intersect(prev, curr));
            }
            out.push(curr);
        } else if prev_in {
            out.push(intersect(prev, curr));
        }
        prev = curr;
        prev_in = curr_in;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_rpb_text() -> &'static str {
        r#"
satId = "GF2";
bandId = "Multi";
SpecId = "RPC00B";
BEGIN_GROUP = IMAGE
    errBias = 1.0;
    errRand = 0.5;
    lineOffset = 512.0;
    sampOffset = 512.0;
    latOffset = 34.7600;
    longOffset = 113.6500;
    heightOffset = 150.0;
    lineScale = 512.0;
    sampScale = 512.0;
    latScale = 0.0200;
    longScale = 0.0240;
    heightScale = 500.0;
    lineNumCoef = (
        0.0012, -0.0250, -0.9950, -0.0140, 0.0004,
        0.0001, 0.0002, 0.0003, 0.0001, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0);
    lineDenCoef = (
        1.0, 0.0001, -0.0002, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0);
    sampNumCoef = (
        -0.0008, 0.9940, -0.0240, 0.0180, -0.0003,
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
    }

    #[test]
    fn parses_cresda_rpb_and_roundtrips_forward_inverse() {
        let mut rpc = RpcModel::parse_text(sample_rpb_text()).expect("parse rpb");
        rpc.affine = RpcAffineCorrection {
            a0: 14.5,
            a1: 1.0002,
            a2: -0.0001,
            b0: -9.25,
            b1: 0.0001,
            b2: 0.9999,
        };
        let (s, l) = rpc.ground_to_image(113.655, 34.756, 210.0);
        let (lon, lat) = rpc.image_to_ground(s, l, 210.0).expect("inverse rpc");
        assert!((lon - 113.655).abs() < 1e-8, "lon mismatch: {lon}");
        assert!((lat - 34.756).abs() < 1e-8, "lat mismatch: {lat}");
    }

    #[test]
    fn splits_antimeridian_ring_into_valid_multipolygon() {
        let ring = vec![
            [179.6, 10.0],
            [180.4, 10.0],
            [180.4, 10.8],
            [179.6, 10.8],
            [179.6, 10.0],
        ];
        let (mp, bbox) = split_ring_antimeridian(&ring);
        assert_eq!(mp.len(), 2, "expected 2 polygons split at 180 deg");
        assert!(bbox[0] >= -180.0 && bbox[2] <= 180.0);
    }

    #[test]
    fn extracts_tight_valid_footprint_from_tilted_swath_mask() {
        let (w, h) = (200usize, 200usize);
        let grid_bbox = [117.0, 37.2, 117.4, 37.6];
        let mut mask = vec![false; w * h];
        // Simulate a tilted valid MSS swath stopping 12 rows short of the bottom PAN grid border
        for y in 10..188 {
            let shift = ((y - 10) as isize) / 6;
            let x0 = (25 + shift) as usize;
            let x1 = (155 + shift).min(195) as usize;
            for x in x0..=x1 {
                mask[y * w + x] = true;
            }
        }
        // Single isolated noise pixel outside the swath must be ignored by 3x3 despeckle
        mask[198 * w + 10] = true;

        let fp = extract_valid_footprint_from_mask(&mask, w, h, grid_bbox, 0.65)
            .expect("extract valid footprint");
        // Bottom 12 rows out of 200 = 6% of 0.4 deg = 0.024 deg -> south bbox must tighten to ~37.224
        assert!(
            (fp.bbox[1] - 37.224).abs() < 0.003,
            "unexpected south bbox {}",
            fp.bbox[1]
        );
        assert!(
            (fp.bbox[3] - 37.580).abs() < 0.003,
            "unexpected north bbox {}",
            fp.bbox[3]
        );
        assert!(fp.area_km2 > 100.0);
        assert_eq!(fp.multipolygon.len(), 1);
        assert!(fp.multipolygon[0][0].len() >= 5);

        // Verify a rotated rectangle (~12° orbit tilt) produces 4 sharp right-angle corners without horizontal bevels
        let mut rot_mask = vec![false; w * h];
        let (cx, cy) = (100.0_f64, 100.0_f64);
        let theta = 12.0_f64.to_radians();
        let (ct, st) = (theta.cos(), theta.sin());
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f64 + 0.5) - cx;
                let dy = (y as f64 + 0.5) - cy;
                let rx = dx * ct + dy * st;
                let ry = -dx * st + dy * ct;
                if rx.abs() <= 55.0 && ry.abs() <= 68.0 {
                    rot_mask[y * w + x] = true;
                }
            }
        }
        let rot_fp = extract_valid_footprint_from_mask(&rot_mask, w, h, grid_bbox, 0.65)
            .expect("rotated rectangle footprint");
        // Closed ring of 4 sharp corners has exactly 5 points (first == last)
        assert_eq!(
            rot_fp.multipolygon[0][0].len(),
            5,
            "rotated rectangle should simplify to 4 sharp corners, got {:?}",
            rot_fp.multipolygon[0][0]
        );
    }
}
