use anyhow::{Context, Result};
use gdal::Dataset;
use rayon::prelude::*;

use crate::dem::DemGrid;
use crate::kernel_types::{
    OrthoGridSpec, PanFusionModel, PanSharpenMode, PyramidLevel, SourceWindow,
};
use crate::rpc::RpcModel;

/// Read a Halo-padded window from a source sensor GeoTIFF/TIFF into band-interleaved `u16` buffer.
/// Any requested pixels outside `[0, full_w) x [0, full_h)` remain `0` (`nodata`), ensuring smooth
/// transparent boundaries around tilted satellite swaths.
pub fn load_source_window(
    ds: &Dataset,
    band_count: usize,
    min_samp: f64,
    max_samp: f64,
    min_line: f64,
    max_line: f64,
    halo_px: isize,
) -> Result<SourceWindow> {
    let (full_w, full_h) = ds.raster_size();
    let bands = band_count.clamp(1, 4);

    let req_x0 = (min_samp.floor() as isize) - halo_px;
    let req_y0 = (min_line.floor() as isize) - halo_px;
    let req_x1 = (max_samp.ceil() as isize) + halo_px + 1;
    let req_y1 = (max_line.ceil() as isize) + halo_px + 1;

    // Intersect with valid dataset bounds
    let read_x0 = req_x0.clamp(0, full_w as isize);
    let read_y0 = req_y0.clamp(0, full_h as isize);
    let read_x1 = req_x1.clamp(0, full_w as isize);
    let read_y1 = req_y1.clamp(0, full_h as isize);

    if read_x1 <= read_x0 || read_y1 <= read_y0 {
        // Tile falls completely outside source image footprint
        return Ok(SourceWindow {
            x0: req_x0,
            y0: req_y0,
            width: 4,
            height: 4,
            bands,
            pixels: vec![0u16; 16 * bands],
        });
    }

    // Pad 2 extra border pixels of 0 around the clamped read box when touching dataset edges
    let pad_left = if read_x0 == 0 { 2isize } else { 0 };
    let pad_top = if read_y0 == 0 { 2isize } else { 0 };
    let pad_right = if read_x1 == full_w as isize {
        2isize
    } else {
        0
    };
    let pad_bottom = if read_y1 == full_h as isize {
        2isize
    } else {
        0
    };

    let read_w = (read_x1 - read_x0) as usize;
    let read_h = (read_y1 - read_y0) as usize;
    let win_w = read_w + (pad_left + pad_right) as usize;
    let win_h = read_h + (pad_top + pad_bottom) as usize;
    let win_x0 = read_x0 - pad_left;
    let win_y0 = read_y0 - pad_top;

    let mut pixels = vec![0u16; win_w * win_h * bands];

    for b in 0..bands {
        let band_idx = (b + 1).min(ds.raster_count());
        let rasterband = ds
            .rasterband(band_idx)
            .with_context(|| format!("failed to open source band {band_idx}"))?;
        let nodata_u16 = rasterband
            .no_data_value()
            .filter(|v| *v >= 0.0 && *v <= 65535.0)
            .map(|v| v.round() as u16);

        let buf = rasterband
            .read_as::<u16>((read_x0, read_y0), (read_w, read_h), (read_w, read_h), None)
            .with_context(|| format!("failed to read band {band_idx} window"))?;
        let plane = buf.data();

        for r in 0..read_h {
            let dst_r = r + pad_top as usize;
            let src_row_off = r * read_w;
            let dst_row_off = dst_r * win_w;
            for c in 0..read_w {
                let mut v = plane[src_row_off + c];
                if nodata_u16.is_some_and(|nd| v == nd) {
                    v = 0;
                }
                let dst_idx = (dst_row_off + c + pad_left as usize) * bands + b;
                pixels[dst_idx] = v;
            }
        }
    }

    Ok(SourceWindow {
        x0: win_x0,
        y0: win_y0,
        width: win_w,
        height: win_h,
        bands,
        pixels,
    })
}

/// Compute the projected `[min_samp, max_samp, min_line, max_line]` bounding box of an output tile
/// in sensor pixel coordinates by sampling a 5x5 grid across the tile over `[h_min, h_max]`.
pub fn estimate_tile_source_bounds(
    grid: &OrthoGridSpec,
    tile_col0: usize,
    tile_row0: usize,
    tile_w: usize,
    tile_h: usize,
    dem: &DemGrid,
    rpc: &RpcModel,
) -> (f64, f64, f64, f64) {
    let mut min_s = f64::INFINITY;
    let mut max_s = f64::NEG_INFINITY;
    let mut min_l = f64::INFINITY;
    let mut max_l = f64::NEG_INFINITY;

    for gy in 0..=4 {
        let row = tile_row0 + (gy * tile_h.saturating_sub(1)) / 4;
        for gx in 0..=4 {
            let col = tile_col0 + (gx * tile_w.saturating_sub(1)) / 4;
            let (lon, lat) = grid.pixel_center_lon_lat(col, row);
            let h = dem.sample_height(lon, lat);
            for dh in [-40.0, 0.0, 40.0] {
                let (s, l) = rpc.ground_to_image(lon, lat, h + dh);
                min_s = min_s.min(s);
                max_s = max_s.max(s);
                min_l = min_l.min(l);
                max_l = max_l.max(l);
            }
        }
    }
    (min_s, max_s, min_l, max_l)
}

/// Fit global 4-band MSS -> PAN linear regression (`P_syn = w0 + w1*B + w2*G + w3*R + w4*NIR`)
/// and Gram-Schmidt covariance injection gains (`g_k = cov(Band_k, P_syn) / var(P_syn)`)
/// by sampling valid overlapping ground points across the scene.
pub fn fit_pan_fusion_model(
    mode: PanSharpenMode,
    grid: &OrthoGridSpec,
    dem: &DemGrid,
    mss_ds: &Dataset,
    mss_rpc: &RpcModel,
    pan_ds: &Dataset,
    pan_rpc: &RpcModel,
) -> Result<PanFusionModel> {
    if mode == PanSharpenMode::None {
        return Ok(PanFusionModel::disabled());
    }

    let (mss_w, mss_h) = mss_ds.raster_size();
    let (pan_w, pan_h) = pan_ds.raster_size();
    let bands = grid.band_count.clamp(1, 4);

    // Sample a coarse 24x24 ground grid across the output orthorectified frame
    let steps = 24usize;
    let mut samples_mss: Vec<[f64; 4]> = Vec::with_capacity(steps * steps);
    let mut samples_pan: Vec<f64> = Vec::with_capacity(steps * steps);

    for gy in 1..steps {
        let row = (gy * grid.height) / steps;
        for gx in 1..steps {
            let col = (gx * grid.width) / steps;
            let (lon, lat) = grid.pixel_center_lon_lat(col, row);
            let h = dem.sample_height(lon, lat);

            let (ms, ml) = mss_rpc.ground_to_image(lon, lat, h);
            let (ps, pl) = pan_rpc.ground_to_image(lon, lat, h);

            let mi_x = ms.round() as isize;
            let mi_y = ml.round() as isize;
            let pi_x = ps.round() as isize;
            let pi_y = pl.round() as isize;

            if mi_x < 1
                || mi_y < 1
                || mi_x >= mss_w as isize - 1
                || mi_y >= mss_h as isize - 1
                || pi_x < 2
                || pi_y < 2
                || pi_x >= pan_w as isize - 2
                || pi_y >= pan_h as isize - 2
            {
                continue;
            }

            let mut m_val = [0.0_f64; 4];
            let mut valid = true;
            for (b, slot) in m_val.iter_mut().enumerate() {
                let bi = (b + 1).min(mss_ds.raster_count());
                let buf =
                    mss_ds
                        .rasterband(bi)?
                        .read_as::<u16>((mi_x, mi_y), (1, 1), (1, 1), None)?;
                let v = buf.data()[0];
                if b < bands && v == 0 {
                    valid = false;
                    break;
                }
                *slot = v as f64;
            }
            if !valid {
                continue;
            }

            // Average a 4x4 neighborhood on PAN to simulate low-pass PAN at MSS scale
            let pan_patch =
                pan_ds
                    .rasterband(1)?
                    .read_as::<u16>((pi_x - 1, pi_y - 1), (4, 4), (4, 4), None)?;
            if pan_patch.data().contains(&0) {
                continue;
            }
            let p_low: f64 = pan_patch.data().iter().map(|&v| v as f64).sum::<f64>() / 16.0;

            samples_mss.push(m_val);
            samples_pan.push(p_low);
        }
    }

    if samples_mss.len() < 16 {
        // Safe equal-weight fallback when few valid samples overlap
        let w = 1.0 / (bands as f32);
        let mut syn_weights = [0.0_f32; 4];
        for sw in syn_weights.iter_mut().take(bands) {
            *sw = w;
        }
        return Ok(PanFusionModel {
            mode,
            intercept: 0.0,
            syn_weights,
            gs_gains: [1.0; 4],
        });
    }

    // Solve damped normal equations (X^T X + lambda I) w = X^T y for w = [w0, w1..w_{bands}]
    let dim = bands + 1;
    let mut xtx = vec![0.0_f64; dim * dim];
    let mut xty = vec![0.0_f64; dim];

    for (m, &p) in samples_mss.iter().zip(samples_pan.iter()) {
        let mut row = [0.0_f64; 5];
        row[0] = 1.0;
        row[1..(bands + 1)].copy_from_slice(&m[..bands]);
        for i in 0..dim {
            xty[i] += row[i] * p;
            for j in 0..dim {
                xtx[i * dim + j] += row[i] * row[j];
            }
        }
    }
    for i in 1..dim {
        xtx[i * dim + i] += 1e-3 * xtx[i * dim + i].max(1.0);
    }

    let sol = solve_linear_system(&xtx, &xty, dim).unwrap_or_else(|| {
        let mut v = vec![0.0; dim];
        for item in v.iter_mut().skip(1) {
            *item = 1.0 / bands as f64;
        }
        v
    });

    let intercept = sol[0];
    let mut syn_weights = [0.0_f32; 4];
    for b in 0..bands {
        // Clamp weights to non-negative physically meaningful range
        syn_weights[b] = sol[b + 1].max(0.02) as f32;
    }

    // Compute Gram-Schmidt covariance gains g_k = cov(Band_k, P_syn) / var(P_syn)
    let mut p_syns = Vec::with_capacity(samples_mss.len());
    for m in &samples_mss {
        let ps = intercept as f64 + (0..4).map(|b| syn_weights[b] as f64 * m[b]).sum::<f64>();
        p_syns.push(ps);
    }
    let n = p_syns.len() as f64;
    let mean_p = p_syns.iter().sum::<f64>() / n;
    let var_p = (p_syns.iter().map(|&p| (p - mean_p).powi(2)).sum::<f64>() / n).max(1.0);

    let mut gs_gains = [1.0_f32; 4];
    for b in 0..4 {
        let mean_b = samples_mss.iter().map(|m| m[b]).sum::<f64>() / n;
        let cov_bp = samples_mss
            .iter()
            .zip(p_syns.iter())
            .map(|(m, &p)| (m[b] - mean_b) * (p - mean_p))
            .sum::<f64>()
            / n;
        gs_gains[b] = (cov_bp / var_p).clamp(0.15, 2.5) as f32;
    }

    Ok(PanFusionModel {
        mode,
        intercept: intercept as f32,
        syn_weights,
        gs_gains,
    })
}

/// Multi-core `rayon` reference tile processor producing `tile_w * tile_h * 4` band-interleaved `u16`s
/// with mathematics identical to `src/shaders/preproc.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn process_tile_cpu(
    grid: &OrthoGridSpec,
    tile_col0: usize,
    tile_row0: usize,
    tile_w: usize,
    tile_h: usize,
    dem: &DemGrid,
    mss_rpc: &RpcModel,
    mss_win: &SourceWindow,
    pan_rpc_and_win: Option<(&RpcModel, &SourceWindow)>,
    fusion: &PanFusionModel,
) -> Vec<u16> {
    let mut out = vec![0u16; tile_w * tile_h * 4];
    let bands = grid.band_count.clamp(1, 4);

    out.par_chunks_mut(tile_w * 4)
        .enumerate()
        .for_each(|(ty, row_out)| {
            let global_row = tile_row0 + ty;
            for tx in 0..tile_w {
                let global_col = tile_col0 + tx;
                let (lon, lat) = grid.pixel_center_lon_lat(global_col, global_row);
                let h_dem = dem.sample_height(lon, lat);

                let (ms, ml) = mss_rpc.ground_to_image(lon, lat, h_dem);
                let local_mx = ms - mss_win.x0 as f64;
                let local_my = ml - mss_win.y0 as f64;

                let Some(mut vals) = sample_mss_bicubic_cpu(mss_win, local_mx, local_my, bands)
                else {
                    continue;
                };

                if fusion.mode != PanSharpenMode::None {
                    let Some((pan_rpc, pan_win)) = pan_rpc_and_win else {
                        continue;
                    };
                    let (ps, pl) = pan_rpc.ground_to_image(lon, lat, h_dem);
                    let local_px = ps - pan_win.x0 as f64;
                    let local_py = pl - pan_win.y0 as f64;
                    let Some(pan_val) = sample_pan_bicubic_cpu(pan_win, local_px, local_py) else {
                        continue;
                    };
                    let p_syn = (fusion.intercept as f64
                        + fusion.syn_weights[0] as f64 * vals[0]
                        + fusion.syn_weights[1] as f64 * vals[1]
                        + fusion.syn_weights[2] as f64 * vals[2]
                        + fusion.syn_weights[3] as f64 * vals[3])
                        .max(1.0);

                    match fusion.mode {
                        PanSharpenMode::GramSchmidt => {
                            let delta = (pan_val - p_syn).clamp(-0.65 * p_syn, 1.65 * p_syn);
                            for (val, &gain) in vals.iter_mut().zip(fusion.gs_gains.iter()) {
                                *val += gain as f64 * delta;
                            }
                        }
                        PanSharpenMode::Brovey => {
                            let ratio = (pan_val / p_syn).clamp(0.35, 2.60);
                            for v in &mut vals {
                                *v *= ratio;
                            }
                        }
                        PanSharpenMode::None => {}
                    }
                }

                let dst = &mut row_out[tx * 4..tx * 4 + 4];
                for b in 0..4 {
                    dst[b] = vals[b].round().clamp(1.0, 65535.0) as u16;
                }
            }
        });

    out
}

#[inline]
fn catmull_rom(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

fn sample_mss_bicubic_cpu(win: &SourceWindow, x: f64, y: f64, bands: usize) -> Option<[f64; 4]> {
    let w = win.width as isize;
    let h = win.height as isize;
    if x < 0.0 || y < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 {
        return None;
    }

    let ix = x.floor() as isize;
    let iy = y.floor() as isize;
    let tx = x - ix as f64;
    let ty = y - iy as f64;
    let ix1 = (ix + 1).min(w - 1);
    let iy1 = (iy + 1).min(h - 1);

    for py in [iy, iy1] {
        for px in [ix, ix1] {
            let base = (py as usize * win.width + px as usize) * win.bands;
            if (0..bands).all(|b| win.pixels[base + b] == 0) {
                return None;
            }
        }
    }

    let mut outer_ok = ix >= 1 && iy >= 1 && (ix + 2) < w && (iy + 2) < h;
    if outer_ok {
        'outer: for j in -1..=2 {
            for i in -1..=2 {
                let base = ((iy + j) as usize * win.width + (ix + i) as usize) * win.bands;
                if (0..bands).all(|b| win.pixels[base + b] == 0) {
                    outer_ok = false;
                    break 'outer;
                }
            }
        }
    }

    let mut out = [0.0_f64; 4];
    if outer_ok {
        let wx = catmull_rom(tx);
        let wy = catmull_rom(ty);
        for (j, &wy_j) in wy.iter().enumerate() {
            let py = (iy + j as isize - 1) as usize;
            let mut row_acc = [0.0_f64; 4];
            for (i, &wx_i) in wx.iter().enumerate() {
                let px = (ix + i as isize - 1) as usize;
                let base = (py * win.width + px) * win.bands;
                for (b, acc_b) in row_acc.iter_mut().enumerate() {
                    let bi = b.min(bands - 1);
                    *acc_b += wx_i * (win.pixels[base + bi] as f64);
                }
            }
            for b in 0..4 {
                out[b] += wy_j * row_acc[b];
            }
        }
    } else {
        let b00 = (iy as usize * win.width + ix as usize) * win.bands;
        let b10 = (iy as usize * win.width + ix1 as usize) * win.bands;
        let b01 = (iy1 as usize * win.width + ix as usize) * win.bands;
        let b11 = (iy1 as usize * win.width + ix1 as usize) * win.bands;
        for (b, out_b) in out.iter_mut().enumerate() {
            let bi = b.min(bands - 1);
            let v00 = win.pixels[b00 + bi] as f64;
            let v10 = win.pixels[b10 + bi] as f64;
            let v01 = win.pixels[b01 + bi] as f64;
            let v11 = win.pixels[b11 + bi] as f64;
            let top = v00 + tx * (v10 - v00);
            let bot = v01 + tx * (v11 - v01);
            *out_b = top + ty * (bot - top);
        }
    }

    for v in &mut out {
        *v = v.clamp(1.0, 65535.0);
    }
    Some(out)
}

fn sample_pan_bicubic_cpu(win: &SourceWindow, x: f64, y: f64) -> Option<f64> {
    let w = win.width as isize;
    let h = win.height as isize;
    if x < 0.0 || y < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 {
        return None;
    }

    let ix = x.floor() as isize;
    let iy = y.floor() as isize;
    let tx = x - ix as f64;
    let ty = y - iy as f64;
    let ix1 = (ix + 1).min(w - 1);
    let iy1 = (iy + 1).min(h - 1);

    let v00 = win.pixels[iy as usize * win.width + ix as usize];
    let v10 = win.pixels[iy as usize * win.width + ix1 as usize];
    let v01 = win.pixels[iy1 as usize * win.width + ix as usize];
    let v11 = win.pixels[iy1 as usize * win.width + ix1 as usize];
    if v00 == 0 || v10 == 0 || v01 == 0 || v11 == 0 {
        return None;
    }

    let mut outer_ok = ix >= 1 && iy >= 1 && (ix + 2) < w && (iy + 2) < h;
    if outer_ok {
        'outer: for j in -1..=2 {
            for i in -1..=2 {
                if win.pixels[(iy + j) as usize * win.width + (ix + i) as usize] == 0 {
                    outer_ok = false;
                    break 'outer;
                }
            }
        }
    }

    let val = if outer_ok {
        let wx = catmull_rom(tx);
        let wy = catmull_rom(ty);
        let mut sum = 0.0;
        for (j, &wy_j) in wy.iter().enumerate() {
            let py = (iy + j as isize - 1) as usize;
            let mut row_sum = 0.0;
            for (i, &wx_i) in wx.iter().enumerate() {
                let px = (ix + i as isize - 1) as usize;
                row_sum += wx_i * (win.pixels[py * win.width + px] as f64);
            }
            sum += wy_j * row_sum;
        }
        sum
    } else {
        let top = v00 as f64 + tx * (v10 as f64 - v00 as f64);
        let bot = v01 as f64 + tx * (v11 as f64 - v01 as f64);
        top + ty * (bot - top)
    };

    Some(val.clamp(1.0, 65535.0))
}

/// Small dense Gaussian elimination with partial pivoting (`n <= 6`).
pub fn solve_linear_system(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut mat = a.to_vec();
    let mut rhs = b.to_vec();

    for k in 0..n {
        let mut piv = k;
        let mut max_val = mat[k * n + k].abs();
        for r in (k + 1)..n {
            let v = mat[r * n + k].abs();
            if v > max_val {
                max_val = v;
                piv = r;
            }
        }
        if max_val < 1e-12 {
            return None;
        }
        if piv != k {
            for c in k..n {
                mat.swap(k * n + c, piv * n + c);
            }
            rhs.swap(k, piv);
        }
        let diag = mat[k * n + k];
        for r in (k + 1)..n {
            let factor = mat[r * n + k] / diag;
            mat[r * n + k] = 0.0;
            for c in (k + 1)..n {
                mat[r * n + c] -= factor * mat[k * n + c];
            }
            rhs[r] -= factor * rhs[k];
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for j in (i + 1)..n {
            s -= mat[i * n + j] * x[j];
        }
        x[i] = s / mat[i * n + i];
    }
    Some(x)
}

/// CPU `rayon` fallback for 2x2 nodata-aware (`0` = nodata) downsampling of 4-channel `u16` tiles.
pub fn downsample_u16_4ch_2x_cpu(
    src_pixels: &[u16],
    src_w: usize,
    src_h: usize,
) -> (usize, usize, Vec<u16>) {
    let dst_w = src_w.div_ceil(2);
    let dst_h = src_h.div_ceil(2);
    let mut out = vec![0u16; dst_w * dst_h * 4];

    out.par_chunks_mut(dst_w * 4)
        .enumerate()
        .for_each(|(dy, row_dst)| {
            let sy0 = dy * 2;
            for dx in 0..dst_w {
                let sx0 = dx * 2;
                let mut acc = [0u32; 4];
                let mut cnt = [0u32; 4];
                for oy in 0..2 {
                    let sy = sy0 + oy;
                    if sy < src_h {
                        for ox in 0..2 {
                            let sx = sx0 + ox;
                            if sx < src_w {
                                let base = (sy * src_w + sx) * 4;
                                for b in 0..4 {
                                    let v = src_pixels[base + b] as u32;
                                    if v > 0 {
                                        acc[b] += v;
                                        cnt[b] += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                let dst = &mut row_dst[dx * 4..dx * 4 + 4];
                for b in 0..4 {
                    dst[b] = (acc[b] + (cnt[b] >> 1)).checked_div(cnt[b]).unwrap_or(0) as u16;
                }
            }
        });

    (dst_w, dst_h, out)
}

pub fn count_pyramid_steps_after_level1(mut w: usize, mut h: usize) -> usize {
    let mut steps = 0usize;
    while w.max(h) > 256 {
        w = w.div_ceil(2);
        h = h.div_ceil(2);
        steps += 1;
    }
    steps
}

pub fn build_u16_4ch_pyramid_from_level1_cpu(level1: PyramidLevel<u16>) -> Vec<PyramidLevel<u16>> {
    build_u16_4ch_pyramid_from_level1_cpu_with_progress(level1, |_, _, _, _, _| {})
}

pub fn build_u16_4ch_pyramid_from_level1_cpu_with_progress<F>(
    level1: PyramidLevel<u16>,
    mut on_level: F,
) -> Vec<PyramidLevel<u16>>
where
    F: FnMut(usize, usize, i32, usize, usize),
{
    let total_steps = count_pyramid_steps_after_level1(level1.width, level1.height);
    let mut levels = vec![level1];
    let mut step_idx = 0usize;
    while {
        let last = levels.last().unwrap();
        last.width.max(last.height) > 256
    } {
        let prev = levels.last().unwrap();
        let next_factor = prev.factor * 2;
        let (nw, nh, npx) = downsample_u16_4ch_2x_cpu(&prev.pixels, prev.width, prev.height);
        levels.push(PyramidLevel {
            factor: next_factor,
            width: nw,
            height: nh,
            pixels: npx,
        });
        step_idx += 1;
        on_level(step_idx, total_steps.max(step_idx), next_factor, nw, nh);
    }
    levels
}

/// CPU `rayon` fallback for 2x2 premultiplied-alpha downsampling of `RGBA8` tiles.
pub fn downsample_rgba8_2x_cpu(
    src_rgba: &[u8],
    src_w: usize,
    src_h: usize,
) -> (usize, usize, Vec<u8>) {
    let dst_w = src_w.div_ceil(2);
    let dst_h = src_h.div_ceil(2);
    let mut out = vec![0u8; dst_w * dst_h * 4];

    out.par_chunks_mut(dst_w * 4)
        .enumerate()
        .for_each(|(dy, row_dst)| {
            let sy0 = dy * 2;
            for dx in 0..dst_w {
                let sx0 = dx * 2;
                let mut rgb_premul = [0.0_f32; 3];
                let mut alpha_sum = 0.0_f32;
                let mut sample_cnt = 0.0_f32;

                for oy in 0..2 {
                    let sy = sy0 + oy;
                    if sy < src_h {
                        for ox in 0..2 {
                            let sx = sx0 + ox;
                            if sx < src_w {
                                let base = (sy * src_w + sx) * 4;
                                let a = src_rgba[base + 3] as f32;
                                rgb_premul[0] += (src_rgba[base] as f32) * a;
                                rgb_premul[1] += (src_rgba[base + 1] as f32) * a;
                                rgb_premul[2] += (src_rgba[base + 2] as f32) * a;
                                alpha_sum += a;
                                sample_cnt += 1.0;
                            }
                        }
                    }
                }

                if alpha_sum > 0.5 && sample_cnt > 0.0 {
                    let dst = &mut row_dst[dx * 4..dx * 4 + 4];
                    dst[0] = (rgb_premul[0] / alpha_sum).round().clamp(0.0, 255.0) as u8;
                    dst[1] = (rgb_premul[1] / alpha_sum).round().clamp(0.0, 255.0) as u8;
                    dst[2] = (rgb_premul[2] / alpha_sum).round().clamp(0.0, 255.0) as u8;
                    dst[3] = (alpha_sum / sample_cnt).round().clamp(0.0, 255.0) as u8;
                }
            }
        });

    (dst_w, dst_h, out)
}

pub fn build_rgba8_pyramid_from_level1_cpu(level1: PyramidLevel<u8>) -> Vec<PyramidLevel<u8>> {
    build_rgba8_pyramid_from_level1_cpu_with_progress(level1, |_, _, _, _, _| {})
}

pub fn build_rgba8_pyramid_from_level1_cpu_with_progress<F>(
    level1: PyramidLevel<u8>,
    mut on_level: F,
) -> Vec<PyramidLevel<u8>>
where
    F: FnMut(usize, usize, i32, usize, usize),
{
    let total_steps = count_pyramid_steps_after_level1(level1.width, level1.height);
    let mut levels = vec![level1];
    let mut step_idx = 0usize;
    while {
        let last = levels.last().unwrap();
        last.width.max(last.height) > 256
    } {
        let prev = levels.last().unwrap();
        let next_factor = prev.factor * 2;
        let (nw, nh, npx) = downsample_rgba8_2x_cpu(&prev.pixels, prev.width, prev.height);
        levels.push(PyramidLevel {
            factor: next_factor,
            width: nw,
            height: nh,
            pixels: npx,
        });
        step_idx += 1;
        on_level(step_idx, total_steps.max(step_idx), next_factor, nw, nh);
    }
    levels
}
