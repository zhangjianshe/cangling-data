// cangling-data — Fused DEM + RPC00B + Affine Calibration + Bicubic + Pan-Sharpening Kernel

struct RpcBlock {
    // [tile_lon_minus_long_off, tile_lat_minus_lat_off, inv_long_scale, inv_lat_scale]
    norm_lon_lat: vec4<f32>,
    // [height_off, inv_height_scale, samp_off, samp_scale]
    norm_h_samp: vec4<f32>,
    // [line_off, line_scale, window_x0, window_y0]
    norm_line_win: vec4<f32>,
    // [a0, a1, a2, b0]
    affine_a: vec4<f32>,
    // [b1, b2, window_w, window_h]
    affine_b: vec4<f32>,
    line_num: array<vec4<f32>, 5>,
    line_den: array<vec4<f32>, 5>,
    samp_num: array<vec4<f32>, 5>,
    samp_den: array<vec4<f32>, 5>,
}

struct TileUniforms {
    // [tile_w, tile_h, mss_bands, pan_mode]
    dims: vec4<u32>,
    // [pixel_dlon, pixel_dlat, tile_lon_minus_dem_origin, dem_origin_minus_tile_lat]
    geo_step: vec4<f32>,
    // [inv_dem_dlon, inv_dem_dlat, dem_w, dem_h]
    dem_meta: vec4<f32>,
    // [fusion_intercept, 0, 0, 0]
    fusion_head: vec4<f32>,
    syn_weights: vec4<f32>,
    gs_gains: vec4<f32>,
    mss_rpc: RpcBlock,
    pan_rpc: RpcBlock,
}

@group(0) @binding(0) var<uniform> params: TileUniforms;
@group(0) @binding(1) var<storage, read> dem_buf: array<f32>;
@group(0) @binding(2) var<storage, read> mss_buf: array<u32>;
@group(0) @binding(3) var<storage, read> pan_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<u32>;

fn read_u16_mss(idx: u32) -> u32 {
    let word = mss_buf[idx >> 1u];
    let shift = (idx & 1u) * 16u;
    return (word >> shift) & 0xFFFFu;
}

fn read_u16_pan(idx: u32) -> u32 {
    let word = pan_buf[idx >> 1u];
    let shift = (idx & 1u) * 16u;
    return (word >> shift) & 0xFFFFu;
}

fn sample_dem(rel_dlon: f32, rel_dlat_south: f32) -> f32 {
    let dem_w = u32(params.dem_meta.z);
    let dem_h = u32(params.dem_meta.w);
    let fx = (params.geo_step.z + rel_dlon) * params.dem_meta.x - 0.5;
    let fy = (params.geo_step.w + rel_dlat_south) * params.dem_meta.y - 0.5;

    let cx = clamp(fx, 0.0, f32(dem_w - 1u));
    let cy = clamp(fy, 0.0, f32(dem_h - 1u));
    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, dem_w - 1u);
    let y1 = min(y0 + 1u, dem_h - 1u);
    let tx = cx - f32(x0);
    let ty = cy - f32(y0);

    let v00 = dem_buf[y0 * dem_w + x0];
    let v10 = dem_buf[y0 * dem_w + x1];
    let v01 = dem_buf[y1 * dem_w + x0];
    let v11 = dem_buf[y1 * dem_w + x1];

    let top = v00 + tx * (v10 - v00);
    let bot = v01 + tx * (v11 - v01);
    return top + ty * (bot - top);
}

fn eval_poly20(c: array<vec4<f32>, 5>, b0: vec4<f32>, b1: vec4<f32>, b2: vec4<f32>, b3: vec4<f32>, b4: vec4<f32>) -> f32 {
    return dot(c[0], b0) + dot(c[1], b1) + dot(c[2], b2) + dot(c[3], b3) + dot(c[4], b4);
}

// Returns local window coordinates (local_x, local_y) inside the cropped SourceWindow.
fn project_rpc_local(rpc: RpcBlock, rel_dlon: f32, rel_dlat_south: f32, height_m: f32) -> vec2<f32> {
    let l = (rpc.norm_lon_lat.x + rel_dlon) * rpc.norm_lon_lat.z;
    let p = (rpc.norm_lon_lat.y - rel_dlat_south) * rpc.norm_lon_lat.w;
    let h = (height_m - rpc.norm_h_samp.x) * rpc.norm_h_samp.y;

    let ll = l * l;
    let pp = p * p;
    let hh = h * h;

    let b0 = vec4<f32>(1.0, l, p, h);
    let b1 = vec4<f32>(l * p, l * h, p * h, ll);
    let b2 = vec4<f32>(pp, hh, p * l * h, ll * l);
    let b3 = vec4<f32>(l * pp, l * hh, ll * p, pp * p);
    let b4 = vec4<f32>(p * hh, ll * h, pp * h, hh * h);

    let rn = eval_poly20(rpc.line_num, b0, b1, b2, b3, b4) / eval_poly20(rpc.line_den, b0, b1, b2, b3, b4);
    let cn = eval_poly20(rpc.samp_num, b0, b1, b2, b3, b4) / eval_poly20(rpc.samp_den, b0, b1, b2, b3, b4);

    let s_raw = cn * rpc.norm_h_samp.w + rpc.norm_h_samp.z;
    let l_raw = rn * rpc.norm_line_win.y + rpc.norm_line_win.x;

    let s_corr = rpc.affine_a.x + rpc.affine_a.y * s_raw + rpc.affine_a.z * l_raw;
    let l_corr = rpc.affine_a.w + rpc.affine_b.x * s_raw + rpc.affine_b.y * l_raw;

    return vec2<f32>(s_corr - rpc.norm_line_win.z, l_corr - rpc.norm_line_win.w);
}

fn catmull_rom_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3
    );
}

struct SampledMss {
    valid: bool,
    vals: vec4<f32>,
}

fn sample_mss_bicubic(local_xy: vec2<f32>, win_w: i32, win_h: i32, bands: u32) -> SampledMss {
    let x = local_xy.x;
    let y = local_xy.y;
    if (x < 0.0 || y < 0.0 || x > f32(win_w - 1) || y > f32(win_h - 1)) {
        return SampledMss(false, vec4<f32>(0.0));
    }

    let ix = i32(floor(x));
    let iy = i32(floor(y));
    let tx = x - f32(ix);
    let ty = y - f32(iy);

    let ix1 = min(ix + 1, win_w - 1);
    let iy1 = min(iy + 1, win_h - 1);

    // Check inner 2x2 valid mask (0 = nodata across all bands)
    var inner_ok = true;
    for (var dy = 0; dy <= 1; dy = dy + 1) {
        let py = select(iy, iy1, dy == 1);
        for (var dx = 0; dx <= 1; dx = dx + 1) {
            let px = select(ix, ix1, dx == 1);
            let base = (u32(py) * u32(win_w) + u32(px)) * bands;
            var any_nz = false;
            for (var b = 0u; b < bands; b = b + 1u) {
                if (read_u16_mss(base + b) > 0u) {
                    any_nz = true;
                }
            }
            if (!any_nz) {
                inner_ok = false;
            }
        }
    }
    if (!inner_ok) {
        return SampledMss(false, vec4<f32>(0.0));
    }

    let wx = catmull_rom_weights(tx);
    let wy = catmull_rom_weights(ty);
    let wx_arr = array<f32, 4>(wx.x, wx.y, wx.z, wx.w);
    let wy_arr = array<f32, 4>(wy.x, wy.y, wy.z, wy.w);

    // Check if full 4x4 neighborhood is inside valid pixels; otherwise use bilinear on valid inner 2x2
    var outer_ok = (ix >= 1 && iy >= 1 && (ix + 2) < win_w && (iy + 2) < win_h);
    if (outer_ok) {
        for (var j = -1; j <= 2; j = j + 1) {
            for (var i = -1; i <= 2; i = i + 1) {
                let base = (u32(iy + j) * u32(win_w) + u32(ix + i)) * bands;
                var any_nz = false;
                for (var b = 0u; b < bands; b = b + 1u) {
                    if (read_u16_mss(base + b) > 0u) {
                        any_nz = true;
                    }
                }
                if (!any_nz) {
                    outer_ok = false;
                }
            }
        }
    }

    var out_vals = vec4<f32>(0.0);
    if (outer_ok) {
        for (var j = 0; j < 4; j = j + 1) {
            let py = u32(iy + j - 1);
            var row_acc = vec4<f32>(0.0);
            for (var i = 0; i < 4; i = i + 1) {
                let px = u32(ix + i - 1);
                let base = (py * u32(win_w) + px) * bands;
                let w = wx_arr[i];
                let c0 = f32(read_u16_mss(base));
                let c1 = select(c0, f32(read_u16_mss(base + min(1u, bands - 1u))), bands > 1u);
                let c2 = select(c0, f32(read_u16_mss(base + min(2u, bands - 1u))), bands > 2u);
                let c3 = select(c0, f32(read_u16_mss(base + min(3u, bands - 1u))), bands > 3u);
                row_acc = row_acc + w * vec4<f32>(c0, c1, c2, c3);
            }
            out_vals = out_vals + wy_arr[j] * row_acc;
        }
    } else {
        let b00 = (u32(iy) * u32(win_w) + u32(ix)) * bands;
        let b10 = (u32(iy) * u32(win_w) + u32(ix1)) * bands;
        let b01 = (u32(iy1) * u32(win_w) + u32(ix)) * bands;
        let b11 = (u32(iy1) * u32(win_w) + u32(ix1)) * bands;
        for (var b = 0u; b < 4u; b = b + 1u) {
            let bi = min(b, bands - 1u);
            let v00 = f32(read_u16_mss(b00 + bi));
            let v10 = f32(read_u16_mss(b10 + bi));
            let v01 = f32(read_u16_mss(b01 + bi));
            let v11 = f32(read_u16_mss(b11 + bi));
            let top = v00 + tx * (v10 - v00);
            let bot = v01 + tx * (v11 - v01);
            out_vals[b] = top + ty * (bot - top);
        }
    }

    out_vals = clamp(out_vals, vec4<f32>(1.0), vec4<f32>(65535.0));
    return SampledMss(true, out_vals);
}

struct SampledPan {
    valid: bool,
    val: f32,
}

fn sample_pan_bicubic(local_xy: vec2<f32>, win_w: i32, win_h: i32) -> SampledPan {
    let x = local_xy.x;
    let y = local_xy.y;
    if (win_w <= 0 || win_h <= 0 || x < 0.0 || y < 0.0 || x > f32(win_w - 1) || y > f32(win_h - 1)) {
        return SampledPan(false, 0.0);
    }

    let ix = i32(floor(x));
    let iy = i32(floor(y));
    let tx = x - f32(ix);
    let ty = y - f32(iy);
    let ix1 = min(ix + 1, win_w - 1);
    let iy1 = min(iy + 1, win_h - 1);

    let v00 = read_u16_pan(u32(iy) * u32(win_w) + u32(ix));
    let v10 = read_u16_pan(u32(iy) * u32(win_w) + u32(ix1));
    let v01 = read_u16_pan(u32(iy1) * u32(win_w) + u32(ix));
    let v11 = read_u16_pan(u32(iy1) * u32(win_w) + u32(ix1));

    if (v00 == 0u || v10 == 0u || v01 == 0u || v11 == 0u) {
        return SampledPan(false, 0.0);
    }

    var outer_ok = (ix >= 1 && iy >= 1 && (ix + 2) < win_w && (iy + 2) < win_h);
    if (outer_ok) {
        for (var j = -1; j <= 2; j = j + 1) {
            for (var i = -1; i <= 2; i = i + 1) {
                if (read_u16_pan(u32(iy + j) * u32(win_w) + u32(ix + i)) == 0u) {
                    outer_ok = false;
                }
            }
        }
    }

    var res = 0.0;
    if (outer_ok) {
        let wx = catmull_rom_weights(tx);
        let wy = catmull_rom_weights(ty);
        let wx_arr = array<f32, 4>(wx.x, wx.y, wx.z, wx.w);
        let wy_arr = array<f32, 4>(wy.x, wy.y, wy.z, wy.w);
        for (var j = 0; j < 4; j = j + 1) {
            let py = u32(iy + j - 1);
            var row_sum = 0.0;
            for (var i = 0; i < 4; i = i + 1) {
                let px = u32(ix + i - 1);
                row_sum = row_sum + wx_arr[i] * f32(read_u16_pan(py * u32(win_w) + px));
            }
            res = res + wy_arr[j] * row_sum;
        }
    } else {
        let top = f32(v00) + tx * (f32(v10) - f32(v00));
        let bot = f32(v01) + tx * (f32(v11) - f32(v01));
        res = top + ty * (bot - top);
    }

    return SampledPan(true, clamp(res, 1.0, 65535.0));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile_w = params.dims.x;
    let tile_h = params.dims.y;
    if (gid.x >= tile_w || gid.y >= tile_h) {
        return;
    }

    let pixel_idx = gid.y * tile_w + gid.x;
    let out_base = pixel_idx * 2u;

    let rel_dlon = f32(gid.x) * params.geo_step.x;
    let rel_dlat_south = f32(gid.y) * params.geo_step.y;

    let h_dem = sample_dem(rel_dlon, rel_dlat_south);

    let mss_xy = project_rpc_local(params.mss_rpc, rel_dlon, rel_dlat_south, h_dem);
    let mss_win_w = i32(params.mss_rpc.affine_b.z);
    let mss_win_h = i32(params.mss_rpc.affine_b.w);
    let mss_sample = sample_mss_bicubic(mss_xy, mss_win_w, mss_win_h, params.dims.z);

    if (!mss_sample.valid) {
        out_buf[out_base] = 0u;
        out_buf[out_base + 1u] = 0u;
        return;
    }

    var fused = mss_sample.vals;
    let pan_mode = params.dims.w;
    if (pan_mode != 0u) {
        let pan_xy = project_rpc_local(params.pan_rpc, rel_dlon, rel_dlat_south, h_dem);
        let pan_win_w = i32(params.pan_rpc.affine_b.z);
        let pan_win_h = i32(params.pan_rpc.affine_b.w);
        let pan_sample = sample_pan_bicubic(pan_xy, pan_win_w, pan_win_h);
        if (!pan_sample.valid) {
            out_buf[out_base] = 0u;
            out_buf[out_base + 1u] = 0u;
            return;
        }
        let p_syn = max(1.0, params.fusion_head.x + dot(params.syn_weights, fused));
        if (pan_mode == 1u) {
            // Gram-Schmidt covariance detail injection (clamped to prevent dark-shadow overshoot)
            let delta = clamp(pan_sample.val - p_syn, -0.65 * p_syn, 1.65 * p_syn);
            fused = fused + params.gs_gains * delta;
        } else {
            // NIR-compensated Brovey ratio fusion
            let ratio = clamp(pan_sample.val / p_syn, 0.35, 2.60);
            fused = fused * ratio;
        }
    }

    let q0 = u32(clamp(round(fused.x), 1.0, 65535.0));
    let q1 = u32(clamp(round(fused.y), 1.0, 65535.0));
    let q2 = u32(clamp(round(fused.z), 1.0, 65535.0));
    let q3 = u32(clamp(round(fused.w), 1.0, 65535.0));

    out_buf[out_base] = q0 | (q1 << 16u);
    out_buf[out_base + 1u] = q2 | (q3 << 16u);
}
