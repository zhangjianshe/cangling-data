// cangling-data — GPU 2x2 Pyramid Overview Downsampling Compute Shaders
// Entrypoint 1: `downsample_u16_4ch` — Nodata-aware (0 = nodata) 4-channel UInt16 2x2 box average
// Entrypoint 2: `downsample_rgba8`   — Premultiplied-alpha 4-channel RGBA8 2x2 box average

struct DownsampleParams {
    // [src_w, src_h, dst_w, dst_h]
    dims: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: DownsampleParams;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<u32>;

fn unpack_u16_4(pixel_idx: u32) -> vec4<u32> {
    let base = pixel_idx * 2u;
    let w0 = src_buf[base];
    let w1 = src_buf[base + 1u];
    return vec4<u32>(
        w0 & 0xFFFFu,
        (w0 >> 16u) & 0xFFFFu,
        w1 & 0xFFFFu,
        (w1 >> 16u) & 0xFFFFu
    );
}

@compute @workgroup_size(16, 16, 1)
fn downsample_u16_4ch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_w = params.dims.z;
    let dst_h = params.dims.w;
    if (gid.x >= dst_w || gid.y >= dst_h) {
        return;
    }

    let src_w = params.dims.x;
    let src_h = params.dims.y;
    let sx0 = gid.x * 2u;
    let sy0 = gid.y * 2u;

    var acc = vec4<u32>(0u);
    var cnt = vec4<u32>(0u);

    for (var dy = 0u; dy < 2u; dy = dy + 1u) {
        let sy = sy0 + dy;
        if (sy < src_h) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let sx = sx0 + dx;
                if (sx < src_w) {
                    let px = unpack_u16_4(sy * src_w + sx);
                    if (px.x > 0u) { acc.x += px.x; cnt.x += 1u; }
                    if (px.y > 0u) { acc.y += px.y; cnt.y += 1u; }
                    if (px.z > 0u) { acc.z += px.z; cnt.z += 1u; }
                    if (px.w > 0u) { acc.w += px.w; cnt.w += 1u; }
                }
            }
        }
    }

    let r0 = select(0u, (acc.x + (cnt.x >> 1u)) / max(cnt.x, 1u), cnt.x > 0u);
    let r1 = select(0u, (acc.y + (cnt.y >> 1u)) / max(cnt.y, 1u), cnt.y > 0u);
    let r2 = select(0u, (acc.z + (cnt.z >> 1u)) / max(cnt.z, 1u), cnt.z > 0u);
    let r3 = select(0u, (acc.w + (cnt.w >> 1u)) / max(cnt.w, 1u), cnt.w > 0u);

    let out_base = (gid.y * dst_w + gid.x) * 2u;
    dst_buf[out_base] = (r0 & 0xFFFFu) | ((r1 & 0xFFFFu) << 16u);
    dst_buf[out_base + 1u] = (r2 & 0xFFFFu) | ((r3 & 0xFFFFu) << 16u);
}

fn unpack_rgba8(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(word & 0xFFu),
        f32((word >> 8u) & 0xFFu),
        f32((word >> 16u) & 0xFFu),
        f32((word >> 24u) & 0xFFu)
    );
}

@compute @workgroup_size(16, 16, 1)
fn downsample_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_w = params.dims.z;
    let dst_h = params.dims.w;
    if (gid.x >= dst_w || gid.y >= dst_h) {
        return;
    }

    let src_w = params.dims.x;
    let src_h = params.dims.y;
    let sx0 = gid.x * 2u;
    let sy0 = gid.y * 2u;

    var rgb_premul = vec3<f32>(0.0);
    var alpha_sum = 0.0;
    var sample_cnt = 0.0;

    for (var dy = 0u; dy < 2u; dy = dy + 1u) {
        let sy = sy0 + dy;
        if (sy < src_h) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let sx = sx0 + dx;
                if (sx < src_w) {
                    let c = unpack_rgba8(src_buf[sy * src_w + sx]);
                    rgb_premul += c.xyz * c.w;
                    alpha_sum += c.w;
                    sample_cnt += 1.0;
                }
            }
        }
    }

    let dst_idx = gid.y * dst_w + gid.x;
    if (alpha_sum <= 0.5 || sample_cnt <= 0.0) {
        dst_buf[dst_idx] = 0u;
        return;
    }

    let rgb = clamp(round(rgb_premul / alpha_sum), vec3<f32>(0.0), vec3<f32>(255.0));
    let a_out = clamp(round(alpha_sum / sample_cnt), 0.0, 255.0);
    dst_buf[dst_idx] = u32(rgb.x) | (u32(rgb.y) << 8u) | (u32(rgb.z) << 16u) | (u32(a_out) << 24u);
}
