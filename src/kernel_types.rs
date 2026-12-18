use bytemuck::{Pod, Zeroable};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::dem::DemGrid;
use crate::rpc::RpcModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComputeDevicePreference {
    Auto,
    Gpu,
    Cpu,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CogCompression {
    /// Fast Zstandard compression (LEVEL=3, ~5x faster than DEFLATE with high compression ratio)
    #[default]
    Zstd,
    /// Universal LZW lossless compression
    Lzw,
    /// Legacy DEFLATE (zlib) high-CPU compression
    Deflate,
}

impl CogCompression {
    pub const fn gdal_name(self) -> &'static str {
        match self {
            Self::Zstd => "ZSTD",
            Self::Lzw => "LZW",
            Self::Deflate => "DEFLATE",
        }
    }
}

/// Overview pyramid level buffer generated on GPU (or CPU fallback).
#[derive(Debug, Clone)]
pub struct PyramidLevel<T> {
    pub factor: i32,
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<T>,
}

/// Uniform parameters for `downsample.wgsl` (`[src_w, src_h, dst_w, dst_h]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuDownsampleParams {
    pub dims: [u32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PanSharpenMode {
    /// True covariance-weighted Gram-Schmidt spectral detail injection (4-band NIR-compensated)
    GramSchmidt,
    /// NIR-compensated modulated Brovey ratio pan-sharpening
    Brovey,
    /// Disable pan-sharpening (orthorectify MSS bands only)
    None,
}

impl PanSharpenMode {
    pub const fn shader_code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::GramSchmidt => 1,
            Self::Brovey => 2,
        }
    }
}

/// Fitted linear spectral regression & Gram-Schmidt injection gains connecting 4-band MSS to PAN:
/// `P_syn = intercept + sum_{b=0..3} syn_weights[b] * MSS[b]`
/// For Gram-Schmidt: `MSS_fused[b] = MSS[b] + gs_gains[b] * (PAN_hi - P_syn)`
/// For Brovey:       `MSS_fused[b] = MSS[b] * clamp(PAN_hi / max(P_syn, 1.0), 0.35, 2.6)`
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PanFusionModel {
    pub mode: PanSharpenMode,
    pub intercept: f32,
    pub syn_weights: [f32; 4],
    pub gs_gains: [f32; 4],
}

impl PanFusionModel {
    pub const fn disabled() -> Self {
        Self {
            mode: PanSharpenMode::None,
            intercept: 0.0,
            syn_weights: [0.25, 0.25, 0.25, 0.25],
            gs_gains: [0.0; 4],
        }
    }
}

/// Default target output CRS (`EPSG:4490`, China Geodetic Coordinate System 2000 / CGCS2000).
pub const DEFAULT_TARGET_CRS: &str = "EPSG:4490";

pub fn default_target_crs_string() -> String {
    DEFAULT_TARGET_CRS.to_string()
}

/// Resolve a user-supplied target CRS specification (`EPSG:4490` / `CGCS2000` / `CGCS2000_GK3` /
/// `CGCS2000_GK6` / `EPSG:4326` / `WGS84_UTM` / `EPSG:3857` / `EPSG:<code >`) into a concrete
/// validated EPSG code using the scene center `(center_lon, center_lat)` for auto-zoned projections.
pub fn resolve_target_crs_epsg(
    spec: &str,
    center_lon: f64,
    center_lat: f64,
) -> anyhow::Result<u32> {
    let norm = spec.trim().to_ascii_uppercase();
    let code = match norm.as_str() {
        "" | "CGCS2000" | "CGC2000" | "EPSG:4490" | "4490" => 4490,
        "CGCS2000_GK3" | "CGCS2000_3DEG" | "GK3" => {
            let zone = ((center_lon / 3.0).round() as i32).clamp(25, 45);
            (4534 + (zone - 25)) as u32
        }
        "CGCS2000_GK6" | "CGCS2000_6DEG" | "GK6" => {
            let zone = ((center_lon / 6.0).floor() as i32 + 1).clamp(13, 23);
            (4502 + (zone - 13)) as u32
        }
        "WGS84" | "EPSG:4326" | "4326" => 4326,
        "WGS84_UTM" | "UTM" => {
            let zone = (((center_lon + 180.0) / 6.0).floor() as i32 + 1).clamp(1, 60);
            let base = if center_lat >= 0.0 { 32600 } else { 32700 };
            (base + zone) as u32
        }
        "WEB_MERCATOR" | "EPSG:3857" | "3857" => 3857,
        other => {
            let num_str = other.strip_prefix("EPSG:").unwrap_or(other).trim();
            num_str.parse::<u32>().map_err(|_| {
                anyhow::anyhow!(
                    "unsupported target CRS '{spec}': expected CGCS2000 (EPSG:4490), CGCS2000_GK3, CGCS2000_GK6, EPSG:4326, WGS84_UTM, EPSG:3857, or EPSG:<code >"
                )
            })?
        }
    };
    gdal::spatial_ref::SpatialRef::from_epsg(code)
        .map_err(|e| anyhow::anyhow!("invalid or unknown target EPSG:{code} ('{spec}'): {e}"))?;
    Ok(code)
}

/// Output target orthorectified geographic grid definition (`EPSG:4490` CGCS2000 or `EPSG:4326` WGS84).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OrthoGridSpec {
    /// Top-left corner longitude (west edge of pixel `(0, 0)`)
    pub origin_lon: f64,
    /// Top-left corner latitude (north edge of pixel `(0, 0)`)
    pub origin_lat: f64,
    /// Pixel width in degrees longitude (`> 0`)
    pub pixel_dlon: f64,
    /// Pixel height in degrees latitude (`> 0`, north-up GeoTransform uses `-pixel_dlat`)
    pub pixel_dlat: f64,
    pub width: usize,
    pub height: usize,
    pub band_count: usize,
    pub target_gsd_m: f64,
}

impl OrthoGridSpec {
    pub fn from_bbox_and_gsd(bbox_wgs84: [f64; 4], target_gsd_m: f64, band_count: usize) -> Self {
        let [min_lon, min_lat, max_lon, max_lat] = bbox_wgs84;
        let center_lat_rad = (0.5 * (min_lat + max_lat)).to_radians();
        let meters_per_deg_lat = 111_132.92 - 559.82 * (2.0 * center_lat_rad).cos();
        let meters_per_deg_lon = (111_412.84 * center_lat_rad.cos()).abs().max(1_000.0);

        let pixel_dlat = (target_gsd_m / meters_per_deg_lat).max(1e-8);
        let pixel_dlon = (target_gsd_m / meters_per_deg_lon).max(1e-8);

        let width = (((max_lon - min_lon) / pixel_dlon).ceil() as usize).max(16);
        let height = (((max_lat - min_lat) / pixel_dlat).ceil() as usize).max(16);

        Self {
            origin_lon: min_lon,
            origin_lat: max_lat,
            pixel_dlon,
            pixel_dlat,
            width,
            height,
            band_count: band_count.clamp(1, 4),
            target_gsd_m,
        }
    }

    #[inline]
    pub fn geo_transform(&self) -> [f64; 6] {
        [
            self.origin_lon,
            self.pixel_dlon,
            0.0,
            self.origin_lat,
            0.0,
            -self.pixel_dlat,
        ]
    }

    /// Center `(lon, lat)` of target pixel `(col, row)`.
    #[inline]
    pub fn pixel_center_lon_lat(&self, col: usize, row: usize) -> (f64, f64) {
        let lon = self.origin_lon + (col as f64 + 0.5) * self.pixel_dlon;
        let lat = self.origin_lat - (row as f64 + 0.5) * self.pixel_dlat;
        (lon, lat)
    }
}

/// Cropped source raster window with Halo padding for a single output tile.
/// Pixels are packed row-major, band-interleaved-by-pixel (`[b0, b1, b2, b3]` for MSS, `[p]` for PAN)
/// stored as `u32` (or two `u16` per `u32`) for direct WGSL storage-buffer access.
#[derive(Debug, Clone)]
pub struct SourceWindow {
    pub x0: isize,
    pub y0: isize,
    pub width: usize,
    pub height: usize,
    pub bands: usize,
    /// Length = `width * height * bands`, storing raw 16-bit DN values (`0` = nodata)
    pub pixels: Vec<u16>,
}

/// 16-byte aligned WGSL RPC00B + affine uniform block (`40 * 4 = 160` floats = 640 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuRpcBlock {
    /// `[tile_lon_minus_long_off, tile_lat_minus_lat_off, inv_long_scale, inv_lat_scale]`
    pub norm_lon_lat: [f32; 4],
    /// `[height_off, inv_height_scale, samp_off, samp_scale]`
    pub norm_h_samp: [f32; 4],
    /// `[line_off, line_scale, window_x0, window_y0]`
    pub norm_line_win: [f32; 4],
    /// `[a0, a1, a2, b0]`
    pub affine_a: [f32; 4],
    /// `[b1, b2, window_w, window_h]`
    pub affine_b: [f32; 4],
    pub line_num: [[f32; 4]; 5],
    pub line_den: [[f32; 4]; 5],
    pub samp_num: [[f32; 4]; 5],
    pub samp_den: [[f32; 4]; 5],
}

impl GpuRpcBlock {
    pub fn from_rpc(
        rpc: &RpcModel,
        tile_center0_lon: f64,
        tile_center0_lat: f64,
        win_x0: isize,
        win_y0: isize,
        win_w: usize,
        win_h: usize,
    ) -> Self {
        Self {
            norm_lon_lat: [
                (tile_center0_lon - rpc.long_off) as f32,
                (tile_center0_lat - rpc.lat_off) as f32,
                (1.0 / rpc.long_scale) as f32,
                (1.0 / rpc.lat_scale) as f32,
            ],
            norm_h_samp: [
                rpc.height_off as f32,
                (1.0 / rpc.height_scale) as f32,
                rpc.samp_off as f32,
                rpc.samp_scale as f32,
            ],
            norm_line_win: [
                rpc.line_off as f32,
                rpc.line_scale as f32,
                win_x0 as f32,
                win_y0 as f32,
            ],
            affine_a: [
                rpc.affine.a0 as f32,
                rpc.affine.a1 as f32,
                rpc.affine.a2 as f32,
                rpc.affine.b0 as f32,
            ],
            affine_b: [
                rpc.affine.b1 as f32,
                rpc.affine.b2 as f32,
                win_w as f32,
                win_h as f32,
            ],
            line_num: pack20(&rpc.line_num_coef),
            line_den: pack20(&rpc.line_den_coef),
            samp_num: pack20(&rpc.samp_num_coef),
            samp_den: pack20(&rpc.samp_den_coef),
        }
    }
}

/// Complete per-tile uniform buffer uploaded to `@binding(0)` of `preproc.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuTileUniforms {
    /// `[tile_w, tile_h, mss_bands, pan_mode]`
    pub dims: [u32; 4],
    /// `[pixel_dlon, pixel_dlat, tile_lon_minus_dem_origin, dem_origin_minus_tile_lat]`
    pub geo_step: [f32; 4],
    /// `[inv_dem_dlon, inv_dem_dlat, dem_w, dem_h]`
    pub dem_meta: [f32; 4],
    /// `[fusion_intercept, pad0, pad1, pad2]`
    pub fusion_head: [f32; 4],
    pub syn_weights: [f32; 4],
    pub gs_gains: [f32; 4],
    pub mss_rpc: GpuRpcBlock,
    pub pan_rpc: GpuRpcBlock,
}

impl GpuTileUniforms {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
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
    ) -> Self {
        let (c0_lon, c0_lat) = grid.pixel_center_lon_lat(tile_col0, tile_row0);
        let mss_block = GpuRpcBlock::from_rpc(
            mss_rpc,
            c0_lon,
            c0_lat,
            mss_win.x0,
            mss_win.y0,
            mss_win.width,
            mss_win.height,
        );
        let (pan_mode, pan_block) = if let Some((prpc, pwin)) = pan_rpc_and_win {
            (
                fusion.mode.shader_code(),
                GpuRpcBlock::from_rpc(
                    prpc,
                    c0_lon,
                    c0_lat,
                    pwin.x0,
                    pwin.y0,
                    pwin.width,
                    pwin.height,
                ),
            )
        } else {
            (0, mss_block)
        };

        Self {
            dims: [
                tile_w as u32,
                tile_h as u32,
                grid.band_count as u32,
                pan_mode,
            ],
            geo_step: [
                grid.pixel_dlon as f32,
                grid.pixel_dlat as f32,
                (c0_lon - dem.origin_lon) as f32,
                (dem.origin_lat - c0_lat) as f32,
            ],
            dem_meta: [
                (1.0 / dem.pixel_dlon) as f32,
                (1.0 / dem.pixel_dlat) as f32,
                dem.width as f32,
                dem.height as f32,
            ],
            fusion_head: [fusion.intercept, 0.0, 0.0, 0.0],
            syn_weights: fusion.syn_weights,
            gs_gains: fusion.gs_gains,
            mss_rpc: mss_block,
            pan_rpc: pan_block,
        }
    }
}

fn pack20(src: &[f64; 20]) -> [[f32; 4]; 5] {
    let mut out = [[0.0_f32; 4]; 5];
    for g in 0..5 {
        for k in 0..4 {
            out[g][k] = src[g * 4 + k] as f32;
        }
    }
    out
}
