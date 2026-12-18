use clap::ValueEnum;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RadiometricMode {
    /// Whole-scene Auto-DOS (0.5% dark-object Rayleigh haze subtraction) + robust percentile stretch + gamma + USM
    AutoDos,
    /// Robust percentile stretch + gamma without dark-object haze floor subtraction
    LinearStretch,
    /// Preserve raw 16-bit DN values without visual stretch (still generates basic quicklook)
    Raw,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandRadiometricStats {
    pub band_index_1based: usize,
    pub valid_pixels: u64,
    pub haze_floor_dn: u16,
    pub low_stretch_dn: u16,
    pub high_stretch_dn: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadiometricModel {
    pub mode: RadiometricMode,
    pub gamma: f32,
    pub saturation_boost: f32,
    pub usm_amount: f32,
    /// RGB band mapping (0-based indices into the 4-band `[B, G, R, NIR]` Gaofen MSS stack)
    pub rgb_band_indices: [usize; 3],
    pub bands: Vec<BandRadiometricStats>,
}

/// Whole-scene 16-bit per-band histogram accumulator (`0` = nodata excluded).
pub struct SceneHistogram {
    band_count: usize,
    bins: Vec<Vec<u64>>,
    totals: Vec<u64>,
}

impl SceneHistogram {
    pub fn new(band_count: usize) -> Self {
        let b = band_count.clamp(1, 4);
        Self {
            band_count: b,
            bins: vec![vec![0u64; 65536]; b],
            totals: vec![0u64; b],
        }
    }

    /// Accumulate a `tile_w * tile_h * 4` band-interleaved `u16` orthorectified tile.
    pub fn accumulate_interleaved4(&mut self, tile_pixels: &[u16]) {
        for px in tile_pixels.as_chunks::<4>().0 {
            if px[0] == 0 && px[1] == 0 && px[2] == 0 && px[3] == 0 {
                continue;
            }
            for (b, &val) in px.iter().enumerate().take(self.band_count) {
                let v = val as usize;
                if v > 0 {
                    self.bins[b][v] += 1;
                    self.totals[b] += 1;
                }
            }
        }
    }

    pub fn build_model(&self, mode: RadiometricMode) -> RadiometricModel {
        // Standard Gaofen 4-band MSS order: Band 1 = Blue, Band 2 = Green, Band 3 = Red, Band 4 = NIR
        // Standard 3-band RGB GeoTIFF order: Band 1 = Red, Band 2 = Green, Band 3 = Blue
        let rgb_band_indices = if self.band_count >= 4 {
            [2, 1, 0]
        } else if self.band_count == 3 {
            [0, 1, 2]
        } else {
            [0, 0, 0]
        };

        let mut bands = Vec::with_capacity(self.band_count);
        for b in 0..self.band_count {
            let total = self.totals[b];
            if total == 0 {
                bands.push(BandRadiometricStats {
                    band_index_1based: b + 1,
                    valid_pixels: 0,
                    haze_floor_dn: 0,
                    low_stretch_dn: 1,
                    high_stretch_dn: 4095,
                });
                continue;
            }

            let p_004 = percentile_bin(&self.bins[b], total, 0.004);
            let p_015 = percentile_bin(&self.bins[b], total, 0.015);
            let p_800 = percentile_bin(&self.bins[b], total, 0.800);
            let p_988 = percentile_bin(&self.bins[b], total, 0.988);

            // Auto-DOS subtracts 88% of the 0.4% dark-object floor (preserving natural dark shadow detail)
            let haze_floor_dn = match mode {
                RadiometricMode::AutoDos => ((p_004 as f64) * 0.88).round() as u16,
                RadiometricMode::LinearStretch | RadiometricMode::Raw => 0,
            };

            let low_stretch_dn = p_015.max(haze_floor_dn.saturating_add(1));
            // Cloud-tail guard: when 10-30% bright clouds push P98.8 > 2.4x above clear-sky P80,
            // anchor clear-sky white point to 2.15 * P80 so land is not crushed into dark tones.
            let raw_high = if mode == RadiometricMode::AutoDos
                && (p_988 as f64) > (p_800 as f64) * 2.4
                && p_800 > low_stretch_dn
            {
                ((p_800 as f64) * 2.15).round().min(p_988 as f64) as u16
            } else {
                p_988
            };
            let high_stretch_dn = raw_high.max(low_stretch_dn.saturating_add(16));

            bands.push(BandRadiometricStats {
                band_index_1based: b + 1,
                valid_pixels: total,
                haze_floor_dn,
                low_stretch_dn,
                high_stretch_dn,
            });
        }

        let (gamma, saturation_boost, usm_amount) = match mode {
            RadiometricMode::AutoDos => (1.22, 1.15, 0.28),
            RadiometricMode::LinearStretch => (1.15, 1.05, 0.15),
            RadiometricMode::Raw => (1.0, 1.0, 0.0),
        };

        RadiometricModel {
            mode,
            gamma,
            saturation_boost,
            usm_amount,
            rgb_band_indices,
            bands,
        }
    }
}

impl RadiometricModel {
    /// Apply optional Auto-DOS dark-object haze floor subtraction directly to a 16-bit analytic tile
    /// in-place while preserving 16-bit radiometric dynamic range (`[1, 65535]`, `0 = nodata`).
    pub fn apply_analytic_dos_inplace(&self, tile_pixels: &mut [u16]) {
        if self.mode != RadiometricMode::AutoDos {
            return;
        }
        let floors: [u16; 4] = [
            self.bands.first().map_or(0, |b| b.haze_floor_dn),
            self.bands.get(1).map_or(0, |b| b.haze_floor_dn),
            self.bands.get(2).map_or(0, |b| b.haze_floor_dn),
            self.bands.get(3).map_or(0, |b| b.haze_floor_dn),
        ];

        tile_pixels.par_chunks_exact_mut(4).for_each(|px| {
            if px[0] == 0 && px[1] == 0 && px[2] == 0 && px[3] == 0 {
                return;
            }
            for b in 0..4 {
                if px[b] > 0 {
                    px[b] = px[b].saturating_sub(floors[b]).max(1);
                }
            }
        });
    }

    /// Render a `tile_w * tile_h * 4` (`u16` `[B, G, R, NIR]`, `already_dos_subtracted`) tile into
    /// an 8-bit perceptual true-color `RGBA` buffer (`tile_w * tile_h * 4` bytes, `A=0` on nodata).
    pub fn render_rgba8_tile(
        &self,
        tile_pixels: &[u16],
        tile_w: usize,
        tile_h: usize,
        already_dos_subtracted: bool,
    ) -> Vec<u8> {
        let [ri, gi, bi] = self.rgb_band_indices;
        let inv_gamma = 1.0 / self.gamma.max(0.1);
        let sat = self.saturation_boost;

        let band_lut = |band_idx: usize| -> [f32; 65536] {
            let mut lut = [0.0_f32; 65536];
            let Some(st) = self.bands.get(band_idx) else {
                return lut;
            };
            let floor = if already_dos_subtracted {
                0.0
            } else {
                st.haze_floor_dn as f32
            };
            let lo = (st.low_stretch_dn as f32 - floor).max(1.0);
            let hi = (st.high_stretch_dn as f32 - floor).max(lo + 1.0);
            let span = hi - lo;

            for (dn, slot) in lut.iter_mut().enumerate().skip(1) {
                let shifted = if already_dos_subtracted {
                    dn as f32
                } else {
                    (dn as f32 - floor).max(0.0)
                };
                let raw_norm = (shifted - lo) / span;
                // Soft highlight shoulder roll-off above 0.85 so bright clouds retain texture without harsh clipping
                let norm = if raw_norm <= 0.0 {
                    0.0
                } else if raw_norm <= 0.85 {
                    raw_norm
                } else {
                    let excess = raw_norm - 0.85;
                    0.85 + 0.15 * (excess / (excess + 0.35))
                };
                let curved = norm.clamp(0.0, 1.0).powf(inv_gamma);
                *slot = curved;
            }
            lut
        };

        let lut_r = band_lut(ri);
        let lut_g = band_lut(gi);
        let lut_b = band_lut(bi);

        let mut rgba = vec![0u8; tile_w * tile_h * 4];
        rgba.par_chunks_exact_mut(4)
            .zip(tile_pixels.par_chunks_exact(4))
            .for_each(|(dst, src)| {
                if src[0] == 0 && src[1] == 0 && src[2] == 0 && src[3] == 0 {
                    return;
                }
                let mut r = lut_r[src[ri] as usize];
                let mut g = lut_g[src[gi] as usize];
                let mut b = lut_b[src[bi] as usize];

                // Luminance-preserving saturation boost
                let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                r = (lum + (r - lum) * sat).clamp(0.0, 1.0);
                g = (lum + (g - lum) * sat).clamp(0.0, 1.0);
                b = (lum + (b - lum) * sat).clamp(0.0, 1.0);

                dst[0] = (r * 255.0).round() as u8;
                dst[1] = (g * 255.0).round() as u8;
                dst[2] = (b * 255.0).round() as u8;
                dst[3] = 255;
            });

        if self.usm_amount > 0.01 && tile_w >= 3 && tile_h >= 3 {
            apply_light_usm_rgba(&mut rgba, tile_w, tile_h, self.usm_amount);
        }

        rgba
    }
}

fn percentile_bin(hist: &[u64], total: u64, q: f64) -> u16 {
    let target = ((total as f64) * q.clamp(0.0, 1.0)).ceil() as u64;
    let mut acc = 0u64;
    for (bin, &cnt) in hist.iter().enumerate().skip(1) {
        acc += cnt;
        if acc >= target {
            return bin as u16;
        }
    }
    65535
}

fn apply_light_usm_rgba(rgba: &mut [u8], w: usize, h: usize, amount: f32) {
    let src = rgba.to_vec();
    rgba.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row_dst)| {
            if y == 0 || y + 1 >= h {
                return;
            }
            for x in 1..(w - 1) {
                let idx = (y * w + x) * 4;
                if src[idx + 3] == 0 {
                    continue;
                }
                let n0 = ((y - 1) * w + x) * 4;
                let n1 = ((y + 1) * w + x) * 4;
                let n2 = (y * w + (x - 1)) * 4;
                let n3 = (y * w + (x + 1)) * 4;
                if src[n0 + 3] == 0 || src[n1 + 3] == 0 || src[n2 + 3] == 0 || src[n3 + 3] == 0 {
                    continue;
                }
                for c in 0..3 {
                    let center = src[idx + c] as f32;
                    let blur = 0.20
                        * (center
                            + src[n0 + c] as f32
                            + src[n1 + c] as f32
                            + src[n2 + c] as f32
                            + src[n3 + c] as f32);
                    let sharp = (center + amount * (center - blur))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    row_dst[x * 4 + c] = sharp;
                }
            }
        });
}
