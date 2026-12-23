use std::path::Path;

use anyhow::{Context, Result, bail};
use gdal::Dataset;
use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cpu_kernel::solve_linear_system;
use crate::dem::DemGrid;
use crate::rpc::{RpcAffineCorrection, RpcModel, geodesic_distance_m};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CoregistrationDiagnostics {
    /// Total spatial survey grid points evaluated across the overlap bbox
    pub survey_grid_points: usize,
    /// Survey points inside valid L1A swath and valid reference raster window
    pub in_swath_valid_points: usize,
    /// In-swath survey points rejected as low-texture water / cloud / flat terrain
    pub low_texture_water_or_flat: usize,
    /// Percentage of valid in-swath area lacking structural edges (`0.0..=100.0`)
    pub low_texture_ratio_pct: f64,
    /// Candidates rejected during ZNCC window sampling (boundary/nodata clip)
    pub patch_nodata_rejected: usize,
    /// Candidates rejected because patch Sobel texture std < threshold
    pub patch_low_texture_rejected: usize,
    /// Candidates rejected because ZNCC peak < `0.26`
    pub low_zncc_rejected: usize,
    /// Candidates rejected because Peak-to-Sidelobe Ratio (PSR) < `2.9`
    pub low_psr_rejected: usize,
    /// Spatial transform model applied: `"affine_6p"`, `"rigid_translation_2p"`, or `"none"`
    pub transform_model: String,
    /// Fraction of scene diagonal spanned by RANSAC inliers (`0.0..=1.0`)
    pub inlier_spatial_span_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoregistrationReport {
    pub reference_raster: String,
    pub match_step_m: f64,
    pub candidates_tested: usize,
    pub matched_tie_points: usize,
    pub ransac_inliers: usize,
    pub rmse_before_px: f64,
    pub rmse_after_px: f64,
    pub rmse_before_m: f64,
    pub rmse_after_m: f64,
    pub mss_affine: RpcAffineCorrection,
    pub pan_affine: Option<RpcAffineCorrection>,
    pub applied: bool,
    #[serde(default)]
    pub skip_reason: Option<String>,
    #[serde(default)]
    pub diagnostics: CoregistrationDiagnostics,
}

#[derive(Debug, Clone, Copy)]
struct GroundTiePoint {
    /// True ground coordinate on the reference orthophoto
    ref_lon: f64,
    ref_lat: f64,
    ref_h: f64,
    /// Ground coordinate where uncalibrated raw RPC found the same feature in L1A
    obs_lon: f64,
    obs_lat: f64,
    obs_h: f64,
    /// Raw MSS RPC coordinates at `(ref_lon, ref_lat, ref_h)`
    mss_s_rpc: f64,
    mss_l_rpc: f64,
    /// Observed MSS pixel coordinates `rpc_raw(obs_lon, obs_lat, obs_h)`
    mss_s_obs: f64,
    mss_l_obs: f64,
    zncc: f64,
}

/// Automatically calibrate `mss_rpc.affine` (and optional `pan_rpc.affine`) against a georeferenced
/// reference orthophoto (`--ref-raster`) using Sobel edge-gradient ZNCC + sub-pixel parabolic peak
/// fitting + RANSAC 6-parameter affine estimation.
pub fn auto_coregister_with_reference(
    ref_path: &Path,
    scene_bbox_wgs84: [f64; 4],
    mss_ds: &Dataset,
    mss_rpc: &mut RpcModel,
    mss_gsd_m: f64,
    mut pan_rpc: Option<&mut RpcModel>,
    dem: &DemGrid,
) -> Result<CoregistrationReport> {
    let ref_sampler = ReferenceLuminanceSampler::open(ref_path, scene_bbox_wgs84)?;
    let l1a_sampler = L1aLuminanceCache::load(mss_ds)?;

    // Match at a comfortable resolution (~max(mss_gsd, ref_gsd, 3.0m)) so ±26 px search covers ±80-100m
    let match_step_m = mss_gsd_m.max(ref_sampler.approx_gsd_m).max(2.8);
    let center_lat = 0.5 * (scene_bbox_wgs84[1] + scene_bbox_wgs84[3]);
    let meters_per_deg_lat = 111_132.92;
    let meters_per_deg_lon = (111_412.84 * center_lat.to_radians().cos())
        .abs()
        .max(1_000.0);
    let step_dlon = match_step_m / meters_per_deg_lon;
    let step_dlat = match_step_m / meters_per_deg_lat;

    // Intersect scene bbox and reference bbox
    let ov_min_lon = scene_bbox_wgs84[0].max(ref_sampler.bbox_wgs84[0]);
    let ov_min_lat = scene_bbox_wgs84[1].max(ref_sampler.bbox_wgs84[1]);
    let ov_max_lon = scene_bbox_wgs84[2].min(ref_sampler.bbox_wgs84[2]);
    let ov_max_lat = scene_bbox_wgs84[3].min(ref_sampler.bbox_wgs84[3]);

    if ov_max_lon <= ov_min_lon || ov_max_lat <= ov_min_lat {
        bail!(
            "reference raster {} does not overlap scene WGS84 bbox {:?}",
            ref_path.display(),
            scene_bbox_wgs84
        );
    }

    let ov_span_lon = ov_max_lon - ov_min_lon;
    let ov_span_lat = ov_max_lat - ov_min_lat;
    let max_pixels_across = (ov_span_lon / step_dlon).min(ov_span_lat / step_dlat);

    let (tpl_size, search_m, max_rad): (usize, f64, isize) = if max_pixels_across < 400.0 {
        (28, 85.0, 28)
    } else if match_step_m >= 6.0 {
        // Medium-resolution MSS (~8m GF1/GF6): compact 36px (280m) patch avoids straddling coastal clouds/shorelines while searching ±135m
        (36, 135.0, 26)
    } else {
        (44, 110.0, 32)
    };
    let search_rad: isize = ((search_m / match_step_m).ceil() as isize).clamp(14, max_rad);

    // Inset candidate centers by patch half-extent so search windows stay inside valid overlap
    let half_ext_px = (tpl_size as f64 * 0.5) + (search_rad as f64) + 2.0;
    let pad_lon = (half_ext_px * step_dlon).min(ov_span_lon * 0.25);
    let pad_lat = (half_ext_px * step_dlat).min(ov_span_lat * 0.25);
    let inner_min_lon = ov_min_lon + pad_lon;
    let inner_max_lon = ov_max_lon - pad_lon;
    let inner_min_lat = ov_min_lat + pad_lat;
    let inner_max_lat = ov_max_lat - pad_lat;

    let raw_mss_rpc = mss_rpc.clone();

    // Stage A: Dense 24x24 texture-guided spatial survey so partial-land / coastal / island scenes
    // concentrate tie-point matching onto structured land features rather than wasting 85%+ of points in open sea
    let survey_n: usize = 24;
    let macro_bins: usize = 6;
    let mut survey_coords = Vec::with_capacity(survey_n * survey_n);
    for sy in 0..survey_n {
        let fy = (sy as f64 + 0.5) / survey_n as f64;
        let lat = inner_max_lat - fy * (inner_max_lat - inner_min_lat);
        let by = (sy * macro_bins / survey_n).min(macro_bins - 1);
        for sx in 0..survey_n {
            let fx = (sx as f64 + 0.5) / survey_n as f64;
            let lon = inner_min_lon + fx * (inner_max_lon - inner_min_lon);
            let bx = (sx * macro_bins / survey_n).min(macro_bins - 1);
            survey_coords.push((by * macro_bins + bx, lon, lat));
        }
    }

    let survey_results: Vec<(usize, f64, f64, SurveyPointKind)> = survey_coords
        .par_iter()
        .map(|&(bucket, lon, lat)| {
            let kind = probe_survey_texture(
                lon,
                lat,
                step_dlon,
                step_dlat,
                &ref_sampler,
                &l1a_sampler,
                &raw_mss_rpc,
                dem,
            );
            (bucket, lon, lat, kind)
        })
        .collect();

    let survey_grid_points = survey_results.len();
    let mut in_swath_valid_points = 0usize;
    let mut low_texture_water_or_flat = 0usize;
    let mut buckets: Vec<Vec<(f32, f64, f64)>> = vec![Vec::new(); macro_bins * macro_bins];

    for (bucket, lon, lat, kind) in survey_results {
        match kind {
            SurveyPointKind::OutOfSwathOrNodata => {}
            SurveyPointKind::LowTexture => {
                in_swath_valid_points += 1;
                low_texture_water_or_flat += 1;
            }
            SurveyPointKind::Structured(edge_score) => {
                in_swath_valid_points += 1;
                buckets[bucket].push((edge_score, lon, lat));
            }
        }
    }

    for b in &mut buckets {
        b.sort_by(|a, c| c.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    }

    let low_texture_ratio_pct = if in_swath_valid_points > 0 {
        ((low_texture_water_or_flat as f64 / in_swath_valid_points as f64) * 1000.0).round() / 10.0
    } else {
        100.0
    };

    // Round-robin select up to 120 spatially distributed high-texture candidates across all non-empty macro-zones
    let max_candidates = 120usize;
    let mut candidates: Vec<(f64, f64)> = Vec::with_capacity(max_candidates);
    let mut depth = 0usize;
    loop {
        let mut added_in_round = false;
        for b in &buckets {
            if let Some(&(_, lon, lat)) = b.get(depth) {
                candidates.push((lon, lat));
                added_in_round = true;
                if candidates.len() >= max_candidates {
                    break;
                }
            }
        }
        if !added_in_round || candidates.len() >= max_candidates {
            break;
        }
        depth += 1;
    }

    let outcomes: Vec<PatchMatchOutcome> = candidates
        .par_iter()
        .map(|&(lon0, lat0)| {
            match_single_patch(
                lon0,
                lat0,
                step_dlon,
                step_dlat,
                tpl_size,
                search_rad,
                &ref_sampler,
                &l1a_sampler,
                &raw_mss_rpc,
                dem,
            )
        })
        .collect();

    let mut tie_points = Vec::new();
    let mut patch_nodata_rejected = 0usize;
    let mut patch_low_texture_rejected = 0usize;
    let mut low_zncc_rejected = 0usize;
    let mut low_psr_rejected = 0usize;
    for out in outcomes {
        match out {
            PatchMatchOutcome::Matched(tp) => tie_points.push(tp),
            PatchMatchOutcome::Nodata => patch_nodata_rejected += 1,
            PatchMatchOutcome::LowTexture => patch_low_texture_rejected += 1,
            PatchMatchOutcome::LowZncc => low_zncc_rejected += 1,
            PatchMatchOutcome::LowPsr => low_psr_rejected += 1,
        }
    }

    let candidates_tested = candidates.len();
    let matched_tie_points = tie_points.len();

    let ref_name = ref_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string();

    let mut diag = CoregistrationDiagnostics {
        survey_grid_points,
        in_swath_valid_points,
        low_texture_water_or_flat,
        low_texture_ratio_pct,
        patch_nodata_rejected,
        patch_low_texture_rejected,
        low_zncc_rejected,
        low_psr_rejected,
        transform_model: "none".to_string(),
        inlier_spatial_span_ratio: 0.0,
    };

    if matched_tie_points < 4 {
        let reason = explain_coregistration_skip(&diag, candidates_tested, matched_tie_points, 0);
        return Ok(CoregistrationReport {
            reference_raster: ref_name,
            match_step_m,
            candidates_tested,
            matched_tie_points,
            ransac_inliers: 0,
            rmse_before_px: 0.0,
            rmse_after_px: 0.0,
            rmse_before_m: 0.0,
            rmse_after_m: 0.0,
            mss_affine: mss_rpc.affine,
            pan_affine: pan_rpc.as_ref().map(|p| p.affine),
            applied: false,
            skip_reason: Some(reason),
            diagnostics: diag,
        });
    }

    let (mut fitted_mss_affine, inlier_indices) = ransac_fit_rpc_affine(
        &tie_points,
        2.5 * (match_step_m / mss_gsd_m.max(0.2)).max(1.0),
    );

    if inlier_indices.len() < 4 {
        let reason = explain_coregistration_skip(
            &diag,
            candidates_tested,
            matched_tie_points,
            inlier_indices.len(),
        );
        return Ok(CoregistrationReport {
            reference_raster: ref_name,
            match_step_m,
            candidates_tested,
            matched_tie_points,
            ransac_inliers: inlier_indices.len(),
            rmse_before_px: 0.0,
            rmse_after_px: 0.0,
            rmse_before_m: 0.0,
            rmse_after_m: 0.0,
            mss_affine: mss_rpc.affine,
            pan_affine: pan_rpc.as_ref().map(|p| p.affine),
            applied: false,
            skip_reason: Some(reason),
            diagnostics: diag,
        });
    }

    // Measure spatial distribution of RANSAC inliers across the L1A swath:
    // if control points are concentrated on a local coastline/island (< 42% of scene diagonal or < 8 inliers),
    // enforce a 2-parameter rigid RPC translation (`Δs, Δl`) so far-field ocean/cloud areas never suffer lever-arm shear.
    let (mut min_s, mut max_s) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_l, mut max_l) = (f64::INFINITY, f64::NEG_INFINITY);
    for &idx in &inlier_indices {
        let tp = &tie_points[idx];
        min_s = min_s.min(tp.mss_s_rpc);
        max_s = max_s.max(tp.mss_s_rpc);
        min_l = min_l.min(tp.mss_l_rpc);
        max_l = max_l.max(tp.mss_l_rpc);
    }
    let norm_span_s = ((max_s - min_s) / (l1a_sampler.width.max(1) as f64)).clamp(0.0, 1.0);
    let norm_span_l = ((max_l - min_l) / (l1a_sampler.height.max(1) as f64)).clamp(0.0, 1.0);
    let diag_span_ratio =
        (norm_span_s.hypot(norm_span_l) / std::f64::consts::SQRT_2).clamp(0.0, 1.0);
    let area_span_ratio = norm_span_s * norm_span_l;
    diag.inlier_spatial_span_ratio = (diag_span_ratio * 1000.0).round() / 1000.0;

    let use_full_affine =
        inlier_indices.len() >= 8 && diag_span_ratio >= 0.42 && area_span_ratio >= 0.10;
    if use_full_affine {
        diag.transform_model = "affine_6p".to_string();
    } else {
        let n_in = inlier_indices.len() as f64;
        let mean_ds = inlier_indices
            .iter()
            .map(|&i| tie_points[i].mss_s_obs - tie_points[i].mss_s_rpc)
            .sum::<f64>()
            / n_in;
        let mean_dl = inlier_indices
            .iter()
            .map(|&i| tie_points[i].mss_l_obs - tie_points[i].mss_l_rpc)
            .sum::<f64>()
            / n_in;
        fitted_mss_affine = RpcAffineCorrection {
            a0: mean_ds,
            a1: 1.0,
            a2: 0.0,
            b0: mean_dl,
            b1: 0.0,
            b2: 1.0,
        };
        diag.transform_model = "rigid_translation_2p".to_string();
    }

    // Compute RMSE before and after calibration across RANSAC inliers
    let mut sq_px_before = 0.0;
    let mut sq_px_after = 0.0;
    let mut sq_m_before = 0.0;

    for &idx in &inlier_indices {
        let tp = &tie_points[idx];
        let ds_before = tp.mss_s_obs - tp.mss_s_rpc;
        let dl_before = tp.mss_l_obs - tp.mss_l_rpc;
        sq_px_before += ds_before * ds_before + dl_before * dl_before;

        let (s_cal, l_cal) = fitted_mss_affine.apply(tp.mss_s_rpc, tp.mss_l_rpc);
        let ds_after = tp.mss_s_obs - s_cal;
        let dl_after = tp.mss_l_obs - l_cal;
        sq_px_after += ds_after * ds_after + dl_after * dl_after;

        let d_m = geodesic_distance_m(tp.ref_lon, tp.ref_lat, tp.obs_lon, tp.obs_lat);
        sq_m_before += d_m * d_m;
    }

    let n_in = inlier_indices.len() as f64;
    let rmse_before_px = (sq_px_before / n_in).sqrt();
    let rmse_after_px = (sq_px_after / n_in).sqrt();
    let rmse_before_m = (sq_m_before / n_in).sqrt();
    let rmse_after_m = rmse_after_px * mss_gsd_m;

    mss_rpc.affine = fitted_mss_affine;

    // Fit companion PAN RPC affine directly from the same physical ground inlier pairs
    let fitted_pan_affine = if let Some(ref mut prpc) = pan_rpc {
        let pan_pairs: Vec<([f64; 2], [f64; 2])> = inlier_indices
            .iter()
            .map(|&idx| {
                let tp = &tie_points[idx];
                let (ps_rpc, pl_rpc) = prpc.ground_to_image_raw(tp.ref_lon, tp.ref_lat, tp.ref_h);
                let (ps_obs, pl_obs) = prpc.ground_to_image_raw(tp.obs_lon, tp.obs_lat, tp.obs_h);
                ([ps_rpc, pl_rpc], [ps_obs, pl_obs])
            })
            .collect();
        let p_aff = if use_full_affine
            && pan_pairs.len() >= 8
            && let Some(aff) = fit_least_squares_affine(&pan_pairs)
            && (aff.a1 - 1.0).abs() <= 0.015
            && (aff.b2 - 1.0).abs() <= 0.015
            && aff.a2.abs() <= 0.015
            && aff.b1.abs() <= 0.015
        {
            aff
        } else {
            let mean_ds =
                pan_pairs.iter().map(|(r, o)| o[0] - r[0]).sum::<f64>() / pan_pairs.len() as f64;
            let mean_dl =
                pan_pairs.iter().map(|(r, o)| o[1] - r[1]).sum::<f64>() / pan_pairs.len() as f64;
            RpcAffineCorrection {
                a0: mean_ds,
                a1: 1.0,
                a2: 0.0,
                b0: mean_dl,
                b1: 0.0,
                b2: 1.0,
            }
        };
        prpc.affine = p_aff;
        Some(p_aff)
    } else {
        None
    };

    Ok(CoregistrationReport {
        reference_raster: ref_name,
        match_step_m,
        candidates_tested,
        matched_tie_points,
        ransac_inliers: inlier_indices.len(),
        rmse_before_px,
        rmse_after_px,
        rmse_before_m,
        rmse_after_m,
        mss_affine: fitted_mss_affine,
        pan_affine: fitted_pan_affine,
        applied: true,
        skip_reason: None,
        diagnostics: diag,
    })
}

enum SurveyPointKind {
    OutOfSwathOrNodata,
    LowTexture,
    Structured(f32),
}

#[allow(clippy::too_many_arguments)]
fn probe_survey_texture(
    lon0: f64,
    lat0: f64,
    step_dlon: f64,
    step_dlat: f64,
    ref_sampler: &ReferenceLuminanceSampler,
    l1a_sampler: &L1aLuminanceCache,
    raw_rpc: &RpcModel,
    dem: &DemGrid,
) -> SurveyPointKind {
    const N: usize = 15;
    const HALF: isize = (N as isize) / 2;
    let mut ref_buf = [0.0_f32; N * N];
    let mut l1a_buf = [0.0_f32; N * N];

    for r in 0..N {
        let dy = r as isize - HALF;
        let lat = lat0 - (dy as f64) * step_dlat * 1.5;
        for c in 0..N {
            let dx = c as isize - HALF;
            let lon = lon0 + (dx as f64) * step_dlon * 1.5;
            let Some(rv) = ref_sampler.sample_wgs84(lon, lat) else {
                return SurveyPointKind::OutOfSwathOrNodata;
            };
            let h = dem.sample_height(lon, lat);
            let (s, l) = raw_rpc.ground_to_image_raw(lon, lat, h);
            let Some(lv) = l1a_sampler.sample_bilinear(s, l) else {
                return SurveyPointKind::OutOfSwathOrNodata;
            };
            ref_buf[r * N + c] = rv;
            l1a_buf[r * N + c] = lv;
        }
    }

    let ref_mean_dn = ref_buf.iter().map(|&v| v as f64).sum::<f64>() / (N * N) as f64;
    let l1a_mean_dn = l1a_buf.iter().map(|&v| v as f64).sum::<f64>() / (N * N) as f64;

    let ref_grad = sobel_magnitude(&ref_buf, N, N);
    let l1a_grad = sobel_magnitude(&l1a_buf, N, N);
    let m = ref_grad.len() as f64;
    let mean_r = ref_grad.iter().map(|&v| v as f64).sum::<f64>() / m;
    let var_r = ref_grad
        .iter()
        .map(|&v| (v as f64 - mean_r).powi(2))
        .sum::<f64>()
        / m;
    let std_r = var_r.sqrt();

    let mean_l = l1a_grad.iter().map(|&v| v as f64).sum::<f64>() / m;
    let var_l = l1a_grad
        .iter()
        .map(|&v| (v as f64 - mean_l).powi(2))
        .sum::<f64>()
        / m;
    let std_l = var_l.sqrt();

    // Scale-invariant relative Sobel contrast (`std_grad / mean_dn`):
    // - Open sea, JPEG basemap sea tiles, detector striping & smooth cloud tops have relative Sobel std < 0.11;
    // - True land structures (roads, coastlines, breakwaters, field boundaries, buildings) have relative Sobel std ~ 0.18..1.20.
    let rel_std_r = std_r / ref_mean_dn.max(20.0);
    let rel_std_l = std_l / l1a_mean_dn.max(40.0);

    if std_r < 5.5 || rel_std_r < 0.11 || rel_std_l < 0.10 {
        SurveyPointKind::LowTexture
    } else {
        SurveyPointKind::Structured((rel_std_r * rel_std_l).sqrt() as f32)
    }
}

fn explain_coregistration_skip(
    diag: &CoregistrationDiagnostics,
    candidates_tested: usize,
    matched_tie_points: usize,
    ransac_inliers: usize,
) -> String {
    if diag.in_swath_valid_points == 0 {
        return "基准参考影像与本景有效成像幅宽无实际像素重叠（全部采样点均位于有效像素区外或基准底图无值区），已保持星载原始 RPC 定位。".to_string();
    }
    if diag.low_texture_ratio_pct >= 65.0 && ransac_inliers < 4 {
        return format!(
            "景内有效幅宽约 {:.1}% 为大面积海域水体、云盖或低纹理平坦区（全域预筛 {} 个有效点中仅 {} 个具备地物边缘结构，提取匹配点 {} 个、RANSAC 一致内点 {} 个，低于安全启用阈值 4 个），为防止局部弱约束引发整景几何畸变，已自动保护性保持星载原始 RPC + DEM 正射定位。",
            diag.low_texture_ratio_pct,
            diag.in_swath_valid_points,
            diag.in_swath_valid_points
                .saturating_sub(diag.low_texture_water_or_flat),
            matched_tie_points,
            ransac_inliers,
        );
    }
    if matched_tie_points < 4 {
        return format!(
            "在 {} 个高纹理候选点中仅匹配到 {} 个显著同名点（ZNCC 相关性不足剔除 {} 点、重复纹理主旁瓣比不足剔除 {} 点，可能受云雾阴影遮挡、大幅季节性地物变化或原始 RPC 初始偏差超出搜索半径影响），未达最低 4 点阈值，已保持星载原始 RPC 定位。",
            candidates_tested, matched_tie_points, diag.low_zncc_rejected, diag.low_psr_rejected,
        );
    }
    format!(
        "虽匹配到 {} 个候选同名点，但经 RANSAC 刚性几何一致性检验后仅保留 {} 个一致内点（低于最低安全阈值 4 个，局部云影或动态地物导致残差方向发散），已拒绝施加不可靠偏移并保持星载原始 RPC 定位。",
        matched_tie_points, ransac_inliers
    )
}

enum PatchMatchOutcome {
    Matched(GroundTiePoint),
    Nodata,
    LowTexture,
    LowZncc,
    LowPsr,
}

#[allow(clippy::too_many_arguments)]
fn match_single_patch(
    lon0: f64,
    lat0: f64,
    step_dlon: f64,
    step_dlat: f64,
    tpl_size: usize,
    search_rad: isize,
    ref_sampler: &ReferenceLuminanceSampler,
    l1a_sampler: &L1aLuminanceCache,
    raw_rpc: &RpcModel,
    dem: &DemGrid,
) -> PatchMatchOutcome {
    // Raw template needs a 1-px border for 3x3 Sobel gradient
    let tpl_raw_n = tpl_size + 2;
    let half_tpl = (tpl_raw_n as isize) / 2;

    let mut ref_raw = vec![0.0_f32; tpl_raw_n * tpl_raw_n];
    for r in 0..tpl_raw_n {
        let dy = r as isize - half_tpl;
        let lat = lat0 - (dy as f64) * step_dlat;
        for c in 0..tpl_raw_n {
            let dx = c as isize - half_tpl;
            let lon = lon0 + (dx as f64) * step_dlon;
            let Some(v) = ref_sampler.sample_wgs84(lon, lat) else {
                return PatchMatchOutcome::Nodata;
            };
            ref_raw[r * tpl_raw_n + c] = v;
        }
    }

    let search_n = tpl_size + (2 * search_rad as usize);
    let search_raw_n = search_n + 2;
    let half_search = (search_raw_n as isize) / 2;

    let mut l1a_raw = vec![0.0_f32; search_raw_n * search_raw_n];
    for r in 0..search_raw_n {
        let dy = r as isize - half_search;
        let lat = lat0 - (dy as f64) * step_dlat;
        for c in 0..search_raw_n {
            let dx = c as isize - half_search;
            let lon = lon0 + (dx as f64) * step_dlon;
            let h = dem.sample_height(lon, lat);
            let (s, l) = raw_rpc.ground_to_image_raw(lon, lat, h);
            let Some(v) = l1a_sampler.sample_bilinear(s, l) else {
                return PatchMatchOutcome::Nodata;
            };
            l1a_raw[r * search_raw_n + c] = v;
        }
    }

    let tpl_grad = sobel_magnitude(&ref_raw, tpl_raw_n, tpl_raw_n); // tpl_size x tpl_size
    let srch_grad = sobel_magnitude(&l1a_raw, search_raw_n, search_raw_n); // search_n x search_n

    // Normalize zero-mean template gradient
    let n_tpl = (tpl_size * tpl_size) as f64;
    let mean_t = tpl_grad.iter().map(|&v| v as f64).sum::<f64>() / n_tpl;
    let mut tpl_zm = Vec::with_capacity(tpl_grad.len());
    let mut var_t = 0.0_f64;
    for &v in &tpl_grad {
        let d = v as f64 - mean_t;
        var_t += d * d;
        tpl_zm.push(d);
    }
    // Reject flat/cloud/water patches lacking structural edges
    if (var_t / n_tpl).sqrt() < 1.4 {
        return PatchMatchOutcome::LowTexture;
    }
    let norm_t = var_t.sqrt();

    let span = (2 * search_rad + 1) as usize;
    let mut zncc_map = vec![-1.0_f64; span * span];
    let mut best_score = -1.0_f64;
    let mut best_ou = 0usize;
    let mut best_ov = 0usize;

    for ov in 0..span {
        for ou in 0..span {
            let mut sum_s = 0.0_f64;
            let mut sum_ss = 0.0_f64;
            let mut dot_ts = 0.0_f64;
            for tr in 0..tpl_size {
                let s_row = (ov + tr) * search_n + ou;
                let t_row = tr * tpl_size;
                for tc in 0..tpl_size {
                    let sv = srch_grad[s_row + tc] as f64;
                    sum_s += sv;
                    sum_ss += sv * sv;
                    dot_ts += tpl_zm[t_row + tc] * sv;
                }
            }
            let var_s = (sum_ss - (sum_s * sum_s) / n_tpl).max(0.0);
            if var_s < 1e-6 {
                continue;
            }
            let score = dot_ts / (norm_t * var_s.sqrt());
            zncc_map[ov * span + ou] = score;
            if score > best_score {
                best_score = score;
                best_ou = ou;
                best_ov = ov;
            }
        }
    }

    if best_score < 0.26 {
        return PatchMatchOutcome::LowZncc;
    }

    // Peak-to-Sidelobe Ratio (PSR) check outside 5x5 neighborhood around peak
    let mut side_sum = 0.0;
    let mut side_sq = 0.0;
    let mut side_cnt = 0usize;
    for ov in 0..span {
        for ou in 0..span {
            if ov.abs_diff(best_ov) <= 2 && ou.abs_diff(best_ou) <= 2 {
                continue;
            }
            let s = zncc_map[ov * span + ou];
            if s > -0.99 {
                side_sum += s;
                side_sq += s * s;
                side_cnt += 1;
            }
        }
    }
    if side_cnt > 10 {
        let side_mean = side_sum / side_cnt as f64;
        let side_std = ((side_sq / side_cnt as f64) - side_mean * side_mean)
            .max(1e-8)
            .sqrt();
        let psr = (best_score - side_mean) / side_std;
        if psr < 2.9 {
            return PatchMatchOutcome::LowPsr;
        }
    }

    // Sub-pixel 1D parabolic peak refinement along X and Y (when peak is strictly interior)
    let mut sub_dx = 0.0_f64;
    let mut sub_dy = 0.0_f64;
    if best_ou > 0 && best_ou + 1 < span {
        let left = zncc_map[best_ov * span + (best_ou - 1)];
        let mid = best_score;
        let right = zncc_map[best_ov * span + (best_ou + 1)];
        let denom = 2.0 * (left - 2.0 * mid + right);
        if denom.abs() > 1e-9 {
            sub_dx = ((left - right) / denom).clamp(-0.5, 0.5);
        }
    }
    if best_ov > 0 && best_ov + 1 < span {
        let up = zncc_map[(best_ov - 1) * span + best_ou];
        let mid = best_score;
        let down = zncc_map[(best_ov + 1) * span + best_ou];
        let denom = 2.0 * (up - 2.0 * mid + down);
        if denom.abs() > 1e-9 {
            sub_dy = ((up - down) / denom).clamp(-0.5, 0.5);
        }
    }

    let shift_x = (best_ou as isize - search_rad) as f64 + sub_dx;
    let shift_y = (best_ov as isize - search_rad) as f64 + sub_dy;

    let obs_lon = lon0 + shift_x * step_dlon;
    let obs_lat = lat0 - shift_y * step_dlat;
    let ref_h = dem.sample_height(lon0, lat0);
    let obs_h = dem.sample_height(obs_lon, obs_lat);

    let (mss_s_rpc, mss_l_rpc) = raw_rpc.ground_to_image_raw(lon0, lat0, ref_h);
    let (mss_s_obs, mss_l_obs) = raw_rpc.ground_to_image_raw(obs_lon, obs_lat, obs_h);

    PatchMatchOutcome::Matched(GroundTiePoint {
        ref_lon: lon0,
        ref_lat: lat0,
        ref_h,
        obs_lon,
        obs_lat,
        obs_h,
        mss_s_rpc,
        mss_l_rpc,
        mss_s_obs,
        mss_l_obs,
        zncc: best_score,
    })
}

///Compute 3x3 Sobel gradient magnitude on `(w) x (h)` raw patch, returning `(w-2) x (h-2)`.
fn sobel_magnitude(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let ow = w - 2;
    let oh = h - 2;
    let mut out = vec![0.0_f32; ow * oh];
    for r in 0..oh {
        let r0 = r * w;
        let r1 = (r + 1) * w;
        let r2 = (r + 2) * w;
        for c in 0..ow {
            let tl = src[r0 + c];
            let tc = src[r0 + c + 1];
            let tr = src[r0 + c + 2];
            let ml = src[r1 + c];
            let mr = src[r1 + c + 2];
            let bl = src[r2 + c];
            let bc = src[r2 + c + 1];
            let br = src[r2 + c + 2];

            let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
            let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
            out[r * ow + c] = (gx * gx + gy * gy).sqrt();
        }
    }
    out
}

/// Deterministic RANSAC fitting `RpcAffineCorrection` from candidate tie points.
fn ransac_fit_rpc_affine(
    pts: &[GroundTiePoint],
    inlier_thresh_px: f64,
) -> (RpcAffineCorrection, Vec<usize>) {
    let n = pts.len();
    let thresh_sq = inlier_thresh_px * inlier_thresh_px;

    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_score = -1.0_f64;

    // Deterministic LCG PRNG so calibration is 100% reproducible across runs/machines
    let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_idx = |limit: usize| -> usize {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((rng_state >> 32) as usize) % limit
    };

    let trials = if n >= 6 { 450 } else { 64 };
    for _ in 0..trials {
        let model = if n >= 6 {
            let i0 = next_idx(n);
            let mut i1 = next_idx(n);
            while i1 == i0 {
                i1 = next_idx(n);
            }
            let mut i2 = next_idx(n);
            while i2 == i0 || i2 == i1 {
                i2 = next_idx(n);
            }
            let sample = [
                (
                    [pts[i0].mss_s_rpc, pts[i0].mss_l_rpc],
                    [pts[i0].mss_s_obs, pts[i0].mss_l_obs],
                ),
                (
                    [pts[i1].mss_s_rpc, pts[i1].mss_l_rpc],
                    [pts[i1].mss_s_obs, pts[i1].mss_l_obs],
                ),
                (
                    [pts[i2].mss_s_rpc, pts[i2].mss_l_rpc],
                    [pts[i2].mss_s_obs, pts[i2].mss_l_obs],
                ),
            ];
            fit_least_squares_affine(&sample)
        } else {
            let i0 = next_idx(n);
            Some(RpcAffineCorrection {
                a0: pts[i0].mss_s_obs - pts[i0].mss_s_rpc,
                a1: 1.0,
                a2: 0.0,
                b0: pts[i0].mss_l_obs - pts[i0].mss_l_rpc,
                b1: 0.0,
                b2: 1.0,
            })
        };

        let Some(aff) = model else {
            continue;
        };
        // Sanity check linear terms: orbital RPC error is nearly rigid (scale within ±3%, shear within ±3%)
        if (aff.a1 - 1.0).abs() > 0.03
            || (aff.b2 - 1.0).abs() > 0.03
            || aff.a2.abs() > 0.03
            || aff.b1.abs() > 0.03
        {
            continue;
        }

        let mut inliers = Vec::new();
        let mut score = 0.0;
        for (idx, tp) in pts.iter().enumerate() {
            let (ps, pl) = aff.apply(tp.mss_s_rpc, tp.mss_l_rpc);
            let err_sq = (tp.mss_s_obs - ps).powi(2) + (tp.mss_l_obs - pl).powi(2);
            if err_sq <= thresh_sq {
                inliers.push(idx);
                score += tp.zncc * (1.0 - err_sq / thresh_sq);
            }
        }

        if inliers.len() > best_inliers.len()
            || (inliers.len() == best_inliers.len() && score > best_score)
        {
            best_inliers = inliers;
            best_score = score;
        }
    }

    if best_inliers.len() >= 6 {
        let pairs: Vec<([f64; 2], [f64; 2])> = best_inliers
            .iter()
            .map(|&i| {
                (
                    [pts[i].mss_s_rpc, pts[i].mss_l_rpc],
                    [pts[i].mss_s_obs, pts[i].mss_l_obs],
                )
            })
            .collect();
        if let Some(refined) = fit_least_squares_affine(&pairs) {
            return (refined, best_inliers);
        }
    }

    if !best_inliers.is_empty() {
        let mean_ds = best_inliers
            .iter()
            .map(|&i| pts[i].mss_s_obs - pts[i].mss_s_rpc)
            .sum::<f64>()
            / best_inliers.len() as f64;
        let mean_dl = best_inliers
            .iter()
            .map(|&i| pts[i].mss_l_obs - pts[i].mss_l_rpc)
            .sum::<f64>()
            / best_inliers.len() as f64;
        return (
            RpcAffineCorrection {
                a0: mean_ds,
                a1: 1.0,
                a2: 0.0,
                b0: mean_dl,
                b1: 0.0,
                b2: 1.0,
            },
            best_inliers,
        );
    }

    (RpcAffineCorrection::identity(), Vec::new())
}

fn fit_least_squares_affine(pairs: &[([f64; 2], [f64; 2])]) -> Option<RpcAffineCorrection> {
    if pairs.len() < 3 {
        return None;
    }
    let mut ata = [0.0_f64; 9];
    let mut atb_s = [0.0_f64; 3];
    let mut atb_l = [0.0_f64; 3];

    for &(src, obs) in pairs {
        let row = [1.0, src[0], src[1]];
        for i in 0..3 {
            atb_s[i] += row[i] * obs[0];
            atb_l[i] += row[i] * obs[1];
            for j in 0..3 {
                ata[i * 3 + j] += row[i] * row[j];
            }
        }
    }
    let sol_s = solve_linear_system(&ata, &atb_s, 3)?;
    let sol_l = solve_linear_system(&ata, &atb_l, 3)?;

    Some(RpcAffineCorrection {
        a0: sol_s[0],
        a1: sol_s[1],
        a2: sol_s[2],
        b0: sol_l[0],
        b1: sol_l[1],
        b2: sol_l[2],
    })
}

/// Thread-safe in-memory luminance subset of the L1A MSS raster (averaging RGB bands) for fast parallel tie-point extraction.
struct L1aLuminanceCache {
    width: usize,
    height: usize,
    lum: Vec<f32>,
}

impl L1aLuminanceCache {
    fn load(ds: &Dataset) -> Result<Self> {
        let (width, height) = ds.raster_size();
        let bands = ds.raster_count().min(3);
        let mut lum = vec![0.0_f32; width * height];
        let scale = 1.0 / (bands as f32);

        for b in 1..=bands {
            let rb = ds.rasterband(b)?;
            let buf = rb.read_as::<u16>((0, 0), (width, height), (width, height), None)?;
            for (dst, &v) in lum.iter_mut().zip(buf.data().iter()) {
                *dst += (v as f32) * scale;
            }
        }
        Ok(Self { width, height, lum })
    }

    #[inline]
    fn sample_bilinear(&self, sample: f64, line: f64) -> Option<f32> {
        if sample < 0.0
            || line < 0.0
            || sample > (self.width - 1) as f64
            || line > (self.height - 1) as f64
        {
            return None;
        }
        let x0 = sample.floor() as usize;
        let y0 = line.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let v00 = self.lum[y0 * self.width + x0];
        let v10 = self.lum[y0 * self.width + x1];
        let v01 = self.lum[y1 * self.width + x0];
        let v11 = self.lum[y1 * self.width + x1];
        if v00 <= 0.0 || v10 <= 0.0 || v01 <= 0.0 || v11 <= 0.0 {
            return None;
        }
        let tx = (sample - x0 as f64) as f32;
        let ty = (line - y0 as f64) as f32;
        let top = v00 + tx * (v10 - v00);
        let bot = v01 + tx * (v11 - v01);
        Some(top + ty * (bot - top))
    }
}

/// Thread-safe WGS84 luminance grid extracted from `--ref-raster` over the scene overlap bbox.
struct ReferenceLuminanceSampler {
    origin_lon: f64,
    origin_lat: f64,
    pixel_dlon: f64,
    pixel_dlat: f64,
    width: usize,
    height: usize,
    bbox_wgs84: [f64; 4],
    approx_gsd_m: f64,
    lum: Vec<f32>,
}

impl ReferenceLuminanceSampler {
    fn open(path: &Path, scene_bbox: [f64; 4]) -> Result<Self> {
        let ds = Dataset::open(path)
            .with_context(|| format!("failed to open reference orthophoto {}", path.display()))?;
        let (ds_w, ds_h) = ds.raster_size();
        let gt = ds
            .geo_transform()
            .with_context(|| format!("reference raster {} lacks GeoTransform", path.display()))?;
        let bands = ds.raster_count().min(3);

        let mut wgs84 = SpatialRef::from_epsg(4326)?;
        wgs84.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);

        let is_4326 = if let Ok(mut srs) = ds.spatial_ref() {
            srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
            srs.is_geographic() && gt[2].abs() < 1e-12 && gt[4].abs() < 1e-12 && gt[5] < 0.0
        } else {
            gt[2].abs() < 1e-12 && gt[4].abs() < 1e-12 && gt[5] < 0.0 && gt[0].abs() <= 180.0
        };

        let margin = 0.015;
        let req_min_lon = scene_bbox[0] - margin;
        let req_min_lat = scene_bbox[1] - margin;
        let req_max_lon = scene_bbox[2] + margin;
        let req_max_lat = scene_bbox[3] + margin;

        if is_4326 {
            let dlon = gt[1];
            let dlat = -gt[5];
            let ref_bbox = [
                gt[0],
                gt[3] - ds_h as f64 * dlat,
                gt[0] + ds_w as f64 * dlon,
                gt[3],
            ];
            let col0 = (((req_min_lon - gt[0]) / dlon).floor() as isize).clamp(0, ds_w as isize - 1)
                as usize;
            let col1 =
                (((req_max_lon - gt[0]) / dlon).ceil() as isize).clamp(1, ds_w as isize) as usize;
            let row0 = (((gt[3] - req_max_lat) / dlat).floor() as isize).clamp(0, ds_h as isize - 1)
                as usize;
            let row1 =
                (((gt[3] - req_min_lat) / dlat).ceil() as isize).clamp(1, ds_h as isize) as usize;

            if col1 <= col0 + 4 || row1 <= row0 + 4 {
                bail!("reference raster does not overlap scene area");
            }
            let win_w = col1 - col0;
            let win_h = row1 - row0;
            // Cap read buffer at 6144x6144 so large VRT / 0.5m COG basemaps hit GDAL overviews in milliseconds
            let buf_w = win_w.min(6144);
            let buf_h = win_h.min(6144);
            let mut lum = vec![0.0_f32; buf_w * buf_h];
            let scale = 1.0 / (bands as f32);
            for b in 1..=bands {
                let buf = ds.rasterband(b)?.read_as::<f32>(
                    (col0 as isize, row0 as isize),
                    (win_w, win_h),
                    (buf_w, buf_h),
                    None,
                )?;
                for (dst, &v) in lum.iter_mut().zip(buf.data().iter()) {
                    *dst += v * scale;
                }
            }
            let eff_dlon = dlon * (win_w as f64 / buf_w as f64);
            let eff_dlat = dlat * (win_h as f64 / buf_h as f64);
            let approx_gsd_m = dlat * 111_132.92;
            let origin_lon = gt[0] + col0 as f64 * dlon;
            let origin_lat = gt[3] - row0 as f64 * dlat;
            return Ok(Self {
                origin_lon,
                origin_lat,
                pixel_dlon: eff_dlon,
                pixel_dlat: eff_dlat,
                width: buf_w,
                height: buf_h,
                bbox_wgs84: ref_bbox,
                approx_gsd_m,
                lum,
            });
        }

        // Projected CRS reference raster / VRT: read ONLY the overlapping sub-window (overview-aware)
        let mut ref_srs = ds
            .spatial_ref()
            .context("projected reference raster lacks CRS")?;
        ref_srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        let to_wgs84 = CoordTransform::new(&ref_srs, &wgs84)?;
        let to_ref = CoordTransform::new(&wgs84, &ref_srs)?;

        let det = gt[1] * gt[5] - gt[2] * gt[4];
        if det.abs() < 1e-15 {
            bail!("singular reference GeoTransform");
        }

        let sample_uv = [
            (0.0, 0.0),
            (0.5, 0.0),
            (1.0, 0.0),
            (1.0, 0.5),
            (1.0, 1.0),
            (0.5, 1.0),
            (0.0, 1.0),
            (0.0, 0.5),
        ];
        let mut cx = Vec::with_capacity(sample_uv.len());
        let mut cy = Vec::with_capacity(sample_uv.len());
        let mut cz = vec![0.0; sample_uv.len()];
        for (u, v) in sample_uv {
            let px = u * ds_w as f64;
            let py = v * ds_h as f64;
            cx.push(gt[0] + px * gt[1] + py * gt[2]);
            cy.push(gt[3] + px * gt[4] + py * gt[5]);
        }
        to_wgs84.transform_coords(&mut cx, &mut cy, &mut cz)?;
        let ref_bbox = [
            cx.iter().copied().fold(f64::INFINITY, f64::min),
            cy.iter().copied().fold(f64::INFINITY, f64::min),
            cx.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            cy.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ];

        let min_lon = req_min_lon.max(ref_bbox[0]);
        let min_lat = req_min_lat.max(ref_bbox[1]);
        let max_lon = req_max_lon.min(ref_bbox[2]);
        let max_lat = req_max_lat.min(ref_bbox[3]);
        if max_lon <= min_lon || max_lat <= min_lat {
            bail!("projected reference raster does not overlap scene area");
        }

        // Compute exact projected pixel bounding box of `[min_lon..max_lon, min_lat..max_lat]`
        let mut qx = Vec::with_capacity(9);
        let mut qy = Vec::with_capacity(9);
        let mut qz = vec![0.0; 9];
        for ry in 0..3 {
            let lat = min_lat + (ry as f64 * 0.5) * (max_lat - min_lat);
            for rx in 0..3 {
                let lon = min_lon + (rx as f64 * 0.5) * (max_lon - min_lon);
                qx.push(lon);
                qy.push(lat);
            }
        }
        to_ref.transform_coords(&mut qx, &mut qy, &mut qz)?;

        let mut min_px = f64::INFINITY;
        let mut max_px = f64::NEG_INFINITY;
        let mut min_py = f64::INFINITY;
        let mut max_py = f64::NEG_INFINITY;
        for i in 0..9 {
            let dx = qx[i] - gt[0];
            let dy = qy[i] - gt[3];
            let px = (gt[5] * dx - gt[2] * dy) / det;
            let py = (-gt[4] * dx + gt[1] * dy) / det;
            min_px = min_px.min(px);
            max_px = max_px.max(px);
            min_py = min_py.min(py);
            max_py = max_py.max(py);
        }

        if max_px <= 4.0
            || min_px >= (ds_w as f64 - 4.0)
            || max_py <= 4.0
            || min_py >= (ds_h as f64 - 4.0)
        {
            bail!("projected reference raster window does not overlap scene area");
        }

        let pad = 8.0;
        let col0 = ((min_px - pad).floor() as isize).clamp(0, ds_w as isize - 1) as usize;
        let col1 = ((max_px + pad).ceil() as isize).clamp(1, ds_w as isize) as usize;
        let row0 = ((min_py - pad).floor() as isize).clamp(0, ds_h as isize - 1) as usize;
        let row1 = ((max_py + pad).ceil() as isize).clamp(1, ds_h as isize) as usize;
        if col1 <= col0 + 4 || row1 <= row0 + 4 {
            bail!("projected reference raster overlap window too small");
        }

        let win_w = col1 - col0;
        let win_h = row1 - row0;
        let buf_w = win_w.min(6144);
        let buf_h = win_h.min(6144);
        let scale_x = buf_w as f64 / win_w as f64;
        let scale_y = buf_h as f64 / win_h as f64;

        let approx_gsd_m = 0.5 * (gt[1].hypot(gt[2]) + gt[4].hypot(gt[5])).max(0.2);
        let eff_gsd_m = approx_gsd_m * (win_w as f64 / buf_w as f64).max(1.0);
        let step_deg = (eff_gsd_m / 111_132.92).max(1e-5);
        let grid_w = (((max_lon - min_lon) / step_deg).ceil() as usize).clamp(32, 4096);
        let grid_h = (((max_lat - min_lat) / step_deg).ceil() as usize).clamp(32, 4096);
        let dlon = (max_lon - min_lon) / grid_w as f64;
        let dlat = (max_lat - min_lat) / grid_h as f64;

        let mut src_lum = vec![0.0_f32; buf_w * buf_h];
        let scale = 1.0 / (bands as f32);
        for b in 1..=bands {
            let buf = ds.rasterband(b)?.read_as::<f32>(
                (col0 as isize, row0 as isize),
                (win_w, win_h),
                (buf_w, buf_h),
                None,
            )?;
            for (dst, &v) in src_lum.iter_mut().zip(buf.data().iter()) {
                *dst += v * scale;
            }
        }

        let mut xs = Vec::with_capacity(grid_w * grid_h);
        let mut ys = Vec::with_capacity(grid_w * grid_h);
        let mut zs = vec![0.0; grid_w * grid_h];
        for r in 0..grid_h {
            let lat = max_lat - (r as f64 + 0.5) * dlat;
            for c in 0..grid_w {
                let lon = min_lon + (c as f64 + 0.5) * dlon;
                xs.push(lon);
                ys.push(lat);
            }
        }
        to_ref.transform_coords(&mut xs, &mut ys, &mut zs)?;

        let mut lum = vec![0.0_f32; grid_w * grid_h];
        for i in 0..lum.len() {
            let dx = xs[i] - gt[0];
            let dy = ys[i] - gt[3];
            let full_px = (gt[5] * dx - gt[2] * dy) / det;
            let full_py = (-gt[4] * dx + gt[1] * dy) / det;
            let px = (full_px - col0 as f64) * scale_x - 0.5;
            let py = (full_py - row0 as f64) * scale_y - 0.5;
            if px >= 0.0 && py >= 0.0 && px <= (buf_w - 1) as f64 && py <= (buf_h - 1) as f64 {
                let x0 = px.floor() as usize;
                let y0 = py.floor() as usize;
                let x1 = (x0 + 1).min(buf_w - 1);
                let y1 = (y0 + 1).min(buf_h - 1);
                let tx = (px - x0 as f64) as f32;
                let ty = (py - y0 as f64) as f32;
                let top = src_lum[y0 * buf_w + x0]
                    + tx * (src_lum[y0 * buf_w + x1] - src_lum[y0 * buf_w + x0]);
                let bot = src_lum[y1 * buf_w + x0]
                    + tx * (src_lum[y1 * buf_w + x1] - src_lum[y1 * buf_w + x0]);
                lum[i] = top + ty * (bot - top);
            }
        }

        Ok(Self {
            origin_lon: min_lon,
            origin_lat: max_lat,
            pixel_dlon: dlon,
            pixel_dlat: dlat,
            width: grid_w,
            height: grid_h,
            bbox_wgs84: ref_bbox,
            approx_gsd_m,
            lum,
        })
    }

    #[inline]
    fn sample_wgs84(&self, lon: f64, lat: f64) -> Option<f32> {
        let fx = (lon - self.origin_lon) / self.pixel_dlon - 0.5;
        let fy = (self.origin_lat - lat) / self.pixel_dlat - 0.5;
        if fx < 0.0 || fy < 0.0 || fx > (self.width - 1) as f64 || fy > (self.height - 1) as f64 {
            return None;
        }
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let v00 = self.lum[y0 * self.width + x0];
        let v10 = self.lum[y0 * self.width + x1];
        let v01 = self.lum[y1 * self.width + x0];
        let v11 = self.lum[y1 * self.width + x1];
        if v00 <= 0.0 || v10 <= 0.0 || v01 <= 0.0 || v11 <= 0.0 {
            return None;
        }
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;
        let top = v00 + tx * (v10 - v00);
        let bot = v01 + tx * (v11 - v01);
        Some(top + ty * (bot - top))
    }
}
