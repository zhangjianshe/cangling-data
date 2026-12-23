use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::Utc;
use gdal::Dataset;
use serde::{Deserialize, Serialize};

use crate::coregister::{CoregistrationDiagnostics, CoregistrationReport};
use crate::dem::DemGrid;
use crate::kernel_types::{CogCompression, OrthoGridSpec, PanSharpenMode};
use crate::radiometric::RadiometricMode;
use crate::rpc::FootprintSummary;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemProvenance {
    pub used_external_dem: bool,
    pub source_name: String,
    pub source_path: Option<String>,
    pub source_crs: Option<String>,
    pub resolution_m: Option<f64>,
    pub grid_size: [usize; 2],
    pub min_elevation_m: f64,
    pub max_elevation_m: f64,
    pub mean_elevation_m: f64,
    pub fallback_height_m: f64,
    #[serde(default)]
    pub vertical_datum: String,
    #[serde(default)]
    pub geoid_corrected: bool,
    #[serde(default)]
    pub geoid_model: Option<String>,
    #[serde(default)]
    pub mean_geoid_undulation_m: Option<f64>,
    #[serde(default)]
    pub orthometric_min_m: Option<f64>,
    #[serde(default)]
    pub orthometric_max_m: Option<f64>,
    #[serde(default)]
    pub orthometric_mean_m: Option<f64>,
    #[serde(default)]
    pub valid_coverage_pct: Option<f64>,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceImageryProvenance {
    pub used_reference_imagery: bool,
    pub source_name: String,
    pub source_path: Option<String>,
    pub source_crs: Option<String>,
    pub resolution_m: Option<f64>,
    pub coregistration_applied: bool,
    pub match_step_m: Option<f64>,
    pub candidates_tested: usize,
    pub matched_tie_points: usize,
    pub ransac_inliers: usize,
    pub rmse_before_px: Option<f64>,
    pub rmse_after_px: Option<f64>,
    pub rmse_before_m: Option<f64>,
    pub rmse_after_m: Option<f64>,
    pub mss_affine: Option<[f64; 6]>,
    pub pan_affine: Option<[f64; 6]>,
    #[serde(default)]
    pub transform_model: Option<String>,
    #[serde(default)]
    pub skip_reason: Option<String>,
    #[serde(default)]
    pub diagnostics: Option<CoregistrationDiagnostics>,
    pub accuracy_grade: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccuracyReport {
    pub report_version: String,
    pub generated_at: String,
    pub processor: String,
    pub scene_id: String,
    pub satellite_id: String,
    pub sensor_id: String,
    pub acquisition_time: String,
    pub target_crs: String,
    pub target_epsg: u32,
    pub target_gsd_m: f64,
    pub output_dimensions: [usize; 3],
    pub area_km2: f64,
    pub bbox_wgs84: [f64; 4],
    pub dem: DemProvenance,
    pub reference_imagery: ReferenceImageryProvenance,
    pub pan_sharpen_mode: PanSharpenMode,
    pub radiometric_mode: RadiometricMode,
    pub cog_compression: CogCompression,
    pub emit_visual_cog: bool,
    pub compute_backend_used: String,
    pub total_ms: u64,
}

pub struct AccuracyReportInput<'a> {
    pub scene_id: &'a str,
    pub satellite_id: &'a str,
    pub sensor_id: &'a str,
    pub acquisition_time: &'a str,
    pub target_epsg: u32,
    pub grid: &'a OrthoGridSpec,
    pub footprint: &'a FootprintSummary,
    pub dem: &'a DemGrid,
    pub dem_path: Option<&'a Path>,
    pub ref_raster_path: Option<&'a Path>,
    pub coregistration: Option<&'a CoregistrationReport>,
    pub ref_skip_reason: Option<&'a str>,
    pub pan_sharpen_mode: PanSharpenMode,
    pub radiometric_mode: RadiometricMode,
    pub cog_compression: CogCompression,
    pub emit_visual_cog: bool,
    pub compute_backend_used: &'a str,
    pub total_ms: u64,
}

/// Probe a GeoTIFF's native CRS code (e.g. `EPSG:4326`) and approximate ground resolution in meters.
pub fn probe_raster_crs_and_gsd(path: &Path, center_lat_deg: f64) -> (Option<String>, Option<f64>) {
    let Ok(ds) = Dataset::open(path) else {
        return (None, None);
    };

    let srs_opt = ds.spatial_ref().ok();
    let crs_str = srs_opt.as_ref().and_then(|srs| {
        if let (Some(auth_name), Ok(auth_code)) = (srs.auth_name(), srs.auth_code())
            && !auth_name.is_empty()
            && auth_code > 0
        {
            return Some(format!("{auth_name}:{auth_code}"));
        }
        srs.name().filter(|n| !n.trim().is_empty())
    });

    let gsd_m = ds.geo_transform().ok().and_then(|gt| {
        let is_geo = srs_opt.as_ref().is_some_and(|s| s.is_geographic());
        let res = if is_geo {
            let cos_lat = center_lat_deg.to_radians().cos().abs().max(0.05);
            let dx_m = gt[1].hypot(gt[2]) * 111_320.0 * cos_lat;
            let dy_m = gt[4].hypot(gt[5]) * 110_574.0;
            0.5 * (dx_m + dy_m)
        } else {
            let dx_m = gt[1].hypot(gt[2]);
            let dy_m = gt[4].hypot(gt[5]);
            0.5 * (dx_m + dy_m)
        };
        if res.is_finite() && res > 0.0 {
            Some((res * 100.0).round() / 100.0)
        } else {
            None
        }
    });

    (crs_str, gsd_m)
}

pub fn build_accuracy_report(inp: &AccuracyReportInput<'_>) -> AccuracyReport {
    let center_lat = 0.5 * (inp.footprint.bbox[1] + inp.footprint.bbox[3]);
    let (min_h, max_h, mean_h) = inp.dem.elevation_stats();

    let effective_dem_path = inp.dem_path.or(inp.dem.source_path.as_deref());
    let dem_prov = match effective_dem_path {
        Some(path) => {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| path.display().to_string());
            let (source_crs, resolution_m) = probe_raster_crs_and_gsd(path, center_lat);
            let cov_pct = round2((inp.dem.valid_coverage_ratio * 100.0).clamp(0.0, 100.0));
            let orth_stats = inp.dem.orthometric_stats_m;
            let (vertical_datum, notes) = if inp.dem.geoid_corrected {
                let g_name = inp
                    .dem
                    .geoid_model_name
                    .as_deref()
                    .unwrap_or("EGM2008/EGM96");
                let mean_n = inp.dem.mean_geoid_undulation_m.unwrap_or(0.0);
                let [o_min, o_max, o_mean] =
                    orth_stats.unwrap_or([min_h - mean_n, max_h - mean_n, mean_h - mean_n]);
                (
                    format!("WGS84/CGCS2000 椭球高（经 {g_name} 归算）"),
                    format!(
                        "仅按本景空间包络框局部裁剪外部 DEM（有效覆盖率 {:.1}%）：本景覆盖区真实海拔高程（正高 H）为 {:.1} ~ {:.1} m（均值 {:.1} m），经 {} 大地水准面模型（景内平均差距 N = {:+.2} m）归算为星载 RPC 物理定义的 WGS84/CGCS2000 椭球高 h = H + N（{:.1} ~ {:.1} m）后执行逐像元双线性内插正射纠正。",
                        cov_pct, o_min, o_max, o_mean, g_name, mean_n, min_h, max_h
                    ),
                )
            } else {
                (
                    "WGS84/CGCS2000 椭球高（直接采样）".to_string(),
                    "已按本景空间包络框局部裁剪外部数字高程模型（DEM），执行逐像元 RPC 地形正射纠正（双线性内插）。"
                        .to_string(),
                )
            };
            DemProvenance {
                used_external_dem: true,
                source_name: name,
                source_path: Some(path.display().to_string()),
                source_crs,
                resolution_m,
                grid_size: [inp.dem.width, inp.dem.height],
                min_elevation_m: round2(min_h),
                max_elevation_m: round2(max_h),
                mean_elevation_m: round2(mean_h),
                fallback_height_m: round2(inp.dem.fallback_height_m as f64),
                vertical_datum,
                geoid_corrected: inp.dem.geoid_corrected,
                geoid_model: inp.dem.geoid_model_name.clone(),
                mean_geoid_undulation_m: inp.dem.mean_geoid_undulation_m.map(round2),
                orthometric_min_m: orth_stats.map(|s| round2(s[0])),
                orthometric_max_m: orth_stats.map(|s| round2(s[1])),
                orthometric_mean_m: orth_stats.map(|s| round2(s[2])),
                valid_coverage_pct: Some(cov_pct),
                notes,
            }
        }
        None => DemProvenance {
            used_external_dem: false,
            source_name: "RPC 常高程面（未配置外部 DEM）".to_string(),
            source_path: None,
            source_crs: None,
            resolution_m: None,
            grid_size: [inp.dem.width, inp.dem.height],
            min_elevation_m: round2(min_h),
            max_elevation_m: round2(max_h),
            mean_elevation_m: round2(mean_h),
            fallback_height_m: round2(inp.dem.fallback_height_m as f64),
            vertical_datum: "星载 RPC 平均椭球高常平面".to_string(),
            geoid_corrected: false,
            geoid_model: None,
            mean_geoid_undulation_m: None,
            orthometric_min_m: None,
            orthometric_max_m: None,
            orthometric_mean_m: None,
            valid_coverage_pct: None,
            notes: format!(
                "本次处理未提供外部 DEM 文件，采用景平均高程 {:.1} m 的常高程平面执行 RPC 正射投影；山区或起伏较大区域建议通过 CANGLING_BASE_DATA_DIR 或 --dem 配置 30m/12.5m DEM 以消除地形投影差。",
                inp.dem.fallback_height_m
            ),
        },
    };

    let ref_prov = match (inp.ref_raster_path, inp.coregistration) {
        (Some(path), Some(coreg)) => {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| path.display().to_string());
            let (source_crs, resolution_m) = probe_raster_crs_and_gsd(path, center_lat);
            let grade = classify_accuracy_grade(coreg, inp.grid.target_gsd_m);
            let skip_reason = if coreg.applied {
                None
            } else {
                coreg.skip_reason.clone().or_else(|| {
                    inp.ref_skip_reason.map(ToString::to_string).or_else(|| {
                        Some(format!(
                            "自动配准提取到 {} 个匹配点、{} 个 RANSAC 一致内点，低于安全启用阈值 4 个，已保持星载原始 RPC 定位。",
                            coreg.matched_tie_points, coreg.ransac_inliers
                        ))
                    })
                })
            };
            let notes = if coreg.applied {
                let model_desc = if coreg.diagnostics.transform_model == "rigid_translation_2p" {
                    format!(
                        "（因有效陆地纹理集中于局部区域，景内低纹理水体/平坦区占 {:.1}%，已自动启用稳健 2 参数刚性平移模型防止远场外推畸变）",
                        coreg.diagnostics.low_texture_ratio_pct
                    )
                } else {
                    "（全域空间分布充足，启用 6 参数影像空间仿射补偿模型）".to_string()
                };
                format!(
                    "已基于基准参考影像自动提取 {} 个同名控制点并经 RANSAC 剔除粗差（保留 {} 个内点）{}，校正后平面定位中误差由 {:.2} m（{:.2} px）收敛至 {:.2} m（{:.2} px）。",
                    coreg.matched_tie_points,
                    coreg.ransac_inliers,
                    model_desc,
                    coreg.rmse_before_m,
                    coreg.rmse_before_px,
                    coreg.rmse_after_m,
                    coreg.rmse_after_px,
                )
            } else {
                format!(
                    "配准筛选漏斗统计：全域预筛 {} 点 → 有效幅宽内 {} 点（低纹理水体/云雪平坦区剔除 {} 点，占 {:.1}%）→ 送入 ZNCC 搜索 {} 点（相关性不足剔除 {} 点、主旁瓣比不足剔除 {} 点）→ 显著同名匹配 {} 点 → RANSAC 一致内点 {} 点。",
                    coreg.diagnostics.survey_grid_points,
                    coreg.diagnostics.in_swath_valid_points,
                    coreg.diagnostics.low_texture_water_or_flat,
                    coreg.diagnostics.low_texture_ratio_pct,
                    coreg.candidates_tested,
                    coreg.diagnostics.low_zncc_rejected,
                    coreg.diagnostics.low_psr_rejected,
                    coreg.matched_tie_points,
                    coreg.ransac_inliers,
                )
            };
            ReferenceImageryProvenance {
                used_reference_imagery: true,
                source_name: name,
                source_path: Some(path.display().to_string()),
                source_crs,
                resolution_m,
                coregistration_applied: coreg.applied,
                match_step_m: Some(round2(coreg.match_step_m)),
                candidates_tested: coreg.candidates_tested,
                matched_tie_points: coreg.matched_tie_points,
                ransac_inliers: coreg.ransac_inliers,
                rmse_before_px: coreg.applied.then(|| round3(coreg.rmse_before_px)),
                rmse_after_px: coreg.applied.then(|| round3(coreg.rmse_after_px)),
                rmse_before_m: coreg.applied.then(|| round2(coreg.rmse_before_m)),
                rmse_after_m: coreg.applied.then(|| round2(coreg.rmse_after_m)),
                mss_affine: coreg.applied.then_some([
                    coreg.mss_affine.a0,
                    coreg.mss_affine.a1,
                    coreg.mss_affine.a2,
                    coreg.mss_affine.b0,
                    coreg.mss_affine.b1,
                    coreg.mss_affine.b2,
                ]),
                pan_affine: if coreg.applied {
                    coreg
                        .pan_affine
                        .map(|p| [p.a0, p.a1, p.a2, p.b0, p.b1, p.b2])
                } else {
                    None
                },
                transform_model: Some(coreg.diagnostics.transform_model.clone()),
                skip_reason,
                diagnostics: Some(coreg.diagnostics.clone()),
                accuracy_grade: grade,
                notes,
            }
        }
        (Some(path), None) => {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| path.display().to_string());
            let (source_crs, resolution_m) = probe_raster_crs_and_gsd(path, center_lat);
            let reason = inp
                .ref_skip_reason
                .map(ToString::to_string)
                .unwrap_or_else(|| {
                    "基准参考影像读取或空间重叠校验未通过，未执行自动配准。".to_string()
                });
            ReferenceImageryProvenance {
                used_reference_imagery: true,
                source_name: name,
                source_path: Some(path.display().to_string()),
                source_crs,
                resolution_m,
                coregistration_applied: false,
                match_step_m: None,
                candidates_tested: 0,
                matched_tie_points: 0,
                ransac_inliers: 0,
                rmse_before_px: None,
                rmse_after_px: None,
                rmse_before_m: None,
                rmse_after_m: None,
                mss_affine: None,
                pan_affine: None,
                transform_model: None,
                skip_reason: Some(reason.clone()),
                diagnostics: None,
                accuracy_grade: "未完成基准配准（沿用星载原始 RPC）".to_string(),
                notes: reason,
            }
        }
        (None, _) => {
            let reason = inp
                .ref_skip_reason
                .map(ToString::to_string)
                .unwrap_or_else(|| {
                    "本次处理未配置基准参考正射影像（DOM），保持星载原始 RPC 定位。".to_string()
                });
            ReferenceImageryProvenance {
                used_reference_imagery: false,
                source_name: "未命中重叠基准参考影像（星载原始 RPC 定位）".to_string(),
                source_path: None,
                source_crs: None,
                resolution_m: None,
                coregistration_applied: false,
                match_step_m: None,
                candidates_tested: 0,
                matched_tie_points: 0,
                ransac_inliers: 0,
                rmse_before_px: None,
                rmse_after_px: None,
                rmse_before_m: None,
                rmse_after_m: None,
                mss_affine: None,
                pan_affine: None,
                transform_model: None,
                skip_reason: Some(reason),
                diagnostics: None,
                accuracy_grade: "未做基准影像配准（星载原始 RPC 定位）".to_string(),
                notes: "输出几何精度取决于卫星下传的原始 RPC 有理函数模型与 DEM 地形归算（高分系列典型无控定位误差约 5~25 m）；在陆地纹理充足且有基准正射影像覆盖的区域，系统将自动执行亚像元几何精校正。".to_string(),
            }
        }
    };

    AccuracyReport {
        report_version: "1.0".to_string(),
        generated_at: Utc::now().to_rfc3339(),
        processor: format!("cangling-data/{}", env!("CARGO_PKG_VERSION")),
        scene_id: inp.scene_id.to_string(),
        satellite_id: inp.satellite_id.to_string(),
        sensor_id: inp.sensor_id.to_string(),
        acquisition_time: inp.acquisition_time.to_string(),
        target_crs: format!("EPSG:{}", inp.target_epsg),
        target_epsg: inp.target_epsg,
        target_gsd_m: round2(inp.grid.target_gsd_m),
        output_dimensions: [inp.grid.width, inp.grid.height, 4],
        area_km2: round2(inp.footprint.area_km2),
        bbox_wgs84: inp.footprint.bbox,
        dem: dem_prov,
        reference_imagery: ref_prov,
        pan_sharpen_mode: inp.pan_sharpen_mode,
        radiometric_mode: inp.radiometric_mode,
        cog_compression: inp.cog_compression,
        emit_visual_cog: inp.emit_visual_cog,
        compute_backend_used: inp.compute_backend_used.to_string(),
        total_ms: inp.total_ms,
    }
}

pub fn render_accuracy_report_markdown(r: &AccuracyReport) -> String {
    let mut md = String::with_capacity(2048);
    let _ = writeln!(md, "# 高分影像预处理精度与溯源报告");
    let _ = writeln!(md);
    let _ = writeln!(md, "- **景编号（Scene ID）**：`{}`", r.scene_id);
    let _ = writeln!(
        md,
        "- **卫星 / 载荷**：`{}` / `{}`",
        r.satellite_id, r.sensor_id
    );
    let _ = writeln!(md, "- **成像时间（UTC）**：`{}`", r.acquisition_time);
    let _ = writeln!(md, "- **报告生成时间（UTC）**：`{}`", r.generated_at);
    let _ = writeln!(
        md,
        "- **处理引擎**：`{}`（计算后端：`{}`）",
        r.processor, r.compute_backend_used
    );
    let _ = writeln!(md);

    let _ = writeln!(md, "## 1. 输出影像与空间参考概览");
    let _ = writeln!(md);
    let _ = writeln!(md, "| 项目 | 参数值 |");
    let _ = writeln!(md, "| :--- | :--- |");
    let _ = writeln!(md, "| 目标空间参考系（CRS） | `{}` |", r.target_crs);
    let _ = writeln!(md, "| 目标地面分辨率（GSD） | `{:.2} m` |", r.target_gsd_m);
    let _ = writeln!(
        md,
        "| 输出栅格尺寸（宽 × 高 × 波段） | `{} × {} × {}` |",
        r.output_dimensions[0], r.output_dimensions[1], r.output_dimensions[2]
    );
    let _ = writeln!(md, "| 椭球覆盖面积 | `{:.2} km²` |", r.area_km2);
    let _ = writeln!(
        md,
        "| WGS84 外包框（西, 南, 东, 北） | `[{:.6}, {:.6}, {:.6}, {:.6}]` |",
        r.bbox_wgs84[0], r.bbox_wgs84[1], r.bbox_wgs84[2], r.bbox_wgs84[3]
    );
    let _ = writeln!(md);

    let _ = writeln!(md, "## 2. 高程模型（DEM）使用说明");
    let _ = writeln!(md);
    let _ = writeln!(md, "| 项目 | 参数值 |");
    let _ = writeln!(md, "| :--- | :--- |");
    let _ = writeln!(
        md,
        "| 是否使用外部 DEM | {} |",
        if r.dem.used_external_dem {
            "是"
        } else {
            "否（常高程面）"
        }
    );
    let _ = writeln!(md, "| 高程模型名称 | `{}` |", r.dem.source_name);
    if let Some(p) = &r.dem.source_path {
        let _ = writeln!(md, "| 文件路径 | `{}` |", p);
    }
    if let Some(crs) = &r.dem.source_crs {
        let _ = writeln!(md, "| DEM 原始坐标系 | `{}` |", crs);
    }
    if let Some(res) = r.dem.resolution_m {
        let _ = writeln!(md, "| DEM 空间分辨率（估算） | `{:.2} m` |", res);
    }
    let _ = writeln!(
        md,
        "| 高程基准面（Vertical Datum） | `{}` |",
        if r.dem.vertical_datum.is_empty() {
            "—"
        } else {
            &r.dem.vertical_datum
        }
    );
    if let Some(n_m) = r.dem.mean_geoid_undulation_m {
        let _ = writeln!(
            md,
            "| 景内平均大地水准面差距（N） | `{:+.2} m`（`{}`） |",
            n_m,
            r.dem.geoid_model.as_deref().unwrap_or("EGM")
        );
    }
    let _ = writeln!(
        md,
        "| 景范围采样网格 | `{} × {}` |",
        r.dem.grid_size[0], r.dem.grid_size[1]
    );
    if let (Some(omin), Some(omean), Some(omax)) = (
        r.dem.orthometric_min_m,
        r.dem.orthometric_mean_m,
        r.dem.orthometric_max_m,
    ) {
        let _ = writeln!(
            md,
            "| 本景覆盖区海拔高程（正高 H：最小 / 均值 / 最大） | `{:.1} m / {:.1} m / {:.1} m` |",
            omin, omean, omax
        );
    }
    let _ = writeln!(
        md,
        "| 本景 RPC 椭球高统计（h = H + N：最小 / 均值 / 最大） | `{:.1} m / {:.1} m / {:.1} m` |",
        r.dem.min_elevation_m, r.dem.mean_elevation_m, r.dem.max_elevation_m
    );
    let _ = writeln!(
        md,
        "| 缺省/无值回退高程 | `{:.1} m` |",
        r.dem.fallback_height_m
    );
    let _ = writeln!(md);
    let _ = writeln!(md, "> **说明**：{}", r.dem.notes);
    let _ = writeln!(md);

    let _ = writeln!(md, "## 3. 基准参考影像与几何精校正精度");
    let _ = writeln!(md);
    let _ = writeln!(md, "| 项目 | 参数值 |");
    let _ = writeln!(md, "| :--- | :--- |");
    let _ = writeln!(
        md,
        "| 是否使用基准参考影像 | {} |",
        if r.reference_imagery.used_reference_imagery {
            "是"
        } else {
            "否"
        }
    );
    let _ = writeln!(
        md,
        "| 基准参考影像名称 | `{}` |",
        r.reference_imagery.source_name
    );
    if let Some(p) = &r.reference_imagery.source_path {
        let _ = writeln!(md, "| 基准影像路径 | `{}` |", p);
    }
    if let Some(crs) = &r.reference_imagery.source_crs {
        let _ = writeln!(md, "| 基准影像原始坐标系 | `{}` |", crs);
    }
    if let Some(res) = r.reference_imagery.resolution_m {
        let _ = writeln!(md, "| 基准影像分辨率（估算） | `{:.2} m` |", res);
    }
    let _ = writeln!(
        md,
        "| 是否应用几何精校正 | {} |",
        if r.reference_imagery.coregistration_applied {
            "是（RPC 影像空间仿射补偿）"
        } else {
            "否（保持原始 RPC）"
        }
    );
    let _ = writeln!(
        md,
        "| 精度评定等级 | **{}** |",
        r.reference_imagery.accuracy_grade
    );
    if let Some(reason) = &r.reference_imagery.skip_reason {
        let _ = writeln!(md, "| 未应用精校正原因 | {} |", reason);
    }
    if r.reference_imagery.used_reference_imagery {
        let _ = writeln!(
            md,
            "| 同名点统计（候选 / 匹配 / RANSAC 内点） | `{} / {} / {}` |",
            r.reference_imagery.candidates_tested,
            r.reference_imagery.matched_tie_points,
            r.reference_imagery.ransac_inliers
        );
        if let (Some(bm), Some(bpx)) = (
            r.reference_imagery.rmse_before_m,
            r.reference_imagery.rmse_before_px,
        ) {
            let _ = writeln!(
                md,
                "| 校正前平面中误差（RMSE） | `{:.2} m`（`{:.3} px`） |",
                bm, bpx
            );
        }
        if let (Some(am), Some(apx)) = (
            r.reference_imagery.rmse_after_m,
            r.reference_imagery.rmse_after_px,
        ) {
            let _ = writeln!(
                md,
                "| 校正后平面中误差（RMSE） | `{:.2} m`（`{:.3} px`） |",
                am, apx
            );
        }
        if let Some(a) = r.reference_imagery.mss_affine {
            let _ = writeln!(
                md,
                "| MSS 仿射补偿系数 `[a0, a1, a2, b0, b1, b2]` | `[{:.4}, {:.6}, {:.6}, {:.4}, {:.6}, {:.6}]` |",
                a[0], a[1], a[2], a[3], a[4], a[5]
            );
        }
    }
    let _ = writeln!(md);
    let _ = writeln!(md, "> **说明**：{}", r.reference_imagery.notes);
    let _ = writeln!(md);

    let _ = writeln!(md, "## 4. 辐射校正、融合与产出配置");
    let _ = writeln!(md);
    let _ = writeln!(md, "| 项目 | 参数值 |");
    let _ = writeln!(md, "| :--- | :--- |");
    let _ = writeln!(md, "| 全色多光谱融合模式 | `{:?}` |", r.pan_sharpen_mode);
    let _ = writeln!(md, "| 辐射校正模式 | `{:?}` |", r.radiometric_mode);
    let _ = writeln!(md, "| COG 压缩算法 | `{}` |", r.cog_compression.gdal_name());
    let _ = writeln!(
        md,
        "| 输出 8-bit 视觉 COG | {} |",
        if r.emit_visual_cog {
            "是"
        } else {
            "否（仅输出 16-bit 科学 COG）"
        }
    );
    let _ = writeln!(
        md,
        "| 端到端总耗时 | `{:.2} s`（`{} ms`） |",
        r.total_ms as f64 / 1000.0,
        r.total_ms
    );

    md
}

pub fn write_accuracy_report_files(
    json_path: &Path,
    md_path: &Path,
    report: &AccuracyReport,
) -> Result<()> {
    let json_text = serde_json::to_string_pretty(report)?;
    fs::write(json_path, json_text)
        .with_context(|| format!("failed to write {}", json_path.display()))?;

    let md_text = render_accuracy_report_markdown(report);
    fs::write(md_path, md_text)
        .with_context(|| format!("failed to write {}", md_path.display()))?;
    Ok(())
}

/// Write a single self-contained `accuracy_report.html` page containing all styles, visual
/// accuracy charts, embedded Base64 quicklook thumbnail (when `quicklook_path` exists), and
/// embedded raw JSON payload.
pub fn write_accuracy_report_html(
    html_path: &Path,
    report: &AccuracyReport,
    quicklook_path: Option<&Path>,
) -> Result<()> {
    let ql_bytes = quicklook_path
        .filter(|p| p.is_file())
        .and_then(|p| fs::read(p).ok());
    let html = render_accuracy_report_html(report, ql_bytes.as_deref())?;
    fs::write(html_path, html)
        .with_context(|| format!("failed to write {}", html_path.display()))?;
    Ok(())
}

/// Render a 100% self-contained single-file HTML accuracy & provenance report with zero
/// external CSS/JS/font/image dependencies (works offline and supports A4/PDF printing).
pub fn render_accuracy_report_html(
    r: &AccuracyReport,
    quicklook_webp: Option<&[u8]>,
) -> Result<String> {
    let raw_json = serde_json::to_string_pretty(r)?.replace("</", "<\\/");

    let grade = &r.reference_imagery.accuracy_grade;
    let grade_tone = if grade.contains("优秀") {
        "ok"
    } else if grade.contains("良好") || grade.contains("合格") {
        "info"
    } else {
        "warn"
    };

    let rmse_headline = match (
        r.reference_imagery.rmse_after_m,
        r.reference_imagery.rmse_after_px,
    ) {
        (Some(m), Some(px)) => format!("{m:.2} m ({px:.2} px)"),
        _ => "星载原始 RPC".to_string(),
    };

    let rmse_reduction_badge = match (
        r.reference_imagery.rmse_before_m,
        r.reference_imagery.rmse_after_m,
    ) {
        (Some(b), Some(a)) if b > 1e-6 && a < b => {
            let pct = ((b - a) / b * 100.0).clamp(0.0, 99.99);
            format!("误差收敛 ↓ {pct:.1}%")
        }
        _ => {
            if r.reference_imagery.coregistration_applied {
                "已应用仿射补偿".to_string()
            } else {
                "未施加附加偏移".to_string()
            }
        }
    };

    let max_bar_m = r
        .reference_imagery
        .rmse_before_m
        .unwrap_or(0.0)
        .max(r.reference_imagery.rmse_after_m.unwrap_or(0.0))
        .max(r.target_gsd_m * 3.0)
        .max(1.0);
    let before_bar_pct = r
        .reference_imagery
        .rmse_before_m
        .map(|v| (v / max_bar_m * 100.0).clamp(2.0, 100.0))
        .unwrap_or(0.0);
    let after_bar_pct = r
        .reference_imagery
        .rmse_after_m
        .map(|v| (v / max_bar_m * 100.0).clamp(1.5, 100.0))
        .unwrap_or(0.0);
    let gsd1_marker_pct = ((r.target_gsd_m / max_bar_m) * 100.0).clamp(1.0, 99.0);

    let inlier_ratio_str = if r.reference_imagery.matched_tie_points > 0 {
        format!(
            "{:.1}%",
            (r.reference_imagery.ransac_inliers as f64
                / r.reference_imagery.matched_tie_points as f64)
                * 100.0
        )
    } else {
        "—".to_string()
    };

    // Resolve human-intuitive sea-level orthometric height (H) for primary display when geoid-converted,
    // while keeping exact RPC ellipsoidal height (h = H + N) explicitly shown in the provenance table.
    let resolved_orth: Option<(f64, f64, f64)> = match (
        r.dem.orthometric_min_m,
        r.dem.orthometric_max_m,
        r.dem.orthometric_mean_m,
    ) {
        (Some(omin), Some(omax), Some(omean)) => Some((omin, omax, omean)),
        _ if r.dem.geoid_corrected && r.dem.mean_geoid_undulation_m.is_some() => {
            let n = r.dem.mean_geoid_undulation_m.unwrap_or(0.0);
            Some((
                r.dem.min_elevation_m - n,
                r.dem.max_elevation_m - n,
                r.dem.mean_elevation_m - n,
            ))
        }
        _ => None,
    };

    let (disp_min, disp_max, disp_mean, disp_kind_label) = match resolved_orth {
        Some((omin, omax, omean)) => (omin, omax, omean, "本景海拔（正高 H）"),
        None => (
            r.dem.min_elevation_m,
            r.dem.max_elevation_m,
            r.dem.mean_elevation_m,
            "本景高程",
        ),
    };

    let relief_m = (disp_max - disp_min).max(0.0);
    let mean_elev_pct = if relief_m > 0.01 {
        (((disp_mean - disp_min) / relief_m) * 100.0).clamp(0.0, 100.0)
    } else {
        50.0
    };

    let center_lon = 0.5 * (r.bbox_wgs84[0] + r.bbox_wgs84[2]);
    let center_lat = 0.5 * (r.bbox_wgs84[1] + r.bbox_wgs84[3]);

    let quicklook_block = if let Some(bytes) = quicklook_webp {
        let b64 = base64_encode(bytes);
        let kb = bytes.len() as f64 / 1024.0;
        format!(
            r#"<div class="ql-frame">
  <div class="ql-compass ql-n">N {n:.4}°</div>
  <div class="ql-mid">
    <span class="ql-compass">W {w:.4}°</span>
    <img class="ql-img" src="data:image/webp;base64,{b64}" alt="Orthorectified Quicklook" />
    <span class="ql-compass">E {e:.4}°</span>
  </div>
  <div class="ql-compass ql-s">S {s:.4}° · 内嵌快视图 ({kb:.1} KB WebP)</div>
</div>"#,
            n = r.bbox_wgs84[3],
            w = r.bbox_wgs84[0],
            e = r.bbox_wgs84[2],
            s = r.bbox_wgs84[1],
        )
    } else {
        format!(
            r#"<div class="ql-frame ql-empty">
  <div class="ql-box-diagram">
    <div>N {:.5}°</div>
    <div class="ql-box-mid"><span>W {:.5}°</span><span>中心 ({:.4}°, {:.4}°)</span><span>E {:.5}°</span></div>
    <div>S {:.5}°</div>
  </div>
</div>"#,
            r.bbox_wgs84[3],
            r.bbox_wgs84[0],
            center_lon,
            center_lat,
            r.bbox_wgs84[2],
            r.bbox_wgs84[1],
        )
    };

    let coreg_chart_html = if let (Some(bm), Some(bp), Some(am), Some(ap)) = (
        r.reference_imagery.rmse_before_m,
        r.reference_imagery.rmse_before_px,
        r.reference_imagery.rmse_after_m,
        r.reference_imagery.rmse_after_px,
    ) {
        format!(
            r#"<div class="rmse-panel">
  <div class="rmse-head">
    <strong>平面定位中误差（RMSE）对比</strong>
    <span class="badge tone-{grade_tone}">{badge}</span>
  </div>
  <div class="bar-row">
    <div class="bar-label"><span>校正前（原始 RPC）</span><span class="mono">{bm:.2} m / {bp:.2} px</span></div>
    <div class="bar-track">
      <div class="bar-fill bar-before" style="width:{before_bar_pct:.2}%"></div>
      <div class="bar-marker" style="left:{gsd1_marker_pct:.2}%" title="1 GSD ({gsd:.2} m)"></div>
    </div>
  </div>
  <div class="bar-row">
    <div class="bar-label"><span>精校正后（RANSAC 仿射补偿）</span><span class="mono strong-ok">{am:.2} m / {ap:.2} px</span></div>
    <div class="bar-track">
      <div class="bar-fill bar-after" style="width:{after_bar_pct:.2}%"></div>
      <div class="bar-marker" style="left:{gsd1_marker_pct:.2}%" title="1 GSD ({gsd:.2} m)"></div>
    </div>
  </div>
  <div class="bar-legend">竖线基准：1 像元分辨率（1 GSD = <code class="mono">{gsd:.2} m</code>） · 候选点 <code class="mono">{cand}</code> → 同名匹配点 <code class="mono">{matched}</code> → RANSAC 内点 <code class="mono">{inliers}</code>（内点率 <code class="mono">{inlier_ratio}</code>）</div>
</div>"#,
            badge = escape_html(&rmse_reduction_badge),
            gsd = r.target_gsd_m,
            cand = r.reference_imagery.candidates_tested,
            matched = r.reference_imagery.matched_tie_points,
            inliers = r.reference_imagery.ransac_inliers,
            inlier_ratio = inlier_ratio_str,
        )
    } else if let Some(reason) = &r.reference_imagery.skip_reason {
        format!(
            r#"<div class="callout warn"><strong>未启用几何精校正原因：</strong>{reason}</div>"#,
            reason = escape_html(reason)
        )
    } else {
        format!(
            r#"<div class="callout warn">{notes}</div>"#,
            notes = escape_html(&r.reference_imagery.notes)
        )
    };

    let skip_reason_row_html = if let Some(reason) = &r.reference_imagery.skip_reason {
        format!(
            r#"<tr><th>未应用几何精校正原因</th><td style="color:var(--warn);font-weight:500">{reason}</td></tr>"#,
            reason = escape_html(reason)
        )
    } else {
        String::new()
    };

    let funnel_detail_html = if let Some(d) = &r.reference_imagery.diagnostics {
        format!(
            "全域预筛 {} 点 → 有效幅宽 {} 点（低纹理水体/平坦区 {} 点，占 {:.1}%）→ ZNCC 搜索 {} 点 → 匹配 {} 点 → RANSAC 内点 {} 点（内点率 {}）",
            d.survey_grid_points,
            d.in_swath_valid_points,
            d.low_texture_water_or_flat,
            d.low_texture_ratio_pct,
            r.reference_imagery.candidates_tested,
            r.reference_imagery.matched_tie_points,
            r.reference_imagery.ransac_inliers,
            inlier_ratio_str,
        )
    } else {
        format!(
            "候选 {} → 匹配 {} → 内点 {}（内点率 {}）",
            r.reference_imagery.candidates_tested,
            r.reference_imagery.matched_tie_points,
            r.reference_imagery.ransac_inliers,
            inlier_ratio_str,
        )
    };

    let model_label = match r.reference_imagery.transform_model.as_deref() {
        Some("affine_6p") => " · 6 参数影像空间仿射模型",
        Some("rigid_translation_2p") => " · 2 参数刚性平移模型（局部海岸/岛屿安全约束）",
        _ => "",
    };

    let mut affine_rows = String::new();
    if let Some(m) = r.reference_imagery.mss_affine {
        let _ = writeln!(
            affine_rows,
            "<tr><td>多光谱（MSS）</td><td class=\"mono\">{:+.4}</td><td class=\"mono\">{:+.6e}</td><td class=\"mono\">{:+.6e}</td><td class=\"mono\">{:+.4}</td><td class=\"mono\">{:+.6e}</td><td class=\"mono\">{:+.6e}</td></tr>",
            m[0], m[1], m[2], m[3], m[4], m[5]
        );
    }
    if let Some(p) = r.reference_imagery.pan_affine {
        let _ = writeln!(
            affine_rows,
            "<tr><td>全色（PAN）</td><td class=\"mono\">{:+.4}</td><td class=\"mono\">{:+.6e}</td><td class=\"mono\">{:+.6e}</td><td class=\"mono\">{:+.4}</td><td class=\"mono\">{:+.6e}</td><td class=\"mono\">{:+.6e}</td></tr>",
            p[0], p[1], p[2], p[3], p[4], p[5]
        );
    }
    let affine_table_html = if !affine_rows.is_empty() {
        format!(
            r#"<div class="sub-title">影像空间 RPC 仿射补偿系数（Δs = a₀ + a₁·s + a₂·l，Δl = b₀ + b₁·s + b₂·l）</div>
<div class="table-wrap">
  <table class="data-table compact">
    <thead>
      <tr><th>传感器通道</th><th>a₀ (px)</th><th>a₁</th><th>a₂</th><th>b₀ (px)</th><th>b₁</th><th>b₂</th></tr>
    </thead>
    <tbody>{affine_rows}</tbody>
  </table>
</div>"#
        )
    } else {
        String::new()
    };

    let dem_badge = if r.dem.used_external_dem {
        r#"<span class="badge tone-ok">外部实测 DEM</span>"#
    } else {
        r#"<span class="badge tone-warn">常高程平面回退</span>"#
    };

    let ref_badge = if r.reference_imagery.coregistration_applied {
        r#"<span class="badge tone-ok">自动精配准已生效</span>"#
    } else if r.reference_imagery.used_reference_imagery {
        r#"<span class="badge tone-warn">未收敛（保持原始 RPC）</span>"#
    } else {
        r#"<span class="badge tone-warn">未配置基准底图</span>"#
    };

    let total_secs = r.total_ms as f64 / 1000.0;
    let total_mpix = (r.output_dimensions[0] as f64 * r.output_dimensions[1] as f64) / 1_000_000.0;

    let html = format!(
        r#"<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>精度与溯源报告 · {scene_id}</title>
  <style>
    :root {{
      --bg: #f6f8fa;
      --surface: #ffffff;
      --surface-2: #f0f4f8;
      --border: #d0d7de;
      --text: #1f2328;
      --muted: #59636e;
      --accent: #0969da;
      --accent-soft: rgba(9, 105, 218, 0.1);
      --ok: #1a7f37;
      --ok-soft: rgba(26, 127, 55, 0.12);
      --warn: #9a6700;
      --warn-soft: rgba(154, 103, 0, 0.13);
      --before-bar: #cf222e;
      --after-bar: #1a7f37;
      --shadow: 0 1px 3px rgba(31, 35, 40, 0.06);
    }}
    html[data-theme="dark"] {{
      --bg: #0d1117;
      --surface: #161b22;
      --surface-2: #0b0f14;
      --border: #30363d;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #58a6ff;
      --accent-soft: rgba(88, 166, 255, 0.14);
      --ok: #3fb950;
      --ok-soft: rgba(63, 185, 80, 0.16);
      --warn: #d29922;
      --warn-soft: rgba(210, 153, 34, 0.18);
      --before-bar: #f85149;
      --after-bar: #3fb950;
      --shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px 16px 48px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
      font-size: 13.5px;
      line-height: 1.55;
    }}
    .page {{
      max-width: 1080px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .mono {{
      font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
      font-size: 12.5px;
    }}
    .header-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      box-shadow: var(--shadow);
      padding: 18px 22px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 14px;
    }}
    .brand-eyebrow {{
      font-size: 11.5px;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--accent);
      margin-bottom: 4px;
    }}
    h1 {{
      margin: 0;
      font-size: 20px;
      font-weight: 700;
      line-height: 1.3;
    }}
    .scene-sub {{
      margin-top: 6px;
      color: var(--muted);
      font-size: 12.5px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px 16px;
    }}
    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}
    .btn {{
      appearance: none;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      padding: 6px 12px;
      font-size: 12.5px;
      font-weight: 500;
      cursor: pointer;
    }}
    .btn:hover {{ border-color: var(--accent); color: var(--accent); }}
    .btn.primary {{
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }}
    .btn.primary:hover {{ opacity: 0.92; color: #ffffff; }}
    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 2px 9px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface-2);
    }}
    .badge.tone-ok {{ color: var(--ok); background: var(--ok-soft); border-color: transparent; }}
    .badge.tone-info {{ color: var(--accent); background: var(--accent-soft); border-color: transparent; }}
    .badge.tone-warn {{ color: var(--warn); background: var(--warn-soft); border-color: transparent; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }}
    @media (max-width: 860px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      box-shadow: var(--shadow);
      padding: 14px 16px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 12px; }}
    .kpi-val {{ font-size: 16px; font-weight: 700; line-height: 1.35; word-break: break-word; }}
    .kpi-foot {{ color: var(--muted); font-size: 11.5px; }}
    .section-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      box-shadow: var(--shadow);
      padding: 18px 22px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .section-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border);
    }}
    .section-head h2 {{
      margin: 0;
      font-size: 15px;
      font-weight: 600;
    }}
    .spatial-grid {{
      display: grid;
      grid-template-columns: minmax(260px, 360px) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }}
    @media (max-width: 820px) {{
      .spatial-grid {{ grid-template-columns: 1fr; }}
    }}
    .ql-frame {{
      border: 1px solid var(--border);
      background:
        linear-gradient(45deg, var(--surface-2) 25%, transparent 25%),
        linear-gradient(-45deg, var(--surface-2) 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, var(--surface-2) 75%),
        linear-gradient(-45deg, transparent 75%, var(--surface-2) 75%);
      background-size: 16px 16px;
      background-position: 0 0, 0 8px, 8px -8px, -8px 0;
      padding: 10px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 6px;
    }}
    .ql-mid {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      width: 100%;
    }}
    .ql-img {{
      max-width: 100%;
      max-height: 240px;
      width: auto;
      height: auto;
      object-fit: contain;
      display: block;
      margin: 0 auto;
    }}
    .ql-compass {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11px;
      color: var(--muted);
      white-space: nowrap;
    }}
    .ql-box-diagram {{
      width: 100%;
      padding: 28px 12px;
      text-align: center;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      color: var(--muted);
      display: flex;
      flex-direction: column;
      gap: 18px;
    }}
    .ql-box-mid {{ display: flex; justify-content: space-between; gap: 8px; }}
    .table-wrap {{ width: 100%; overflow-x: auto; }}
    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    .data-table th,
    .data-table td {{
      padding: 8px 11px;
      border: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    .data-table th {{
      background: var(--surface-2);
      font-weight: 600;
      width: 32%;
      color: var(--muted);
    }}
    .data-table.compact th {{ width: auto; }}
    .rmse-panel {{
      border: 1px solid var(--border);
      background: var(--surface-2);
      padding: 14px 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .rmse-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }}
    .bar-row {{ display: flex; flex-direction: column; gap: 4px; }}
    .bar-label {{
      display: flex;
      justify-content: space-between;
      font-size: 12.5px;
    }}
    .strong-ok {{ color: var(--ok); font-weight: 700; }}
    .bar-track {{
      position: relative;
      height: 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      overflow: hidden;
    }}
    .bar-fill {{ height: 100%; }}
    .bar-before {{ background: var(--before-bar); opacity: 0.78; }}
    .bar-after {{ background: var(--after-bar); }}
    .bar-marker {{
      position: absolute;
      top: 0;
      bottom: 0;
      width: 2px;
      background: var(--accent);
    }}
    .bar-legend {{ font-size: 12px; color: var(--muted); }}
    .elev-meter {{
      border: 1px solid var(--border);
      background: var(--surface-2);
      padding: 12px 16px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .elev-bar {{
      position: relative;
      height: 10px;
      background: linear-gradient(90deg, #2da44e 0%, #d29922 60%, #cf222e 100%);
      opacity: 0.85;
    }}
    .elev-pin {{
      position: absolute;
      top: -3px;
      bottom: -3px;
      width: 3px;
      background: var(--text);
    }}
    .elev-labels {{
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--muted);
    }}
    .callout {{
      padding: 10px 14px;
      border-left: 3px solid var(--accent);
      background: var(--surface-2);
      font-size: 12.8px;
      color: var(--text);
    }}
    .callout.warn {{ border-left-color: var(--warn); }}
    .sub-title {{ font-size: 13px; font-weight: 600; color: var(--muted); margin-top: 2px; }}
    details.raw-json {{
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 12px 18px;
    }}
    details.raw-json summary {{
      cursor: pointer;
      font-weight: 600;
      font-size: 13.5px;
      user-select: none;
    }}
    pre.json-view {{
      margin: 12px 0 0;
      padding: 12px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      overflow-x: auto;
      max-height: 420px;
    }}
    @media print {{
      body {{ background: #ffffff; padding: 0; font-size: 12px; }}
      .no-print {{ display: none !important; }}
      .header-card, .kpi-card, .section-card, details.raw-json {{
        box-shadow: none;
        break-inside: avoid;
      }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <header class="header-card">
      <div>
        <div class="brand-eyebrow">Cangling Spatial Data Engine · 几何精度与溯源报告</div>
        <h1 class="mono">{scene_id}</h1>
        <div class="scene-sub">
          <span>卫星 / 载荷：<strong>{sat} / {sensor}</strong></span>
          <span>成像时间（UTC）：<span class="mono">{acq}</span></span>
          <span>报告生成（UTC）：<span class="mono">{gen_at}</span></span>
        </div>
      </div>
      <div class="toolbar no-print">
        <button type="button" class="btn" id="btn-toggle-theme">深/浅色切换</button>
        <button type="button" class="btn" id="btn-copy-json">复制 JSON</button>
        <button type="button" class="btn" id="btn-dl-json">下载 JSON</button>
        <button type="button" class="btn primary" id="btn-print">打印 / 导出 PDF</button>
      </div>
    </header>

    <section class="kpi-grid">
      <div class="kpi-card">
        <span class="kpi-label">几何定位精度等级</span>
        <span class="kpi-val"><span class="badge tone-{grade_tone}">{grade_html}</span></span>
        <span class="kpi-foot mono">残差：{rmse_headline_html}</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">目标空间参考 / 分辨率</span>
        <span class="kpi-val mono">{target_crs} · {gsd:.2} m</span>
        <span class="kpi-foot mono">{w} × {h} × {bands}（{mpix:.1} MP）</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">地形高程模型（DEM）</span>
        <span class="kpi-val">{dem_short}</span>
        <span class="kpi-foot mono">{disp_kind_label} {disp_min:.1} ~ {disp_max:.1} m（均值 {disp_mean:.1} m）</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">计算引擎与覆盖面积</span>
        <span class="kpi-val mono">{area:.2} km²</span>
        <span class="kpi-foot">{backend} · {secs:.2} s</span>
      </div>
    </section>

    <section class="section-card">
      <div class="section-head">
        <h2>1. 输出影像与空间覆盖概览</h2>
        <span class="badge tone-info">{target_crs}</span>
      </div>
      <div class="spatial-grid">
        {quicklook_block}
        <div class="table-wrap">
          <table class="data-table">
            <tbody>
              <tr><th>景标识（Scene ID）</th><td class="mono">{scene_id}</td></tr>
              <tr><th>目标空间参考系（CRS）</th><td class="mono">{target_crs} (EPSG:{epsg})</td></tr>
              <tr><th>目标地面采样间隔（GSD）</th><td class="mono">{gsd:.2} m</td></tr>
              <tr><th>输出栅格维度（宽 × 高 × 波段）</th><td class="mono">{w} × {h} × {bands} px</td></tr>
              <tr><th>椭球真实覆盖面积</th><td class="mono">{area:.2} km²</td></tr>
              <tr><th>WGS84 包络框 [W, S, E, N]</th><td class="mono">[{b0:.6}, {b1:.6}, {b2:.6}, {b3:.6}]</td></tr>
              <tr><th>场景几何中心（Lon, Lat）</th><td class="mono">({center_lon:.6}°, {center_lat:.6}°)</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="section-card">
      <div class="section-head">
        <h2>2. 基准参考影像与几何精校正精度</h2>
        {ref_badge}
      </div>
      {coreg_chart_html}
      <div class="table-wrap">
        <table class="data-table">
          <tbody>
            <tr><th>基准参考底图名称</th><td class="mono">{ref_name}</td></tr>
            <tr><th>基准底图坐标系 / 分辨率</th><td class="mono">{ref_crs} / {ref_res}</td></tr>
            <tr><th>同名点匹配步长与模型</th><td class="mono">{match_step}{model_label}</td></tr>
            <tr><th>控制点筛选漏斗</th><td class="mono">{funnel_detail}</td></tr>
            {skip_reason_row_html}
            <tr><th>几何精度综合评级</th><td><span class="badge tone-{grade_tone}">{grade_html}</span></td></tr>
          </tbody>
        </table>
      </div>
      {affine_table_html}
      <div class="callout">{ref_notes}</div>
    </section>

    <section class="section-card">
      <div class="section-head">
        <h2>3. 数字高程模型（DEM）溯源与本景覆盖区地形剖面</h2>
        {dem_badge}
      </div>
      <div class="elev-meter">
        <div class="elev-labels">
          <span>本景最低海拔（正高 H）：<strong class="mono">{disp_min:.1} m</strong></span>
          <span>本景平均海拔：<strong class="mono">{disp_mean:.1} m</strong>（本景局部高差 ΔH = <span class="mono">{relief_m:.1} m</span>）</span>
          <span>本景最高海拔（正高 H）：<strong class="mono">{disp_max:.1} m</strong></span>
        </div>
        <div class="elev-bar">
          <div class="elev-pin" style="left:{mean_elev_pct:.2}%" title="本景平均海拔 {disp_mean:.1} m"></div>
        </div>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <tbody>
            <tr><th>高程数据源名称</th><td class="mono">{dem_name}</td></tr>
            <tr><th>DEM 原始坐标系 / 分辨率</th><td class="mono">{dem_crs} / {dem_res}</td></tr>
            <tr><th>本景覆盖区海拔高程（正高 H）</th><td class="mono">{dem_orth_row_html}</td></tr>
            <tr><th>RPC 归算椭球高范围（h = H + N）</th><td class="mono">{dem_ellip_row_html}</td></tr>
            <tr><th>本景局部裁剪采样网格</th><td class="mono">{dem_w} × {dem_h}（仅统计当前景 {area:.1} km² 覆盖窗口，有效覆盖 {dem_cov_html}）</td></tr>
            <tr><th>无值区回退椭球高</th><td class="mono">{dem_fb:.1} m</td></tr>
          </tbody>
        </table>
      </div>
      <div class="callout">{dem_notes}</div>
    </section>

    <section class="section-card">
      <div class="section-head">
        <h2>4. 融合、辐射增强与流水线参数</h2>
        <span class="mono" style="color:var(--muted)">{processor}</span>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <tbody>
            <tr><th>全色锐化融合算法（Pan-Sharpening）</th><td class="mono">{pan_mode:?}</td></tr>
            <tr><th>大气去雾与辐射增强（Radiometric）</th><td class="mono">{rad_mode:?}</td></tr>
            <tr><th>COG 瓦片压缩编码</th><td class="mono">{cog_comp:?}（输出真彩色 Visual COG：{emit_vis}）</td></tr>
            <tr><th>执行硬件计算后端</th><td class="mono">{backend}</td></tr>
            <tr><th>端到端处理总耗时</th><td class="mono">{secs:.2} s（{total_ms} ms）</td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <details class="raw-json">
      <summary>5. 内嵌结构化溯源元数据（JSON 原始载荷）</summary>
      <pre class="json-view mono" id="json-preview"></pre>
    </details>
  </main>

  <script id="accuracy-report-data" type="application/json">{raw_json}</script>
  <script>
    (function () {{
      var root = document.documentElement;
      if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {{
        root.setAttribute("data-theme", "dark");
      }}
      var rawEl = document.getElementById("accuracy-report-data");
      var rawText = rawEl ? rawEl.textContent : "{{}}";
      var pre = document.getElementById("json-preview");
      if (pre) pre.textContent = rawText;

      var btnTheme = document.getElementById("btn-toggle-theme");
      if (btnTheme) {{
        btnTheme.addEventListener("click", function () {{
          var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
          root.setAttribute("data-theme", next);
        }});
      }}

      var btnPrint = document.getElementById("btn-print");
      if (btnPrint) {{
        btnPrint.addEventListener("click", function () {{ window.print(); }});
      }}

      var btnCopy = document.getElementById("btn-copy-json");
      if (btnCopy && navigator.clipboard) {{
        btnCopy.addEventListener("click", function () {{
          navigator.clipboard.writeText(rawText).then(function () {{
            var old = btnCopy.textContent;
            btnCopy.textContent = "已复制 ✓";
            setTimeout(function () {{ btnCopy.textContent = old; }}, 1500);
          }});
        }});
      }}

      var btnDl = document.getElementById("btn-dl-json");
      if (btnDl) {{
        btnDl.addEventListener("click", function () {{
          var blob = new Blob([rawText], {{ type: "application/json;charset=utf-8" }});
          var url = URL.createObjectURL(blob);
          var a = document.createElement("a");
          a.href = url;
          a.download = "{scene_id_attr}_accuracy_report.json";
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(function () {{ URL.revokeObjectURL(url); }}, 1000);
        }});
      }}
    }})();
  </script>
</body>
</html>
"#,
        scene_id = escape_html(&r.scene_id),
        scene_id_attr = escape_html(&r.scene_id),
        sat = escape_html(&r.satellite_id),
        sensor = escape_html(&r.sensor_id),
        acq = escape_html(&r.acquisition_time),
        gen_at = escape_html(&r.generated_at),
        grade_tone = grade_tone,
        grade_html = escape_html(grade),
        rmse_headline_html = escape_html(&rmse_headline),
        target_crs = escape_html(&r.target_crs),
        epsg = r.target_epsg,
        gsd = r.target_gsd_m,
        w = r.output_dimensions[0],
        h = r.output_dimensions[1],
        bands = r.output_dimensions[2],
        mpix = total_mpix,
        dem_short = if r.dem.used_external_dem {
            escape_html(&r.dem.source_name)
        } else {
            "常高程平面".to_string()
        },
        disp_kind_label = escape_html(disp_kind_label),
        disp_min = disp_min,
        disp_max = disp_max,
        disp_mean = disp_mean,
        area = r.area_km2,
        backend = escape_html(&r.compute_backend_used),
        secs = total_secs,
        total_ms = r.total_ms,
        quicklook_block = quicklook_block,
        b0 = r.bbox_wgs84[0],
        b1 = r.bbox_wgs84[1],
        b2 = r.bbox_wgs84[2],
        b3 = r.bbox_wgs84[3],
        center_lon = center_lon,
        center_lat = center_lat,
        ref_badge = ref_badge,
        coreg_chart_html = coreg_chart_html,
        ref_name = escape_html(&r.reference_imagery.source_name),
        ref_crs = escape_html(r.reference_imagery.source_crs.as_deref().unwrap_or("—")),
        ref_res = r
            .reference_imagery
            .resolution_m
            .map(|v| format!("{v:.2} m"))
            .unwrap_or_else(|| "—".to_string()),
        match_step = r
            .reference_imagery
            .match_step_m
            .map(|v| format!("{v:.1} m"))
            .unwrap_or_else(|| "—".to_string()),
        model_label = escape_html(model_label),
        funnel_detail = escape_html(&funnel_detail_html),
        skip_reason_row_html = skip_reason_row_html,
        affine_table_html = affine_table_html,
        ref_notes = escape_html(&r.reference_imagery.notes),
        dem_badge = dem_badge,
        relief_m = relief_m,
        mean_elev_pct = mean_elev_pct,
        dem_name = escape_html(&r.dem.source_name),
        dem_crs = escape_html(r.dem.source_crs.as_deref().unwrap_or("—")),
        dem_res = r
            .dem
            .resolution_m
            .map(|v| format!("{v:.2} m"))
            .unwrap_or_else(|| "—".to_string()),
        dem_orth_row_html = escape_html(&match resolved_orth {
            Some((omin, omax, omean)) => format!(
                "{:.1} ~ {:.1} m（平均海拔 {:.1} m，本景高差 ΔH = {:.1} m）",
                omin,
                omax,
                omean,
                (omax - omin).max(0.0)
            ),
            None if r.dem.used_external_dem => format!(
                "{:.1} ~ {:.1} m（均值 {:.1} m · 未启用大地水准面转换）",
                r.dem.min_elevation_m, r.dem.max_elevation_m, r.dem.mean_elevation_m
            ),
            None => format!("常高程面 {:.1} m", r.dem.fallback_height_m),
        }),
        dem_ellip_row_html = escape_html(&if let Some(n_m) = r.dem.mean_geoid_undulation_m {
            format!(
                "{:.1} ~ {:.1} m（平均椭球高 {:.1} m · {}，景内平均差距 N = {:+.2} m）",
                r.dem.min_elevation_m,
                r.dem.max_elevation_m,
                r.dem.mean_elevation_m,
                if r.dem.vertical_datum.is_empty() {
                    "WGS84/CGCS2000 椭球高"
                } else {
                    &r.dem.vertical_datum
                },
                n_m
            )
        } else {
            format!(
                "{:.1} ~ {:.1} m（均值 {:.1} m · {}）",
                r.dem.min_elevation_m,
                r.dem.max_elevation_m,
                r.dem.mean_elevation_m,
                if r.dem.vertical_datum.is_empty() {
                    "WGS84/CGCS2000 椭球高"
                } else {
                    &r.dem.vertical_datum
                }
            )
        }),
        dem_w = r.dem.grid_size[0],
        dem_h = r.dem.grid_size[1],
        dem_cov_html = r
            .dem
            .valid_coverage_pct
            .map(|v| format!("{v:.1}%"))
            .unwrap_or_else(|| "—".to_string()),
        dem_fb = r.dem.fallback_height_m,
        dem_notes = escape_html(&r.dem.notes),
        processor = escape_html(&r.processor),
        pan_mode = r.pan_sharpen_mode,
        rad_mode = r.radiometric_mode,
        cog_comp = r.cog_compression,
        emit_vis = if r.emit_visual_cog { "是" } else { "否" },
        raw_json = raw_json,
    );

    Ok(html)
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn classify_accuracy_grade(coreg: &CoregistrationReport, target_gsd_m: f64) -> String {
    if !coreg.applied {
        return "未应用精校正（星载原始 RPC 定位）".to_string();
    }
    let gsd = target_gsd_m.max(0.5);
    if coreg.rmse_after_m <= gsd {
        "优秀（亚像元级，RMSE ≤ 1 GSD）".to_string()
    } else if coreg.rmse_after_m <= gsd * 2.0 {
        "良好（1~2 像元内，RMSE ≤ 2 GSD）".to_string()
    } else if coreg.rmse_after_m <= gsd * 4.0 {
        "合格（2~4 像元内）".to_string()
    } else {
        "一般（建议复核基准底图或地形 DEM 质量）".to_string()
    }
}

fn round2(v: f64) -> f64 {
    if v.is_finite() {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

fn round3(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}
