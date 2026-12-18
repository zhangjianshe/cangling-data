use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::Utc;
use gdal::Dataset;
use serde::{Deserialize, Serialize};

use crate::coregister::CoregistrationReport;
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

    let dem_prov = match inp.dem_path {
        Some(path) => {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| path.display().to_string());
            let (source_crs, resolution_m) = probe_raster_crs_and_gsd(path, center_lat);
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
                notes: "已加载外部数字高程模型（DEM）进行逐像元 RPC 地形正射纠正（双线性内插）。"
                    .to_string(),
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
            notes: format!(
                "本次处理未提供外部 DEM 文件，采用景平均高程 {:.1} m 的常高程平面执行 RPC 正射投影；山区或起伏较大区域建议配置 30m/12.5m DEM 以消除地形投影差。",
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
            let notes = if coreg.applied {
                format!(
                    "已基于基准参考影像自动提取 {} 个同名控制点并经 RANSAC 剔除粗差（保留 {} 个内点），应用影像空间仿射补偿后平面中误差由 {:.2} m（{:.2} px）收敛至 {:.2} m（{:.2} px）。",
                    coreg.matched_tie_points,
                    coreg.ransac_inliers,
                    coreg.rmse_before_m,
                    coreg.rmse_before_px,
                    coreg.rmse_after_m,
                    coreg.rmse_after_px,
                )
            } else {
                format!(
                    "已尝试与基准参考影像进行自动配准（候选点 {} / 匹配点 {} / 内点 {}），因有效控制点不足或残差未收敛，本次保持星载原始 RPC 定位未施加仿射偏移。",
                    coreg.candidates_tested, coreg.matched_tie_points, coreg.ransac_inliers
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
                rmse_before_px: Some(round3(coreg.rmse_before_px)),
                rmse_after_px: Some(round3(coreg.rmse_after_px)),
                rmse_before_m: Some(round2(coreg.rmse_before_m)),
                rmse_after_m: Some(round2(coreg.rmse_after_m)),
                mss_affine: Some([
                    coreg.mss_affine.a0,
                    coreg.mss_affine.a1,
                    coreg.mss_affine.a2,
                    coreg.mss_affine.b0,
                    coreg.mss_affine.b1,
                    coreg.mss_affine.b2,
                ]),
                pan_affine: coreg
                    .pan_affine
                    .map(|p| [p.a0, p.a1, p.a2, p.b0, p.b1, p.b2]),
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
                accuracy_grade: "未完成基准配准（沿用星载原始 RPC）".to_string(),
                notes: "已指定基准参考影像，但本次流程未产生有效配准结果。".to_string(),
            }
        }
        (None, _) => ReferenceImageryProvenance {
            used_reference_imagery: false,
            source_name: "未配置基准参考影像（星载原始 RPC 定位）".to_string(),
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
            accuracy_grade: "未做基准影像配准（星载原始 RPC 定位）".to_string(),
            notes: "本次处理未配置基准参考底图（DOM），输出几何精度取决于卫星下传的原始 RPC 有理函数模型（高分系列典型无控定位误差约 5~25 m）；如需亚像元/米级绝对定位精度，请通过 --ref-raster / GF_REF_RASTER 配置基准正射影像。".to_string(),
        },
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
        "| 景范围采样网格 | `{} × {}` |",
        r.dem.grid_size[0], r.dem.grid_size[1]
    );
    let _ = writeln!(
        md,
        "| 景内高程统计（最小 / 均值 / 最大） | `{:.1} m / {:.1} m / {:.1} m` |",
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
