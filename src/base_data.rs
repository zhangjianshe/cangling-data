use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

use gdal::Dataset;
use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};

/// Primary environment variable pointing to the external `cangling-base-data` volume/directory.
pub const ENV_BASE_DATA_DIR: &str = "CANGLING_BASE_DATA_DIR";
/// Compatibility alias environment variable for `cangling-base-data`.
pub const ENV_BASE_DATA_DIR_ALIAS: &str = "GF_BASE_DATA_DIR";
/// Default mount path inside `cangling-data` Docker / K3s containers.
pub const DEFAULT_CONTAINER_BASE_DATA_DIR: &str = "/cangling-base-data";

fn base_data_override_cell() -> &'static RwLock<Option<PathBuf>> {
    static CELL: OnceLock<RwLock<Option<PathBuf>>> = OnceLock::new();
    CELL.get_or_init(|| RwLock::new(None))
}

/// Set process-wide `cangling-base-data` directory override (e.g. from `--base-data-dir` CLI argument).
pub fn set_base_data_dir_override(path: Option<PathBuf>) {
    if let Ok(mut guard) = base_data_override_cell().write() {
        *guard = path;
    }
}

#[derive(Debug, Clone)]
pub struct RasterExtentInfo {
    pub path: PathBuf,
    pub bbox_wgs84: [f64; 4],
    pub approx_gsd_m: f64,
}

/// Registry backed by `cangling-base-data` (`CANGLING_BASE_DATA_DIR`) that automatically discovers
/// the optimal DEM chain, geoid undulation model, and overlapping reference orthophoto for a scene.
#[derive(Debug, Clone)]
pub struct BaseDataRegistry {
    pub root_dir: PathBuf,
}

impl BaseDataRegistry {
    /// Resolve the active `cangling-base-data` directory from an explicit override,
    /// `CANGLING_BASE_DATA_DIR`, `GF_BASE_DATA_DIR`, or the default container mount `/cangling-base-data`.
    pub fn resolve_root_dir(explicit: Option<&Path>) -> Option<PathBuf> {
        if let Some(p) = explicit
            && p.is_dir()
        {
            return Some(p.to_path_buf());
        }
        if let Ok(guard) = base_data_override_cell().read()
            && let Some(ref p) = *guard
            && p.is_dir()
        {
            return Some(p.clone());
        }
        for key in [ENV_BASE_DATA_DIR, ENV_BASE_DATA_DIR_ALIAS] {
            if let Ok(raw) = std::env::var(key) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    let p = PathBuf::from(trimmed);
                    if p.is_dir() {
                        return Some(p);
                    }
                }
            }
        }
        let container_default = Path::new(DEFAULT_CONTAINER_BASE_DATA_DIR);
        if container_default.is_dir() && dir_has_entries(container_default) {
            return Some(container_default.to_path_buf());
        }
        None
    }

    pub fn from_opt_or_env(explicit: Option<&Path>) -> Option<Self> {
        Self::resolve_root_dir(explicit).map(|root_dir| Self { root_dir })
    }

    /// Discover ordered DEM candidates intersecting `scene_bbox` (`[min_lon, min_lat, max_lon, max_lat]`):
    /// 1. High-resolution custom DEMs under `<base>/dem/custom/` (sorted by finest GSD)
    /// 2. China 30m Copernicus GLO-30 VRT (`<base>/dem/china_cop30.vrt`)
    /// 3. Any other user-placed `.vrt` / `.tif` directly under `<base>/dem/`
    /// 4. Global fallback ETOPO 2022 (`<base>/dem/global_etopo2022.vrt` or `<base>/dem/global-etopo2022/source/*.tif`)
    pub fn discover_dem_candidates(&self, scene_bbox: [f64; 4]) -> Vec<PathBuf> {
        let dem_root = self.root_dir.join("dem");
        if !dem_root.is_dir() {
            return Vec::new();
        }

        let mut ordered: Vec<PathBuf> = Vec::new();

        // 1. Custom local/provincial high-res DEMs (e.g. 5m / 12.5m)
        let custom_dir = dem_root.join("custom");
        if custom_dir.is_dir() {
            let mut custom_exts: Vec<RasterExtentInfo> = scan_rasters_prefer_vrt(&custom_dir, 2)
                .into_iter()
                .filter_map(|p| probe_raster_extent_wgs84(&p))
                .filter(|info| bboxes_overlap(info.bbox_wgs84, scene_bbox))
                .collect();
            custom_exts.sort_by(|a, b| {
                a.approx_gsd_m
                    .partial_cmp(&b.approx_gsd_m)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for item in custom_exts {
                push_unique_path(&mut ordered, item.path);
            }
        }

        // 2. China 30m Copernicus DEM GLO-30 VRT
        for rel in ["china_cop30.vrt", "china-cop30/china_cop30.vrt"] {
            let p = dem_root.join(rel);
            if p.is_file()
                && probe_raster_extent_wgs84(&p)
                    .is_some_and(|info| bboxes_overlap(info.bbox_wgs84, scene_bbox))
            {
                push_unique_path(&mut ordered, p);
                break;
            }
        }

        // 3. Any additional top-level VRT/GeoTIFF in `<base>/dem/` (excluding global fallback added last)
        let mut extra_top: Vec<RasterExtentInfo> = list_direct_rasters(&dem_root)
            .into_iter()
            .filter(|p| {
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                name != "china_cop30.vrt" && !name.contains("etopo")
            })
            .filter_map(|p| probe_raster_extent_wgs84(&p))
            .filter(|info| bboxes_overlap(info.bbox_wgs84, scene_bbox))
            .collect();
        extra_top.sort_by(|a, b| {
            a.approx_gsd_m
                .partial_cmp(&b.approx_gsd_m)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for item in extra_top {
            push_unique_path(&mut ordered, item.path);
        }

        // 4. Global ETOPO 2022 fallback
        for rel in [
            "global_etopo2022.vrt",
            "global-etopo2022/global_etopo2022.vrt",
            "global-etopo2022/source/ETOPO_2022_v1_60s_N90W180_surface.tif",
        ] {
            let p = dem_root.join(rel);
            if p.is_file() {
                push_unique_path(&mut ordered, p);
                break;
            }
        }

        ordered
    }

    /// Returns `true` if `<base>/ref/` contains at least one `.vrt`/`.tif` reference dataset.
    pub fn has_any_ref_rasters(&self) -> bool {
        let ref_root = self.root_dir.join("ref");
        ref_root.is_dir() && !scan_rasters_prefer_vrt(&ref_root, 2).is_empty()
    }

    /// Select the highest-quality overlapping reference orthophoto from `<base>/ref/` for `scene_bbox`.
    /// Requires at least 5% spatial overlap with the scene bounding box, ranking candidates by
    /// effective spatial coverage and finest ground resolution (GSD).
    pub fn select_best_ref_raster(&self, scene_bbox: [f64; 4]) -> Option<PathBuf> {
        let ref_root = self.root_dir.join("ref");
        if !ref_root.is_dir() {
            return None;
        }

        let scene_area = bbox_area_deg2(scene_bbox).max(1e-9);
        let mut candidates: Vec<(RasterExtentInfo, f64)> = scan_rasters_prefer_vrt(&ref_root, 2)
            .into_iter()
            .filter_map(|p| probe_raster_extent_wgs84(&p))
            .filter_map(|info| {
                let inter = bbox_intersection_area_deg2(info.bbox_wgs84, scene_bbox);
                let ratio = (inter / scene_area).clamp(0.0, 1.0);
                if ratio >= 0.05 {
                    Some((info, ratio))
                } else {
                    None
                }
            })
            .collect();

        if candidates.is_empty() {
            return None;
        }

        // Prefer adequate coverage (>= 50% treated as full-tier coverage) and finest GSD
        candidates.sort_by(|(a_info, a_cov), (b_info, b_cov)| {
            let a_full = *a_cov >= 0.50;
            let b_full = *b_cov >= 0.50;
            match (a_full, b_full) {
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                _ => a_info
                    .approx_gsd_m
                    .partial_cmp(&b_info.approx_gsd_m)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        b_cov
                            .partial_cmp(a_cov)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    }),
            }
        });

        candidates.into_iter().next().map(|(info, _)| info.path)
    }

    /// Locate the best available geoid undulation grid (`EGM2008` 2.5' preferred, `EGM96` 15' fallback)
    /// from `CANGLING_GEOID_PATH`, `<base>/geoid/`, or standard PROJ system directories.
    pub fn discover_geoid_grid(explicit_base_dir: Option<&Path>) -> Option<PathBuf> {
        for key in ["CANGLING_GEOID_PATH", "GF_GEOID_PATH"] {
            if let Ok(raw) = std::env::var(key) {
                let t = raw.trim();
                if !t.is_empty() {
                    let p = PathBuf::from(t);
                    if p.is_file() {
                        return Some(p);
                    }
                }
            }
        }

        if let Some(base) = Self::resolve_root_dir(explicit_base_dir) {
            let geoid_dir = base.join("geoid");
            for preferred in [
                "us_nga_egm08_25.tif",
                "egm08_25.gtx",
                "us_nga_egm96_15.tif",
                "egm96_15.gtx",
            ] {
                let p = geoid_dir.join(preferred);
                if p.is_file() {
                    return Some(p);
                }
            }
            if let Ok(entries) = fs::read_dir(&geoid_dir) {
                let mut extras: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| is_geoid_or_raster_file(p))
                    .collect();
                extras.sort();
                if let Some(first) = extras.into_iter().next() {
                    return Some(first);
                }
            }
        }

        for sys_path in [
            "/usr/local/share/proj/us_nga_egm08_25.tif",
            "/usr/share/proj/us_nga_egm08_25.tif",
            "/usr/local/share/proj/egm96_15.gtx",
            "/usr/share/proj/egm96_15.gtx",
        ] {
            let p = Path::new(sys_path);
            if p.is_file() {
                return Some(p.to_path_buf());
            }
        }

        None
    }
}

/// Probe a GDAL raster or VRT header to compute its WGS84 bounding box and approximate GSD in meters.
pub fn probe_raster_extent_wgs84(path: &Path) -> Option<RasterExtentInfo> {
    let ds = Dataset::open(path).ok()?;
    let (w, h) = ds.raster_size();
    if w < 2 || h < 2 {
        return None;
    }
    let gt = ds.geo_transform().ok()?;
    let mut srs_opt = ds.spatial_ref().ok();
    if let Some(ref mut srs) = srs_opt {
        srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    }

    let is_geo = match &srs_opt {
        Some(srs) => srs.is_geographic() && gt[2].abs() < 1e-12 && gt[4].abs() < 1e-12,
        None => gt[2].abs() < 1e-12 && gt[4].abs() < 1e-12 && gt[0].abs() <= 180.5,
    };

    if is_geo {
        let x0 = gt[0];
        let x1 = gt[0] + (w as f64) * gt[1];
        let y0 = gt[3];
        let y1 = gt[3] + (h as f64) * gt[5];
        let min_lon = x0.min(x1);
        let max_lon = x0.max(x1);
        let min_lat = y0.min(y1);
        let max_lat = y0.max(y1);
        let center_lat = 0.5 * (min_lat + max_lat);
        let cos_lat = center_lat.to_radians().cos().abs().max(0.05);
        let approx_gsd_m = 0.5 * (gt[1].abs() * 111_320.0 * cos_lat + gt[5].abs() * 110_574.0);
        return Some(RasterExtentInfo {
            path: path.to_path_buf(),
            bbox_wgs84: [min_lon, min_lat, max_lon, max_lat],
            approx_gsd_m: approx_gsd_m.max(0.05),
        });
    }

    let srs = srs_opt?;
    let mut wgs84 = SpatialRef::from_epsg(4326).ok()?;
    wgs84.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    let ct = CoordTransform::new(&srs, &wgs84).ok()?;

    let sample_uv = [
        (0.0, 0.0),
        (0.5, 0.0),
        (1.0, 0.0),
        (1.0, 0.5),
        (1.0, 1.0),
        (0.5, 1.0),
        (0.0, 1.0),
        (0.0, 0.5),
        (0.5, 0.5),
    ];
    let mut xs = Vec::with_capacity(sample_uv.len());
    let mut ys = Vec::with_capacity(sample_uv.len());
    let mut zs = vec![0.0_f64; sample_uv.len()];
    for (u, v) in sample_uv {
        let px = u * (w as f64);
        let py = v * (h as f64);
        xs.push(gt[0] + px * gt[1] + py * gt[2]);
        ys.push(gt[3] + px * gt[4] + py * gt[5]);
    }
    ct.transform_coords(&mut xs, &mut ys, &mut zs).ok()?;

    let min_lon = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let max_lon = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_lat = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let max_lat = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !min_lon.is_finite() || !max_lon.is_finite() || !min_lat.is_finite() || !max_lat.is_finite()
    {
        return None;
    }
    let approx_gsd_m = 0.5 * (gt[1].hypot(gt[2]) + gt[4].hypot(gt[5]));

    Some(RasterExtentInfo {
        path: path.to_path_buf(),
        bbox_wgs84: [min_lon, min_lat, max_lon, max_lat],
        approx_gsd_m: approx_gsd_m.max(0.05),
    })
}

fn dir_has_entries(dir: &Path) -> bool {
    fs::read_dir(dir)
        .ok()
        .and_then(|mut it| it.next())
        .is_some()
}

fn push_unique_path(vec: &mut Vec<PathBuf>, p: PathBuf) {
    if !vec.iter().any(|existing| existing == &p) {
        vec.push(p);
    }
}

fn is_vrt_file(p: &Path) -> bool {
    p.is_file()
        && p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("vrt"))
}

fn is_raster_file(p: &Path) -> bool {
    p.is_file()
        && p.extension().and_then(|s| s.to_str()).is_some_and(|ext| {
            ext.eq_ignore_ascii_case("vrt")
                || ext.eq_ignore_ascii_case("tif")
                || ext.eq_ignore_ascii_case("tiff")
        })
}

fn is_geoid_or_raster_file(p: &Path) -> bool {
    p.is_file()
        && p.extension().and_then(|s| s.to_str()).is_some_and(|ext| {
            ext.eq_ignore_ascii_case("tif")
                || ext.eq_ignore_ascii_case("tiff")
                || ext.eq_ignore_ascii_case("gtx")
        })
}

fn list_direct_rasters(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_raster_file(p))
        .collect();
    files.sort();
    files
}

/// Scan a directory up to `max_depth` for `.vrt` / `.tif` / `.tiff` datasets.
/// If a directory contains one or more `.vrt` mosaics, prefers those `.vrt` files and skips
/// descending into raw tile subdirectories (`source/`, `tiles/`) under that directory.
fn scan_rasters_prefer_vrt(dir: &Path, max_depth: usize) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut vrts = Vec::new();
    let mut tifs = Vec::new();
    let mut subdirs = Vec::new();

    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if name != "source" && name != "tiles" {
                subdirs.push(p);
            }
        } else if is_vrt_file(&p) {
            vrts.push(p);
        } else if is_raster_file(&p) {
            tifs.push(p);
        }
    }

    vrts.sort();
    tifs.sort();
    subdirs.sort();

    let mut out = if !vrts.is_empty() { vrts } else { tifs };
    if max_depth > 0 {
        for sub in subdirs {
            out.extend(scan_rasters_prefer_vrt(&sub, max_depth - 1));
        }
    }
    out
}

pub fn bboxes_overlap(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]
}

fn bbox_area_deg2(b: [f64; 4]) -> f64 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

fn bbox_intersection_area_deg2(a: [f64; 4], b: [f64; 4]) -> f64 {
    let dx = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let dy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    dx * dy
}
