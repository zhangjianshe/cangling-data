use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use flate2::read::GzDecoder;
use gdal::Dataset;
use serde::{Deserialize, Serialize};
use tar::Archive;
use tempfile::TempDir;
use zip::ZipArchive;

use crate::rpc::RpcModel;
use crate::xml_meta::GaofenXmlMetadata;

const MAX_EXTRACTED_BYTES: u64 = 64 * 1024 * 1024 * 1024; // 64 GiB safety cap

/// Discovered sensor raster (MSS or PAN) paired with its RPC00B camera model and optional XML.
#[derive(Debug, Clone)]
pub struct SensorBundle {
    pub raster_path: PathBuf,
    pub rpc_path: Option<PathBuf>,
    pub xml_path: Option<PathBuf>,
    pub width: usize,
    pub height: usize,
    pub band_count: usize,
    pub rpc: RpcModel,
}

/// Unpacked & validated Gaofen L1A scene ready for preprocessing.
pub struct DiscoveredScene {
    pub scene_name: String,
    pub root_dir: PathBuf,
    pub mss: SensorBundle,
    pub pan: Option<SensorBundle>,
    pub metadata: GaofenXmlMetadata,
    _temp_guard: Option<TempDir>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneProbeReport {
    pub scene_name: String,
    pub satellite_id: String,
    pub sensor_id: String,
    pub product_level: String,
    pub acquisition_time: String,
    pub mss_raster: String,
    pub mss_dimensions: [usize; 2],
    pub mss_bands: usize,
    pub pan_raster: Option<String>,
    pub pan_dimensions: Option<[usize; 2]>,
    pub target_gsd_m: f64,
    pub bbox_wgs84: [f64; 4],
    pub area_km2: f64,
}

impl DiscoveredScene {
    /// Open either a scene directory or a `.tar.gz` / `.tgz` / `.tar` / `.zip` package.
    pub fn open(input: &Path) -> Result<Self> {
        if !input.exists() {
            bail!("input scene path does not exist: {}", input.display());
        }

        let is_single_raster = input.is_file()
            && input.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("tif")
                    || e.eq_ignore_ascii_case("tiff")
                    || e.eq_ignore_ascii_case("jp2")
            });

        let (root_dir, temp_guard, single_file_filter) = if input.is_dir() {
            (input.to_path_buf(), None, None)
        } else if is_single_raster {
            (
                input
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf(),
                None,
                Some(input.to_path_buf()),
            )
        } else if is_tar_gz_path(input) {
            let temp = tempfile::Builder::new()
                .prefix("cangling-gf-unpack-")
                .tempdir()
                .context("failed to create temporary extraction directory")?;
            let file = File::open(input)
                .with_context(|| format!("failed to open archive {}", input.display()))?;
            let gz = GzDecoder::new(BufReader::new(file));
            safe_unpack_tar(Archive::new(gz), temp.path())?;
            (temp.path().to_path_buf(), Some(temp), None)
        } else if input
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("tar"))
        {
            let temp = tempfile::Builder::new()
                .prefix("cangling-gf-unpack-")
                .tempdir()
                .context("failed to create temporary extraction directory")?;
            let file = File::open(input)
                .with_context(|| format!("failed to open tar archive {}", input.display()))?;
            safe_unpack_tar(Archive::new(BufReader::new(file)), temp.path())?;
            (temp.path().to_path_buf(), Some(temp), None)
        } else if is_zip_path(input) {
            let temp = tempfile::Builder::new()
                .prefix("cangling-gf-unpack-")
                .tempdir()
                .context("failed to create temporary extraction directory")?;
            let file = File::open(input)
                .with_context(|| format!("failed to open zip archive {}", input.display()))?;
            safe_unpack_zip(file, temp.path())?;
            (temp.path().to_path_buf(), Some(temp), None)
        } else {
            bail!(
                "unsupported scene input {}: expected directory, .tif/.tiff/.jp2, .tar.gz, .tgz, .tar, or .zip",
                input.display()
            );
        };

        let mut all_files = Vec::new();
        if let Some(only_raster) = &single_file_filter {
            all_files.push(only_raster.clone());
            // Also check sibling .rpb/.xml files next to single raster
            if let Ok(entries) = fs::read_dir(&root_dir) {
                for e in entries.flatten() {
                    let p = e.path();
                    if p != *only_raster
                        && p.is_file()
                        && p.extension().and_then(|x| x.to_str()).is_some_and(|x| {
                            x.eq_ignore_ascii_case("rpb")
                                || x.eq_ignore_ascii_case("rpc")
                                || x.eq_ignore_ascii_case("xml")
                                || x.eq_ignore_ascii_case("txt")
                        })
                    {
                        all_files.push(p);
                    }
                }
            }
        } else {
            collect_files_recursive(&root_dir, &mut all_files)?;
        }

        let mut tiffs: Vec<PathBuf> = all_files
            .iter()
            .filter(|p| {
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                (name.ends_with(".tiff") || name.ends_with(".tif") || name.ends_with(".jp2"))
                    && !name.contains("thumb")
                    && !name.contains("browse")
                    && !name.contains("quicklook")
                    && !name.contains("preview")
            })
            .cloned()
            .collect();
        tiffs.sort();

        if tiffs.is_empty() {
            bail!(
                "no GeoTIFF/TIFF imagery files found inside {}",
                input.display()
            );
        }

        // Classify rasters into MSS (multi-band >= 3 or *-MSS* / *-WFV* / *-MUX* / *-BWDMUX*)
        // and PAN (1-band *-PAN* / *-BWDPAN* / *-BWD* / *-FWD*).
        // Multi-band check MUST precede `-BWD` substring matching, otherwise GF7 `*-BWDMUX.tiff`
        // would be misclassified as PAN and leave `mss_candidates` empty.
        let mut mss_candidates = Vec::new();
        let mut pan_candidates = Vec::new();

        for tif in &tiffs {
            let stem_upper = file_stem_upper(tif);
            let ds = Dataset::open(tif)
                .with_context(|| format!("failed to open raster {}", tif.display()))?;
            let (w, h) = ds.raster_size();
            let bands = ds.raster_count();
            if bands >= 3
                || stem_upper.contains("-MSS")
                || stem_upper.contains("_MSS")
                || stem_upper.contains("-MUX")
                || stem_upper.contains("_MUX")
                || stem_upper.ends_with("MUX")
                || stem_upper.contains("-WFV")
            {
                mss_candidates.push((tif.clone(), w, h, bands));
            } else if bands == 1 {
                // Single-band rasters (*-PAN* / *-BWDPAN* / *-BWD* / *-FWD* / standalone PAN)
                pan_candidates.push((tif.clone(), w, h, bands));
            } else {
                mss_candidates.push((tif.clone(), w, h, bands));
            }
        }

        // Fallback if scene only contains a single 1-band image (e.g. standalone PAN scene)
        if mss_candidates.is_empty()
            && let Some(pan_only) = pan_candidates.pop()
        {
            mss_candidates.push(pan_only);
        }

        let (mss_path, mss_w, mss_h, mss_bands) =
            mss_candidates.into_iter().next().ok_or_else(|| {
                anyhow!(
                    "failed to identify primary MSS raster in {}",
                    input.display()
                )
            })?;

        let mss = build_sensor_bundle(&mss_path, mss_w, mss_h, mss_bands, &all_files)?;

        let pan =
            if let Some((pan_path, pan_w, pan_h, pan_bands)) = pan_candidates.into_iter().next() {
                // Only keep PAN when its spatial pixel dimensions exceed MSS
                if pan_w > mss_w && pan_h > mss_h {
                    Some(build_sensor_bundle(
                        &pan_path, pan_w, pan_h, pan_bands, &all_files,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };

        let mss_stem = mss_path.file_stem().and_then(|s| s.to_str());
        let metadata = if let Some(xml_path) = mss
            .xml_path
            .as_ref()
            .or_else(|| pan.as_ref().and_then(|p| p.xml_path.as_ref()))
        {
            GaofenXmlMetadata::from_xml_file(xml_path)?
        } else {
            default_metadata_without_xml(mss_stem)
        };

        let scene_name = strip_sensor_suffix(
            metadata
                .product_id
                .as_deref()
                .or(mss_stem)
                .unwrap_or("GF_SCENE"),
        );

        Ok(Self {
            scene_name,
            root_dir,
            mss,
            pan,
            metadata,
            _temp_guard: temp_guard,
        })
    }

    pub fn probe_report(&self) -> Result<SceneProbeReport> {
        let primary_bundle = self.pan.as_ref().unwrap_or(&self.mss);
        let fp = primary_bundle.rpc.estimate_footprint_and_bbox(
            primary_bundle.width,
            primary_bundle.height,
            self.metadata.avg_terrain_height_m,
        )?;
        let target_gsd_m = self
            .metadata
            .default_target_gsd_m(self.pan.is_some(), fp.estimated_gsd_m);

        Ok(SceneProbeReport {
            scene_name: self.scene_name.clone(),
            satellite_id: self.metadata.satellite_id.clone(),
            sensor_id: self.metadata.sensor_id.clone(),
            product_level: self.metadata.product_level.clone(),
            acquisition_time: self.metadata.acquisition_time.to_rfc3339(),
            mss_raster: self
                .mss
                .raster_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_string(),
            mss_dimensions: [self.mss.width, self.mss.height],
            mss_bands: self.mss.band_count,
            pan_raster: self.pan.as_ref().map(|p| {
                p.raster_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default()
                    .to_string()
            }),
            pan_dimensions: self.pan.as_ref().map(|p| [p.width, p.height]),
            target_gsd_m,
            bbox_wgs84: fp.bbox,
            area_km2: fp.area_km2,
        })
    }
}

fn build_sensor_bundle(
    raster_path: &Path,
    width: usize,
    height: usize,
    band_count: usize,
    all_files: &[PathBuf],
) -> Result<SensorBundle> {
    let stem = raster_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let stem_lower = stem.to_ascii_lowercase();

    let rpc_path = all_files.iter().find(|p| {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        name == format!("{stem_lower}.rpb")
            || name == format!("{stem_lower}.rpc")
            || name == format!("{stem_lower}_rpc.txt")
    });

    let xml_path = all_files.iter().find(|p| {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        name == format!("{stem_lower}.xml") && !name.ends_with(".aux.xml")
    });

    let rpc = if let Some(sidecar) = rpc_path {
        RpcModel::from_sidecar_file(sidecar)?
    } else {
        let ds = Dataset::open(raster_path)?;
        if let Some(gdal_rpc) = RpcModel::from_gdal_dataset(&ds)? {
            gdal_rpc
        } else if let Some(georef_rpc) = RpcModel::from_georeferenced_dataset(&ds)? {
            georef_rpc
        } else {
            return Err(anyhow!(
                "missing RPC00B model (.rpb, _rpc.txt, GDAL RPC domain, or projected CRS) for {}",
                raster_path.display()
            ));
        }
    };

    Ok(SensorBundle {
        raster_path: raster_path.to_path_buf(),
        rpc_path: rpc_path.cloned(),
        xml_path: xml_path.cloned(),
        width,
        height,
        band_count,
        rpc,
    })
}

fn default_metadata_without_xml(stem: Option<&str>) -> GaofenXmlMetadata {
    let synthetic_xml = "<ProductMetaData><ProductLevel>LEVEL1A</ProductLevel></ProductMetaData>";
    GaofenXmlMetadata::parse_xml_str(synthetic_xml, stem).expect("static XML fallback parses")
}

fn strip_sensor_suffix(raw: &str) -> String {
    for suffix in [
        "-BWDMUX", "-BWDPAN", "-FWDMUX", "-FWDPAN", "-MSS1", "-MSS2", "-MSS", "-PAN1", "-PAN2",
        "-PAN", "-MUX", "-WFV1", "-WFV2", "-WFV3", "-WFV4", "-BWD", "-FWD",
    ] {
        if let Some(stripped) = raw.strip_suffix(suffix) {
            return stripped.to_string();
        }
    }
    raw.to_string()
}

fn is_tar_gz_path(path: &Path) -> bool {
    let lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    lower.ends_with(".tar.gz") || lower.ends_with(".tgz")
}

fn is_zip_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
}

fn safe_unpack_zip(file: File, dest: &Path) -> Result<()> {
    let mut archive =
        ZipArchive::new(BufReader::new(file)).context("failed to open zip central directory")?;
    let mut total_bytes = 0u64;
    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .with_context(|| format!("corrupt zip entry at index {idx}"))?;
        if entry.is_symlink() {
            bail!("refusing to extract symbolic link inside zip archive");
        }
        let Some(rel_path) = entry.enclosed_name() else {
            bail!("refusing unsafe zip entry path: {}", entry.name());
        };
        let out_path = dest.join(&rel_path);
        if entry.is_dir() {
            fs::create_dir_all(&out_path)?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let remaining = MAX_EXTRACTED_BYTES.saturating_sub(total_bytes);
        let mut out_file = File::create(&out_path)
            .with_context(|| format!("failed to create unpacked file {}", out_path.display()))?;
        let mut limited = (&mut entry).take(remaining.saturating_add(1));
        let written = std::io::copy(&mut limited, &mut out_file)
            .with_context(|| format!("failed to unpack zip entry {}", out_path.display()))?;
        total_bytes = total_bytes.saturating_add(written);
        if total_bytes > MAX_EXTRACTED_BYTES {
            bail!(
                "zip archive exceeds maximum allowed uncompressed size ({MAX_EXTRACTED_BYTES} bytes)"
            );
        }
    }
    Ok(())
}

fn file_stem_upper(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_uppercase()
}

fn safe_unpack_tar<R: std::io::Read>(mut archive: Archive<R>, dest: &Path) -> Result<()> {
    let mut total_bytes = 0u64;
    for entry_res in archive.entries().context("failed to read tar entries")? {
        let mut entry = entry_res.context("corrupt tar entry")?;
        let entry_type = entry.header().entry_type();
        if entry_type.is_symlink() || entry_type.is_hard_link() {
            bail!("refusing to extract symbolic or hard link inside scene archive");
        }
        if !entry_type.is_file() && !entry_type.is_dir() {
            continue;
        }

        let rel_path = entry
            .path()
            .context("invalid UTF-8/path in tar entry")?
            .into_owned();
        if rel_path.is_absolute()
            || rel_path.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            bail!("refusing unsafe archive path: {}", rel_path.display());
        }

        total_bytes = total_bytes.saturating_add(entry.size());
        if total_bytes > MAX_EXTRACTED_BYTES {
            bail!(
                "archive exceeds maximum allowed uncompressed size ({MAX_EXTRACTED_BYTES} bytes)"
            );
        }

        let out_path = dest.join(&rel_path);
        if entry_type.is_dir() {
            fs::create_dir_all(&out_path)?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)?;
            }
            entry
                .unpack(&out_path)
                .with_context(|| format!("failed to unpack {}", out_path.display()))?;
        }
    }
    Ok(())
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in
        fs::read_dir(dir).with_context(|| format!("failed to read directory {}", dir.display()))?
    {
        let entry = entry?;
        let p = entry.path();
        let ft = entry.file_type()?;
        if ft.is_dir() {
            collect_files_recursive(&p, out)?;
        } else if ft.is_file() || (ft.is_symlink() && p.is_file()) {
            out.push(p);
        }
    }
    Ok(())
}
