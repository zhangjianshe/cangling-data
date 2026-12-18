use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::{DateTime, NaiveDateTime, TimeZone, Utc};
use roxmltree::Document;
use serde::{Deserialize, Serialize};

/// Standardized Gaofen scene metadata parsed from CRESDA `*.xml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaofenXmlMetadata {
    pub satellite_id: String,
    pub sensor_id: String,
    pub scene_id: Option<String>,
    pub product_id: Option<String>,
    pub product_level: String,
    pub acquisition_time: DateTime<Utc>,
    pub start_datetime: Option<DateTime<Utc>>,
    pub end_datetime: Option<DateTime<Utc>>,
    pub cloud_cover: Option<f64>,
    pub off_nadir: Option<f64>,
    pub sun_azimuth: Option<f64>,
    pub sun_elevation: Option<f64>,
    pub nominal_gsd_m: Option<f64>,
    pub avg_terrain_height_m: f64,
    /// Optional 4 corners `[[lon, lat]; 4]` (TL, TR, BR, BL) from XML
    pub xml_corners: Option<[[f64; 2]; 4]>,
}

impl GaofenXmlMetadata {
    pub fn from_xml_file(path: &Path) -> Result<Self> {
        let raw_bytes = fs::read(path)
            .with_context(|| format!("failed to read Gaofen XML metadata {}", path.display()))?;
        // CRESDA XMLs are usually UTF-8, occasionally GBK-declared ASCII tags; lossy UTF-8 preserves all ASCII tag values
        let xml_str = String::from_utf8_lossy(&raw_bytes);
        Self::parse_xml_str(&xml_str, path.file_stem().and_then(|s| s.to_str()))
    }

    pub fn parse_xml_str(xml_str: &str, fallback_stem: Option<&str>) -> Result<Self> {
        let doc = Document::parse(xml_str).context("failed to parse XML DOM")?;

        let find_tag = |candidates: &[&str]| -> Option<String> {
            for candidate in candidates {
                for node in doc.descendants() {
                    if node.is_element()
                        && node.tag_name().name().eq_ignore_ascii_case(candidate)
                        && let Some(text) = node.text()
                    {
                        let trimmed = text.trim();
                        if !trimmed.is_empty() {
                            return Some(trimmed.to_string());
                        }
                    }
                }
            }
            None
        };

        let find_f64 = |candidates: &[&str]| -> Option<f64> {
            find_tag(candidates).and_then(|s| s.parse::<f64>().ok())
        };

        let satellite_id = find_tag(&["SatelliteID", "Satellite", "Mission"])
            .or_else(|| infer_satellite_from_stem(fallback_stem))
            .unwrap_or_else(|| "GF".to_string());

        let sensor_id = find_tag(&["SensorID", "Sensor", "Instrument"])
            .or_else(|| infer_sensor_from_stem(fallback_stem))
            .unwrap_or_else(|| "PMS".to_string());

        let scene_id = find_tag(&["SceneID", "RawSceneID"]);
        let product_id =
            find_tag(&["ProductID", "OrderID"]).or_else(|| fallback_stem.map(ToString::to_string));
        let product_level =
            find_tag(&["ProductLevel", "Level"]).unwrap_or_else(|| "LEVEL1A".to_string());

        let start_datetime =
            find_tag(&["StartTime", "ImagingStartTime"]).and_then(|s| parse_gaofen_utc_time(&s));
        let end_datetime = find_tag(&["EndTime", "ImagingStopTime", "StopTime"])
            .and_then(|s| parse_gaofen_utc_time(&s));
        let acquisition_time = find_tag(&["CenterTime", "ReceiveTime", "ProduceTime"])
            .and_then(|s| parse_gaofen_utc_time(&s))
            .or(start_datetime)
            .or_else(|| infer_date_from_stem(fallback_stem))
            .unwrap_or_else(Utc::now);

        let cloud_cover = find_f64(&["CloudPercent", "CloudCover"]).map(|v| v.clamp(0.0, 100.0));
        let roll = find_f64(&["RollViewingAngle", "RollSatelliteAngle", "ViewAngle"]);
        let pitch = find_f64(&["PitchViewingAngle", "PitchSatelliteAngle"]);
        let off_nadir = match (roll, pitch) {
            (Some(r), Some(p)) => Some((r * r + p * p).sqrt()),
            (Some(r), None) => Some(r.abs()),
            (None, Some(p)) => Some(p.abs()),
            (None, None) => None,
        };

        let sun_azimuth = find_f64(&["SolarAzimuth", "SunAzimuth"]);
        let sun_elevation = find_f64(&["SolarElevation", "SunElevation"]).or_else(|| {
            find_f64(&["SolarZenith", "SunZenith"]).map(|z| (90.0 - z).clamp(-90.0, 90.0))
        });

        let nominal_gsd_m = find_f64(&["ImageGSD", "PixelSpacing", "Resolution"]);
        let avg_terrain_height_m =
            find_f64(&["AverageAltitude", "CenterAltitude", "MeanHeight"]).unwrap_or(150.0);

        let xml_corners = match (
            find_f64(&["TopLeftLongitude"]),
            find_f64(&["TopLeftLatitude"]),
            find_f64(&["TopRightLongitude"]),
            find_f64(&["TopRightLatitude"]),
            find_f64(&["BottomRightLongitude"]),
            find_f64(&["BottomRightLatitude"]),
            find_f64(&["BottomLeftLongitude"]),
            find_f64(&["BottomLeftLatitude"]),
        ) {
            (
                Some(tl_lon),
                Some(tl_lat),
                Some(tr_lon),
                Some(tr_lat),
                Some(br_lon),
                Some(br_lat),
                Some(bl_lon),
                Some(bl_lat),
            ) => Some([
                [tl_lon, tl_lat],
                [tr_lon, tr_lat],
                [br_lon, br_lat],
                [bl_lon, bl_lat],
            ]),
            _ => None,
        };

        Ok(Self {
            satellite_id,
            sensor_id,
            scene_id,
            product_id,
            product_level,
            acquisition_time,
            start_datetime,
            end_datetime,
            cloud_cover,
            off_nadir,
            sun_azimuth,
            sun_elevation,
            nominal_gsd_m,
            avg_terrain_height_m,
            xml_corners,
        })
    }

    /// Infer recommended target output GSD in meters when `--target-gsd` is not specified.
    pub fn default_target_gsd_m(&self, has_pan: bool, rpc_estimated_gsd_m: f64) -> f64 {
        if !has_pan
            && let Some(gsd) = self.nominal_gsd_m
            && gsd > 0.05
        {
            return gsd;
        }
        let sat = self.satellite_id.to_ascii_uppercase();
        let sensor = self.sensor_id.to_ascii_uppercase();
        if sat.starts_with("GF2") {
            return if has_pan { 0.8 } else { 3.2 };
        }
        if sat.starts_with("GF7") {
            return if has_pan { 0.65 } else { 2.6 };
        }
        if sat.starts_with("GF1") || sat.starts_with("GF6") {
            if sensor.contains("WFV") {
                return 16.0;
            }
            return if has_pan { 2.0 } else { 8.0 };
        }
        rpc_estimated_gsd_m
    }
}

pub fn parse_gaofen_utc_time(raw: &str) -> Option<DateTime<Utc>> {
    let s = raw.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Some(dt.with_timezone(&Utc));
    }
    for fmt in [
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S%.f",
        "%Y/%m/%d %H:%M:%S",
        "%Y%m%d%H%M%S",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(s, fmt) {
            return Some(Utc.from_utc_datetime(&naive));
        }
    }
    None
}

fn infer_satellite_from_stem(stem: Option<&str>) -> Option<String> {
    let stem = stem?;
    let first = stem.split('_').next()?;
    if first.to_ascii_uppercase().starts_with("GF") {
        Some(first.to_ascii_uppercase())
    } else {
        None
    }
}

fn infer_sensor_from_stem(stem: Option<&str>) -> Option<String> {
    let stem = stem?;
    let parts: Vec<&str> = stem.split('_').collect();
    if parts.len() >= 2 {
        Some(parts[1].to_ascii_uppercase())
    } else {
        None
    }
}

fn infer_date_from_stem(stem: Option<&str>) -> Option<DateTime<Utc>> {
    let stem = stem?;
    for token in stem.split(['_', '-']) {
        if token.len() == 8 && token.chars().all(|c| c.is_ascii_digit()) {
            let candidate = format!("{token}000000");
            if let Some(dt) = parse_gaofen_utc_time(&candidate) {
                return Some(dt);
            }
        }
    }
    None
}
