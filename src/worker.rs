use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tracing::{error, info, warn};
use uuid::Uuid;

use crate::gpu::list_gpu_adapters;
use crate::kernel_types::{CogCompression, ComputeDevicePreference, PanSharpenMode};
use crate::pipeline::{PreprocessConfig, PreprocessReport, ProgressEvent, run_preprocess_pipeline};
use crate::radiometric::RadiometricMode;

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    pub coordinator_url: String,
    pub worker_id: String,
    pub auth_token: Option<String>,
    pub device: ComputeDevicePreference,
    pub work_dir: PathBuf,
    pub default_dem_path: Option<PathBuf>,
    pub default_ref_raster_path: Option<PathBuf>,
    pub poll_interval_ms: u64,
    pub tile_size: usize,
    pub once: bool,
}

#[derive(Debug, Clone, Serialize)]
struct ClaimTaskRequest {
    worker_id: String,
    hostname: String,
    gpu_adapters: Vec<String>,
    device_preference: ComputeDevicePreference,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ClaimedPreprocessJob {
    pub job_id: String,
    pub input_path: PathBuf,
    pub output_dir: PathBuf,
    pub dem_path: Option<PathBuf>,
    pub ref_raster_path: Option<PathBuf>,
    #[serde(default = "default_pan_mode")]
    pub pan_sharpen: PanSharpenMode,
    #[serde(default = "default_rad_mode")]
    pub radiometric: RadiometricMode,
    #[serde(default)]
    pub cog_compression: CogCompression,
    #[serde(default = "default_target_crs")]
    pub target_crs: String,
    pub target_gsd_m: Option<f64>,
    #[serde(default = "default_true")]
    pub emit_visual_cog: bool,
}

fn default_target_crs() -> String {
    "EPSG:4490".to_string()
}

fn default_pan_mode() -> PanSharpenMode {
    PanSharpenMode::GramSchmidt
}

fn default_rad_mode() -> RadiometricMode {
    RadiometricMode::AutoDos
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
struct JobProgressPayload {
    worker_id: String,
    stage: String,
    percent: f32,
    message: String,
}

#[derive(Debug, Clone, Serialize)]
struct JobCompletePayload {
    worker_id: String,
    success: bool,
    report: Option<PreprocessReport>,
    error: Option<String>,
}

/// Run the stateless distributed preprocessing worker loop.
/// Multiple `cangling-data worker` processes can run across multiple GPU servers concurrently,
/// claiming single-scene jobs atomically from `cangling-catalog` (or any HTTP coordinator).
pub async fn run_worker_daemon(cfg: WorkerConfig) -> Result<()> {
    tokio::fs::create_dir_all(&cfg.work_dir)
        .await
        .with_context(|| {
            format!(
                "failed to create worker work_dir {}",
                cfg.work_dir.display()
            )
        })?;

    let adapters: Vec<String> = list_gpu_adapters()
        .into_iter()
        .map(|a| format!("{} ({})", a.name, a.backend))
        .collect();
    let hostname = std::env::var("HOSTNAME").unwrap_or_else(|_| "gf-worker-host".to_string());
    let raw_coord = cfg.coordinator_url.trim_end_matches('/');
    let raw_coord = raw_coord.strip_suffix("/claim").unwrap_or(raw_coord);
    let base_url = raw_coord
        .strip_suffix("/api/v1/ingest/gf-preproc")
        .unwrap_or(raw_coord)
        .trim_end_matches('/')
        .to_string();

    info!(
        worker_id = %cfg.worker_id,
        coordinator = %base_url,
        gpus = ?adapters,
        "Starting cangling-data stateless distributed worker"
    );

    let client = Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .context("failed to build HTTP client")?;

    let claim_url = format!("{base_url}/api/v1/ingest/gf-preproc/claim");

    loop {
        let claim_req = ClaimTaskRequest {
            worker_id: cfg.worker_id.clone(),
            hostname: hostname.clone(),
            gpu_adapters: adapters.clone(),
            device_preference: cfg.device,
        };

        let mut req = client.post(&claim_url).json(&claim_req);
        if let Some(token) = &cfg.auth_token {
            req = req.bearer_auth(token);
        }

        let claimed: Option<ClaimedPreprocessJob> = match req.send().await {
            Ok(resp) if resp.status().as_u16() == 204 => None,
            Ok(resp) if resp.status().is_success() => resp.json().await.ok(),
            Ok(resp) => {
                warn!(status = %resp.status(), "Coordinator returned non-success on claim");
                None
            }
            Err(err) => {
                warn!(error = %err, "Coordinator unreachable while polling for GF jobs");
                if cfg.once {
                    return Err(err.into());
                }
                None
            }
        };

        if let Some(job) = claimed {
            info!(job_id = %job.job_id, input = %job.input_path.display(), "Claimed Gaofen preprocessing job");
            let pre_cfg = PreprocessConfig {
                input_path: job.input_path.clone(),
                output_dir: job.output_dir.clone(),
                dem_path: job.dem_path.or_else(|| cfg.default_dem_path.clone()),
                ref_raster_path: job
                    .ref_raster_path
                    .or_else(|| cfg.default_ref_raster_path.clone()),
                device: cfg.device,
                pan_sharpen: job.pan_sharpen,
                radiometric: job.radiometric,
                cog_compression: job.cog_compression,
                target_crs: job.target_crs,
                target_gsd_m: job.target_gsd_m,
                tile_size: cfg.tile_size,
                emit_visual_cog: job.emit_visual_cog,
                quicklook_max_dim: 1024,
            };

            let (prog_tx, mut prog_rx) = tokio::sync::mpsc::unbounded_channel::<ProgressEvent>();
            let progress_client = client.clone();
            let progress_url = format!(
                "{base_url}/api/v1/ingest/gf-preproc/{}/progress",
                job.job_id
            );
            let worker_id_clone = cfg.worker_id.clone();
            let token_clone = cfg.auth_token.clone();

            let reporter = tokio::spawn(async move {
                while let Some(ev) = prog_rx.recv().await {
                    let payload = JobProgressPayload {
                        worker_id: worker_id_clone.clone(),
                        stage: ev.stage.to_string(),
                        percent: ev.percent,
                        message: ev.message,
                    };
                    let mut r = progress_client.post(&progress_url).json(&payload);
                    if let Some(t) = &token_clone {
                        r = r.bearer_auth(t);
                    }
                    let _ = r.send().await;
                }
            });

            let exec_res = tokio::task::spawn_blocking(move || {
                run_preprocess_pipeline(&pre_cfg, |ev| {
                    let _ = prog_tx.send(ev);
                })
            })
            .await
            .context("preprocessing worker thread panicked")?;

            let _ = reporter.await;

            let complete_url = format!(
                "{base_url}/api/v1/ingest/gf-preproc/{}/complete",
                job.job_id
            );
            let complete_payload = match exec_res {
                Ok(report) => {
                    info!(job_id = %job.job_id, total_ms = report.timings_ms.total_ms, "Completed job");
                    JobCompletePayload {
                        worker_id: cfg.worker_id.clone(),
                        success: true,
                        report: Some(report),
                        error: None,
                    }
                }
                Err(err) => {
                    error!(job_id = %job.job_id, error = %format!("{err:#}"), "Job failed");
                    JobCompletePayload {
                        worker_id: cfg.worker_id.clone(),
                        success: false,
                        report: None,
                        error: Some(format!("{err:#}")),
                    }
                }
            };

            let mut creq = client.post(&complete_url).json(&complete_payload);
            if let Some(token) = &cfg.auth_token {
                creq = creq.bearer_auth(token);
            }
            let _ = creq.send().await;

            if cfg.once {
                return Ok(());
            }
            continue;
        }

        if cfg.once {
            return Ok(());
        }

        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(cfg.poll_interval_ms.max(250))) => {}
            _ = tokio::signal::ctrl_c() => {
                info!("Received shutdown signal, stopping cangling-data worker cleanly");
                return Ok(());
            }
        }
    }
}

pub fn default_worker_id() -> String {
    let host = std::env::var("HOSTNAME").unwrap_or_else(|_| "node".to_string());
    let short = &Uuid::new_v4().to_string()[..8];
    format!("{host}-{short}")
}
