use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tracing::{error, info, warn};

use crate::pipeline::{PreprocessConfig, ProgressEvent, run_preprocess_pipeline};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchSceneInput {
    pub input_path: PathBuf,
    pub output_rel_dir: PathBuf,
    pub display_name: String,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BatchOptions {
    pub skip_existing: bool,
    pub fail_fast: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchSceneStatus {
    Succeeded,
    Skipped,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchSceneResult {
    pub index: usize,
    pub input_path: String,
    pub output_dir: String,
    pub status: BatchSceneStatus,
    pub scene_id: Option<String>,
    pub target_crs: Option<String>,
    pub accuracy_grade: Option<String>,
    pub elapsed_ms: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchPreprocessReport {
    pub mode: String,
    pub input_root: String,
    pub output_root: String,
    pub total_scenes: usize,
    pub succeeded: usize,
    pub skipped: usize,
    pub failed: usize,
    pub total_ms: u64,
    pub completed_at: String,
    pub scenes: Vec<BatchSceneResult>,
}

/// Returns `true` if `path` is a supported archive file (`.tar.gz`, `.tgz`, `.tar`, `.zip`).
pub fn is_supported_archive(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".tar.gz")
        || lower.ends_with(".tgz")
        || lower.ends_with(".tar")
        || lower.ends_with(".zip")
}

/// Returns `true` if `dir` directly contains both raster imagery (`.tif`/`.tiff`) and RPC metadata
/// (`.rpb` / `.rpc` / `_rpc.txt`), indicating it is an extracted single Gaofen scene directory.
pub fn is_extracted_scene_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    let mut has_tif = false;
    let mut has_rpc = false;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".tif") || lower.ends_with(".tiff") {
            has_tif = true;
        } else if lower.ends_with(".rpb") || lower.ends_with(".rpc") || lower.ends_with("_rpc.txt")
        {
            has_rpc = true;
        }
        if has_tif && has_rpc {
            return true;
        }
    }
    false
}

/// Decide whether `input` should run in single-scene mode (`Ok(None)`) or batch mode (`Ok(Some(items))`).
///
/// - A single file (`.tar.gz`/`.tgz`/`.tar`/`.zip`/`.tif`) always runs in single-scene mode.
/// - A directory that directly contains a single extracted Gaofen scene (`*.tif` + `*.rpb`) runs in
///   single-scene mode (100% backwards-compatible with existing CLI / `cangling-catalog` invocations).
/// - Any other directory is recursively scanned for archives and extracted scene subdirectories.
pub fn resolve_batch_inputs(input: &Path) -> Result<Option<Vec<BatchSceneInput>>> {
    if !input.exists() {
        bail!("input path does not exist: {}", input.display());
    }
    if !input.is_dir() || is_extracted_scene_dir(input) {
        return Ok(None);
    }

    let items = discover_batch_scenes(input)?;
    if items.is_empty() {
        bail!(
            "no Gaofen scene archives (.tar.gz/.tgz/.tar/.zip) or extracted scene directories found under {}",
            input.display()
        );
    }
    Ok(Some(items))
}

/// Recursively discover all Gaofen scene archives and extracted scene directories under `root`.
pub fn discover_batch_scenes(root: &Path) -> Result<Vec<BatchSceneInput>> {
    let mut raw_items: Vec<(PathBuf, PathBuf)> = Vec::new();
    collect_scenes_recursive(root, root, &mut raw_items)?;
    raw_items.sort_by(|a, b| a.0.cmp(&b.0));

    let mut used_rel_dirs: HashSet<PathBuf> = HashSet::new();
    let mut results = Vec::with_capacity(raw_items.len());

    for (input_path, mut rel_dir) in raw_items {
        if rel_dir.as_os_str().is_empty() {
            rel_dir = PathBuf::from("scene");
        }
        let unique_rel = ensure_unique_rel_dir(rel_dir, &mut used_rel_dirs);
        let display_name = input_path
            .strip_prefix(root)
            .unwrap_or(&input_path)
            .display()
            .to_string();
        results.push(BatchSceneInput {
            input_path,
            output_rel_dir: unique_rel,
            display_name,
        });
    }

    Ok(results)
}

fn collect_scenes_recursive(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(PathBuf, PathBuf)>,
) -> Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("failed to read directory {}", dir.display()))?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .collect();
    entries.sort();

    for path in entries {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if is_extracted_scene_dir(&path) {
                let rel = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
                out.push((path, rel));
            } else {
                collect_scenes_recursive(root, &path, out)?;
            }
        } else if is_supported_archive(&path) {
            let rel_parent = path
                .parent()
                .and_then(|p| p.strip_prefix(root).ok())
                .unwrap_or_else(|| Path::new(""));
            let stem = strip_archive_extension(name);
            let rel_dir = if rel_parent.as_os_str().is_empty() {
                PathBuf::from(stem)
            } else {
                rel_parent.join(stem)
            };
            out.push((path, rel_dir));
        }
    }
    Ok(())
}

fn strip_archive_extension(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    for suffix in [".tar.gz", ".tgz", ".tar", ".zip"] {
        if lower.ends_with(suffix) && name.len() > suffix.len() {
            return name[..name.len() - suffix.len()].to_string();
        }
    }
    name.to_string()
}

fn ensure_unique_rel_dir(base: PathBuf, used: &mut HashSet<PathBuf>) -> PathBuf {
    if used.insert(base.clone()) {
        return base;
    }
    let parent = base.parent().map(Path::to_path_buf).unwrap_or_default();
    let leaf = base.file_name().and_then(|s| s.to_str()).unwrap_or("scene");
    for n in 2usize.. {
        let candidate_leaf = format!("{leaf}_{n}");
        let candidate = if parent.as_os_str().is_empty() {
            PathBuf::from(candidate_leaf)
        } else {
            parent.join(candidate_leaf)
        };
        if used.insert(candidate.clone()) {
            return candidate;
        }
    }
    unreachable!()
}

fn is_scene_already_completed(scene_out_dir: &Path) -> bool {
    scene_out_dir.join("preprocess_report.json").is_file()
        && scene_out_dir.join("analytic_cog.tif").is_file()
}

/// Process a batch of discovered scenes sequentially, writing each scene into
/// `<output_dir>/<scene_rel_dir>/` plus summary `batch_report.json` & `batch_report.md` in `output_dir`.
pub fn run_batch_pipeline<F>(
    base_cfg: &PreprocessConfig,
    scenes: &[BatchSceneInput],
    opts: BatchOptions,
    on_progress: F,
) -> Result<BatchPreprocessReport>
where
    F: FnMut(ProgressEvent),
{
    run_batch_pipeline_with_remote_existing(base_cfg, scenes, opts, &HashSet::new(), on_progress)
}

/// Same as [`run_batch_pipeline`], additionally treating any relative POSIX directory present in
/// `remote_existing_rel_dirs` (e.g. discovered on S3) as already completed when `opts.skip_existing` is set.
pub fn run_batch_pipeline_with_remote_existing<F>(
    base_cfg: &PreprocessConfig,
    scenes: &[BatchSceneInput],
    opts: BatchOptions,
    remote_existing_rel_dirs: &HashSet<String>,
    mut on_progress: F,
) -> Result<BatchPreprocessReport>
where
    F: FnMut(ProgressEvent),
{
    let t_batch = Instant::now();
    fs::create_dir_all(&base_cfg.output_dir).with_context(|| {
        format!(
            "failed to create batch output directory {}",
            base_cfg.output_dir.display()
        )
    })?;

    let total = scenes.len();
    let mut results = Vec::with_capacity(total);
    let mut succeeded = 0usize;
    let mut skipped = 0usize;
    let mut failed = 0usize;

    info!(
        input_root = %base_cfg.input_path.display(),
        output_root = %base_cfg.output_dir.display(),
        total_scenes = total,
        skip_existing = opts.skip_existing,
        fail_fast = opts.fail_fast,
        "Starting batch Gaofen preprocessing"
    );

    for (idx, item) in scenes.iter().enumerate() {
        let seq = idx + 1;
        let scene_out_dir = base_cfg.output_dir.join(&item.output_rel_dir);
        let rel_posix = item
            .output_rel_dir
            .components()
            .filter_map(|c| c.as_os_str().to_str())
            .collect::<Vec<_>>()
            .join("/");

        if opts.skip_existing
            && (is_scene_already_completed(&scene_out_dir)
                || remote_existing_rel_dirs.contains(&rel_posix))
        {
            info!(
                seq,
                total,
                scene = %item.display_name,
                output = %scene_out_dir.display(),
                "Skipping already-completed scene (--skip-existing)"
            );
            skipped += 1;
            on_progress(ProgressEvent {
                event: "progress",
                stage: "batch_skip",
                percent: (seq as f32 / total as f32) * 100.0,
                message: format!("[{seq}/{total}] Skipped existing {}", item.display_name),
            });
            results.push(BatchSceneResult {
                index: seq,
                input_path: item.input_path.display().to_string(),
                output_dir: scene_out_dir.display().to_string(),
                status: BatchSceneStatus::Skipped,
                scene_id: None,
                target_crs: Some(base_cfg.target_crs.clone()),
                accuracy_grade: None,
                elapsed_ms: 0,
                error: None,
            });
            continue;
        }

        info!(
            seq,
            total,
            input = %item.input_path.display(),
            output = %scene_out_dir.display(),
            "Processing batch scene"
        );

        let mut scene_cfg = base_cfg.clone();
        scene_cfg.input_path = item.input_path.clone();
        scene_cfg.output_dir = scene_out_dir.clone();

        let t_scene = Instant::now();
        let display_name = item.display_name.clone();
        let res = run_preprocess_pipeline(&scene_cfg, |ev| {
            let overall_pct =
                ((idx as f32) + (ev.percent.clamp(0.0, 100.0) / 100.0)) / (total as f32) * 100.0;
            on_progress(ProgressEvent {
                event: "progress",
                stage: ev.stage,
                percent: overall_pct,
                message: format!("[{seq}/{total}] {display_name}: {}", ev.message),
            });
        });
        let elapsed_ms = t_scene.elapsed().as_millis() as u64;

        match res {
            Ok(rep) => {
                succeeded += 1;
                results.push(BatchSceneResult {
                    index: seq,
                    input_path: item.input_path.display().to_string(),
                    output_dir: scene_out_dir.display().to_string(),
                    status: BatchSceneStatus::Succeeded,
                    scene_id: Some(rep.scene_id),
                    target_crs: Some(rep.target_crs),
                    accuracy_grade: Some(rep.accuracy_report.reference_imagery.accuracy_grade),
                    elapsed_ms,
                    error: None,
                });
            }
            Err(err) => {
                failed += 1;
                let err_msg = format!("{err:#}");
                error!(
                    seq,
                    total,
                    scene = %item.display_name,
                    error = %err_msg,
                    "Batch scene failed"
                );
                results.push(BatchSceneResult {
                    index: seq,
                    input_path: item.input_path.display().to_string(),
                    output_dir: scene_out_dir.display().to_string(),
                    status: BatchSceneStatus::Failed,
                    scene_id: None,
                    target_crs: None,
                    accuracy_grade: None,
                    elapsed_ms,
                    error: Some(err_msg.clone()),
                });
                if opts.fail_fast {
                    warn!("Aborting remaining batch scenes because --fail-fast is enabled");
                    let partial_report = BatchPreprocessReport {
                        mode: "batch".to_string(),
                        input_root: base_cfg.input_path.display().to_string(),
                        output_root: base_cfg.output_dir.display().to_string(),
                        total_scenes: total,
                        succeeded,
                        skipped,
                        failed,
                        total_ms: t_batch.elapsed().as_millis() as u64,
                        completed_at: Utc::now().to_rfc3339(),
                        scenes: results,
                    };
                    let _ = write_batch_report_files(&base_cfg.output_dir, &partial_report);
                    return Err(err);
                }
            }
        }
    }

    let total_ms = t_batch.elapsed().as_millis() as u64;
    let report = BatchPreprocessReport {
        mode: "batch".to_string(),
        input_root: base_cfg.input_path.display().to_string(),
        output_root: base_cfg.output_dir.display().to_string(),
        total_scenes: total,
        succeeded,
        skipped,
        failed,
        total_ms,
        completed_at: Utc::now().to_rfc3339(),
        scenes: results,
    };

    write_batch_report_files(&base_cfg.output_dir, &report)?;

    on_progress(ProgressEvent {
        event: "completed",
        stage: "batch_done",
        percent: 100.0,
        message: format!(
            "Batch finished: {succeeded} succeeded, {skipped} skipped, {failed} failed (total {total}) in {total_ms} ms"
        ),
    });

    Ok(report)
}

fn write_batch_report_files(output_root: &Path, report: &BatchPreprocessReport) -> Result<()> {
    let json_path = output_root.join("batch_report.json");
    fs::write(&json_path, serde_json::to_string_pretty(report)?)
        .with_context(|| format!("failed to write {}", json_path.display()))?;

    let md_path = output_root.join("batch_report.md");
    let md = render_batch_report_markdown(report);
    fs::write(&md_path, md).with_context(|| format!("failed to write {}", md_path.display()))?;
    Ok(())
}

fn render_batch_report_markdown(r: &BatchPreprocessReport) -> String {
    let mut md = String::with_capacity(1024);
    let _ = writeln!(md, "# 高分影像批处理汇总报告");
    let _ = writeln!(md);
    let _ = writeln!(md, "- **输入目录**：`{}`", r.input_root);
    let _ = writeln!(md, "- **输出根目录**：`{}`", r.output_root);
    let _ = writeln!(md, "- **完成时间（UTC）**：`{}`", r.completed_at);
    let _ = writeln!(
        md,
        "- **任务统计**：共 `{}` 景（成功 `{}` / 跳过 `{}` / 失败 `{}`）",
        r.total_scenes, r.succeeded, r.skipped, r.failed
    );
    let _ = writeln!(
        md,
        "- **总耗时**：`{:.2} s`（`{} ms`）",
        r.total_ms as f64 / 1000.0,
        r.total_ms
    );
    let _ = writeln!(md);
    let _ = writeln!(
        md,
        "| 序号 | 状态 | 景编号 / 输入 | 输出目录 | 目标坐标系 | 精度等级 | 耗时 | 备注 |"
    );
    let _ = writeln!(
        md,
        "| ---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |"
    );
    for s in &r.scenes {
        let status_cn = match s.status {
            BatchSceneStatus::Succeeded => "成功",
            BatchSceneStatus::Skipped => "跳过",
            BatchSceneStatus::Failed => "失败",
        };
        let label = s.scene_id.as_deref().unwrap_or(&s.input_path);
        let crs = s.target_crs.as_deref().unwrap_or("-");
        let grade = s.accuracy_grade.as_deref().unwrap_or("-");
        let note = s.error.as_deref().unwrap_or("-");
        let _ = writeln!(
            md,
            "| {} | {} | `{}` | `{}` | `{}` | {} | {:.2} s | {} |",
            s.index,
            status_cn,
            label,
            s.output_dir,
            crs,
            grade,
            s.elapsed_ms as f64 / 1000.0,
            note.replace('\n', " ")
        );
    }
    md
}
