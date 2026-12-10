//! One complete job: QC, anonymize, verify, review queue, sidecar and report.
//!
//! Writes into the output directory: `anonymized.mp4`, `masks.json` (edit and re-render it),
//! `review_queue.json`, `metadata.json` (allow-listed metadata and provenance) and `report.json`.
//! The file layouts match the original Python prototype's, so older runs still open.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anon_core::{MaskEntry, MaskLog, Params};
use anon_video::{VideoInfo, frame_timestamps, qc_report, timing_check};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    Leak, Models, PipelineError, Progress, Stage, StageTimer, anonymize_with_progress, build_queue,
    build_sidecar, io_error, round, scan_with_progress,
};

/// Files of a run folder, written here and read by the review app.
pub const REPORT_FILE: &str = "report.json";
pub const VIDEO_FILE: &str = "anonymized.mp4";
pub const MASKS_FILE: &str = "masks.json";
pub const REVIEW_QUEUE_FILE: &str = "review_queue.json";
pub const METADATA_FILE: &str = "metadata.json";

/// How to run a job.
#[derive(Debug, Clone, PartialEq)]
pub struct JobOptions {
    pub params: Params,
    pub models: Models,
    /// Run the timing check, leak scan and SSIM after anonymizing.
    pub verify: bool,
}

/// What happened.
#[derive(Debug, Clone, PartialEq)]
pub enum JobOutcome {
    /// QC found a fatal problem; only `report.json` was written.
    Rejected { issues: Vec<String> },
    /// Anonymized; `review_segments` is zero when nothing needs a human look.
    Delivered { review_segments: usize, summary: Value },
}

fn write_json(path: &Path, value: &impl Serialize, pretty: bool) -> Result<(), PipelineError> {
    let text = if pretty { serde_json::to_vec_pretty(value) } else { serde_json::to_vec(value) }
        .map_err(|source| PipelineError::Serialize { what: "report", source })?;
    std::fs::write(path, text).map_err(io_error("cannot write", path))
}

/// Fraction of the frame covered by mask rectangles, on an 8-px grid so overlaps count once.
#[must_use]
pub fn masked_fraction(masks: &[MaskEntry], width: u32, height: u32) -> f64 {
    if masks.is_empty() {
        return 0.0;
    }
    let (gw, gh) = (width as usize / 8 + 1, height as usize / 8 + 1);
    let mut grid = vec![false; gw * gh];
    let cell = |v: i32, n: usize| usize::try_from(v.max(0) / 8).unwrap_or(0).min(n);
    for m in masks {
        let [x0, y0, x1, y1] = m.region();
        for y in cell(y0, gh)..(cell(y1, gh) + 1).min(gh) {
            grid[y * gw + cell(x0, gw)..y * gw + (cell(x1, gw) + 1).min(gw)].fill(true);
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "grid sizes are small")]
    let fraction = grid.iter().filter(|c| **c).count() as f64 / grid.len() as f64;
    fraction
}

/// Runs QC, then anonymize, verify and review, writing every output into `out_dir`.
///
/// # Errors
/// I/O, video, detector or serialization errors. A QC rejection is not an error but
/// [`JobOutcome::Rejected`].
pub fn run_job(input: &Path, out_dir: &Path, options: &JobOptions) -> Result<JobOutcome, PipelineError> {
    run_job_with_progress(input, out_dir, options, &|_| ControlFlow::Continue(()))
}

/// [`run_job`], reporting each frame of the anonymize and verify stages to `progress`. When it
/// returns [`ControlFlow::Break`], the job stops and `out_dir` holds incomplete files.
///
/// # Errors
/// As [`run_job`], or [`PipelineError::Cancelled`].
pub fn run_job_with_progress(
    input: &Path,
    out_dir: &Path,
    options: &JobOptions,
    progress: &dyn Fn(Progress) -> ControlFlow<()>,
) -> Result<JobOutcome, PipelineError> {
    let started = Instant::now();
    std::fs::create_dir_all(out_dir).map_err(io_error("cannot create", out_dir))?;
    let p = &options.params;
    let qc = qc_report(input);
    let mut report = json!({ "input": input, "params": p, "qc": qc });
    let report_path = out_dir.join(REPORT_FILE);
    let info: VideoInfo = match (&qc.info, qc.ok) {
        (Some(info), true) => info.clone(),
        _ => {
            write_json(&report_path, &report, true)?;
            return Ok(JobOutcome::Rejected { issues: qc.issues });
        }
    };
    let mut timer = StageTimer::default();
    let out_video: PathBuf = out_dir.join(VIDEO_FILE);
    let total = info.frames as u64;
    let report_stage = |stage| move |done| progress(Progress { stage, done, total });
    let res = anonymize_with_progress(
        input,
        &out_video,
        p,
        &options.models,
        &mut timer,
        &report_stage(Stage::Anonymize),
    )?;
    let (_, tb) = frame_timestamps(input)?;
    let (time_base, fps) = (tb.as_f64(), info.avg_frame_rate.as_f64());
    report["anonymize"] = json!(res);
    report["stage_seconds"] = json!(timer.summary());
    let mut leaks: Vec<Leak> = Vec::new();
    if options.verify {
        let t1 = Instant::now();
        report["timing_check"] = json!(timing_check(input, &out_video)?);
        let v =
            scan_with_progress(input, &out_video, &res.log, &options.models, &report_stage(Stage::Verify))?;
        report["verify"] = json!({
            "frames_scanned": v.frames_scanned,
            "ssim_unmasked_mean": v.ssim_unmasked_mean,
            "ssim_unmasked_min": v.ssim_unmasked_min,
            "ssim_samples": v.ssim_samples,
            "leak_candidates": v.leak_candidates.len(),
            "seconds": round(t1.elapsed().as_secs_f64(), 2),
        });
        leaks = v.leak_candidates;
    }
    let queue = build_queue(&res.log, &leaks, time_base, fps);
    let frames = res.log.len().max(1);
    #[expect(clippy::cast_precision_loss, reason = "frame counts are far below 2^52")]
    let masked_pct = 100.0
        * res.log.iter().map(|e| masked_fraction(&e.masks, info.width, info.height)).sum::<f64>()
        / frames as f64;
    let wall = res.wall_s.max(1e-9);
    #[expect(clippy::cast_precision_loss, reason = "frame counts are far below 2^52")]
    let summary = json!({
        "video_seconds": info.duration_s,
        "frames": res.frames,
        "keyframes": res.keyframes,
        "detector_frame_ratio": round(res.keyframes as f64 / frames as f64, 3),
        "frames_with_masks": res.log.iter().filter(|e| !e.masks.is_empty()).count(),
        "masked_area_pct_mean": round(masked_pct, 3),
        "review_segments": queue.len(),
        "review_seconds": round(queue.iter().map(|s| s.end_s - s.start_s).sum(), 2),
        "anonymize_wall_s": res.wall_s,
        "realtime_factor": round(info.duration_s / wall, 2),
        "total_wall_s": round(started.elapsed().as_secs_f64(), 2),
    });
    report["summary"] = summary.clone();
    write_json(&out_dir.join(MASKS_FILE), &MaskLog { time_base, frames: res.log }, false)?;
    write_json(
        &out_dir.join(REVIEW_QUEUE_FILE),
        &json!({ "segments": queue, "leak_candidates": leaks }),
        true,
    )?;
    write_json(&out_dir.join(METADATA_FILE), &build_sidecar(input, &info, p, &options.models)?, true)?;
    write_json(&report_path, &report, true)?;
    Ok(JobOutcome::Delivered { review_segments: queue.len(), summary })
}

#[cfg(test)]
mod tests {
    use anon_core::Tier;

    use super::*;

    #[test]
    fn masked_fraction_counts_overlaps_once() {
        let one = [MaskEntry(0, 0, 7, 7, Tier::Confirmed, 0)];
        let twice = [one[0], one[0]];
        let f = masked_fraction(&one, 80, 80);
        assert!((f - 1.0 / 121.0).abs() < 1e-9, "{f}");
        assert!((masked_fraction(&twice, 80, 80) - f).abs() < 1e-12);
        assert!(masked_fraction(&[], 80, 80).abs() < 1e-12);
    }
}
