//! The anonymization pipeline: activity gate, keyframe detection, deterministic fusion, optical
//! flow tracking, irreversible masking, verification and the human review queue.

mod anonymize;
mod fusion;
mod gate;
mod heads;
mod job;
mod mask;
mod progress;
mod render;
mod review;
mod sidecar;
mod timer;
mod verify;

use std::path::{Path, PathBuf};

pub use anonymize::{AnonymizeResult, anonymize_with_progress};
pub use fusion::{classify, cross_nms};
pub use gate::{Gate, Signals};
pub use job::{
    JobOptions, JobOutcome, MASKS_FILE, METADATA_FILE, REPORT_FILE, REVIEW_QUEUE_FILE, VIDEO_FILE,
    masked_fraction, run_job, run_job_with_progress,
};
pub use mask::obscure;
pub use progress::{Progress, Stage};
pub use render::{read_mask_log, render, render_copy, render_with_progress};
pub use review::{ReviewReason, Segment, build_queue};
pub use sidecar::build as build_sidecar;
pub use timer::StageTimer;
pub use verify::{Leak, VerifyResult, scan, scan_with_progress};

use anon_detect::Backend;

/// Errors from the pipeline.
#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error(transparent)]
    Video(#[from] anon_video::VideoError),
    #[error(transparent)]
    Detect(#[from] anon_detect::DetectError),
    #[error(transparent)]
    Image(#[from] anon_imgproc::ImageError),
    #[error("{action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid mask log {path}: {source}")]
    MaskLog {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("cannot serialize {what}: {source}")]
    Serialize {
        what: &'static str,
        #[source]
        source: serde_json::Error,
    },
    #[error("frame with pts {pts} is missing from the mask log; is it the log of another file?")]
    MissingMasks { pts: i64 },
    /// The progress callback asked to stop; the outputs are incomplete.
    #[error("cancelled")]
    Cancelled,
}

/// Locations of the two detector models and where they run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Models {
    /// YuNet with symbolic input size (see the README for the export step).
    pub yunet: PathBuf,
    /// RetinaFace ResNet50 with symbolic input size (see the README for the export step).
    pub retinaface: PathBuf,
    /// Optional COCO YOLO person model with a fixed input size; when set, faces are also looked
    /// for, enlarged, in the head region of every person found (for wide shots, such as CCTV).
    pub persons: Option<PathBuf>,
    pub backend: Backend,
}

impl Models {
    /// The standard file names inside `dir`.
    #[must_use]
    pub fn in_dir(dir: &Path, backend: Backend) -> Self {
        Self {
            yunet: dir.join("yunet_2023mar_dynamic.onnx"),
            retinaface: dir.join("retinaface_r50.onnx"),
            persons: None,
            backend,
        }
    }
}

/// Rounds to `places` decimals for reports.
pub(crate) fn round(value: f64, places: i32) -> f64 {
    let factor = 10_f64.powi(places);
    (value * factor).round() / factor
}

pub(crate) fn io_error(
    action: &'static str,
    path: &Path,
) -> impl FnOnce(std::io::Error) -> PipelineError + use<> {
    let path = path.to_owned();
    move |source| PipelineError::Io { action, path, source }
}
