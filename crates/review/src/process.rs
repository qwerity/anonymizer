//! Running `anonymize` from the window: a fresh output folder, a worker thread and its progress.

use std::io;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::Instant;

use anon_core::Params;
use anon_pipeline::{JobOptions, JobOutcome, Models, PipelineError, Progress, Stage, run_job_with_progress};
use futures::channel::oneshot;

/// Suffix of the output folder created beside the video.
const OUT_SUFFIX: &str = "anonymized";
/// Folders tried before giving up on finding a free name.
const MAX_ATTEMPTS: u32 = 1000;

/// Creates and returns a new, empty output folder beside `video`: `<stem>-anonymized`, or
/// `<stem>-anonymized-2`, `-3`, … when that exists. Creating the folder claims it, so an earlier run,
/// and any reviewer edits in it, is never written over.
///
/// # Errors
/// The folder cannot be created (for example a read-only volume), or every name is taken.
///
/// # Examples
/// ```
/// let dir = tempfile::tempdir()?;
/// let video = dir.path().join("clip.webm");
/// let first = anon_review::claim_output_dir(&video)?;
/// let second = anon_review::claim_output_dir(&video)?;
/// assert!(first.ends_with("clip-anonymized"));
/// assert!(second.ends_with("clip-anonymized-2"));
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn claim_output_dir(video: &Path) -> io::Result<PathBuf> {
    let parent = video.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let stem = video.file_stem().map_or_else(|| "video".into(), |s| s.to_string_lossy());
    for n in 1..=MAX_ATTEMPTS {
        let name = if n == 1 { format!("{stem}-{OUT_SUFFIX}") } else { format!("{stem}-{OUT_SUFFIX}-{n}") };
        let dir = parent.join(name);
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(io::Error::new(e.kind(), format!("cannot create {}: {e}", dir.display()))),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!("{MAX_ATTEMPTS} output folders for {} exist already", video.display()),
    ))
}

/// The latest progress of a job, shared between its worker and the window, and its stop request.
#[derive(Debug, Default)]
pub struct Tracker {
    /// 0 before the first report, then 1 + the stage.
    stage: AtomicU8,
    done: AtomicU64,
    total: AtomicU64,
    cancelled: AtomicBool,
}

impl Tracker {
    /// Asks the job to stop at its next frame.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Whether [`Tracker::cancel`] was called.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Stores `progress`; breaks once [`Tracker::cancel`] was called.
    pub(crate) fn record(&self, progress: Progress) -> ControlFlow<()> {
        self.done.store(progress.done, Ordering::Relaxed);
        self.total.store(progress.total, Ordering::Relaxed);
        let stage = match progress.stage {
            Stage::Anonymize => 1,
            Stage::Verify => 2,
        };
        self.stage.store(stage, Ordering::Release);
        if self.is_cancelled() { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
    }

    /// The last report, or `None` before the first frame (while QC runs and models load).
    #[must_use]
    pub fn snapshot(&self) -> Option<Progress> {
        let stage = match self.stage.load(Ordering::Acquire) {
            1 => Stage::Anonymize,
            2 => Stage::Verify,
            _ => return None,
        };
        Some(Progress {
            stage,
            done: self.done.load(Ordering::Relaxed),
            total: self.total.load(Ordering::Relaxed),
        })
    }
}

/// What a finished job hands back.
pub type JobResult = Result<JobOutcome, PipelineError>;

/// A job running on its own thread.
#[derive(Debug)]
pub struct Processing {
    pub input: PathBuf,
    pub out_dir: PathBuf,
    pub tracker: Arc<Tracker>,
    pub started: Instant,
    /// Resolves once the job ends; cancelled only if the worker panicked.
    pub result: oneshot::Receiver<JobResult>,
}

impl Processing {
    /// Runs QC, anonymize, verify and the review queue on `input` into `out_dir`, with the default
    /// parameters, on a new thread. `out_dir` must be a folder this job owns (see
    /// [`claim_output_dir`]): a cancelled job deletes it with its incomplete files.
    ///
    /// # Errors
    /// The thread cannot be started.
    pub fn start(input: PathBuf, out_dir: PathBuf, models: Models) -> io::Result<Self> {
        Self::start_tracked(input, out_dir, models, Arc::new(Tracker::default()))
    }

    fn start_tracked(
        input: PathBuf,
        out_dir: PathBuf,
        models: Models,
        tracker: Arc<Tracker>,
    ) -> io::Result<Self> {
        let (done, result) = oneshot::channel();
        let options = JobOptions { params: Params::default(), models, verify: true };
        let (job_input, job_out, job_tracker) = (input.clone(), out_dir.clone(), Arc::clone(&tracker));
        std::thread::Builder::new().name("anonymize".to_owned()).spawn(move || {
            let outcome = run_job_with_progress(&job_input, &job_out, &options, &|p| job_tracker.record(p));
            if matches!(outcome, Err(PipelineError::Cancelled)) || job_tracker.is_cancelled() {
                // Incomplete outputs must not pass for a run. A job cancelled during QC or model
                // loading finishes them, but they were not wanted either.
                let removed = std::fs::remove_dir_all(&job_out);
                done.send(Err(removed.map_or_else(
                    |source| PipelineError::Io {
                        action: "cancelled, but cannot remove",
                        path: job_out,
                        source,
                    },
                    |()| PipelineError::Cancelled,
                )))
                .ok();
                return;
            }
            // The window may have closed; the outcome is then of no use.
            done.send(outcome).ok();
        })?;
        Ok(Self { input, out_dir, tracker, started: Instant::now(), result })
    }
}

/// Fraction of the whole job done, counting verification as a third of it (it reads both videos but
/// runs the detectors on every fifth frame only).
#[must_use]
pub fn overall_fraction(progress: Option<Progress>) -> f32 {
    let Some(p) = progress else { return 0.0 };
    #[expect(clippy::cast_precision_loss, reason = "frame counts are far below 2^24")]
    let stage = if p.total == 0 { 0.0 } else { (p.done as f32 / p.total as f32).min(1.0) };
    match p.stage {
        Stage::Anonymize => stage * 2.0 / 3.0,
        Stage::Verify => 2.0 / 3.0 + stage / 3.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_dirs_are_never_reused() {
        let dir = tempfile::tempdir().expect("temp dir");
        let video = dir.path().join("clip.mp4");
        std::fs::create_dir(dir.path().join("clip-anonymized-2")).expect("creates");
        let names: Vec<PathBuf> = (0..3)
            .map(|_| claim_output_dir(&video).expect("claims"))
            .map(|d| d.file_name().expect("named").into())
            .collect();
        assert_eq!(names, ["clip-anonymized", "clip-anonymized-3", "clip-anonymized-4"].map(PathBuf::from));
    }

    #[test]
    fn a_bare_file_name_gets_a_folder_in_the_current_directory() {
        let video = Path::new("no-such-dir-for-test/clip.mp4");
        let error = claim_output_dir(video).expect_err("the parent does not exist");
        assert!(error.to_string().contains("clip-anonymized"), "{error}");
    }

    #[test]
    fn progress_spans_both_stages() {
        let tracker = Tracker::default();
        assert_eq!(tracker.snapshot(), None);
        assert!(overall_fraction(tracker.snapshot()).abs() < f32::EPSILON);
        assert!(tracker.record(Progress { stage: Stage::Anonymize, done: 450, total: 900 }).is_continue());
        assert!((overall_fraction(tracker.snapshot()) - 1.0 / 3.0).abs() < 1e-6);
        assert!(tracker.record(Progress { stage: Stage::Verify, done: 950, total: 900 }).is_continue());
        tracker.cancel();
        assert!(tracker.record(Progress { stage: Stage::Verify, done: 951, total: 900 }).is_break());
        assert!((overall_fraction(tracker.snapshot()) - 1.0).abs() < 1e-6, "clamped past the estimate");
        assert!(overall_fraction(Some(Progress { stage: Stage::Verify, done: 0, total: 0 })) > 0.6);
    }

    #[test]
    fn a_file_that_is_not_a_video_is_rejected_at_qc() {
        let dir = tempfile::tempdir().expect("temp dir");
        let input = dir.path().join("notes.mp4");
        std::fs::write(&input, b"not a video").expect("writes");
        let out = claim_output_dir(&input).expect("claims");
        let models = Models::in_dir(Path::new("no-models"), anon_detect::Backend::Cpu);
        let job = Processing::start(input, out.clone(), models).expect("starts");
        let outcome = futures::executor::block_on(job.result).expect("the worker finished");
        assert!(matches!(outcome, Ok(JobOutcome::Rejected { .. })), "{outcome:?}");
        assert!(out.join("report.json").is_file());
    }

    #[test]
    fn a_cancelled_job_removes_its_output_folder() {
        let dir = tempfile::tempdir().expect("temp dir");
        let input = dir.path().join("notes.mp4");
        std::fs::write(&input, b"not a video").expect("writes");
        let out = claim_output_dir(&input).expect("claims");
        let models = Models::in_dir(Path::new("no-models"), anon_detect::Backend::Cpu);
        let tracker = Arc::new(Tracker::default());
        tracker.cancel();
        let job = Processing::start_tracked(input.clone(), out.clone(), models, tracker).expect("starts");
        let outcome = futures::executor::block_on(job.result).expect("the worker finished");
        assert!(matches!(outcome, Err(PipelineError::Cancelled)), "{outcome:?}");
        assert!(!out.exists(), "the incomplete folder is gone");
        assert!(input.is_file(), "the source is untouched");
    }
}
