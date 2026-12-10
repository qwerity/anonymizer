//! Review state of one run: where the reviewer is, the frame range they work on, their edits, and
//! the latest render. Everything the window shows comes from here; nothing here knows about GPUI.

use std::path::PathBuf;
use std::time::Instant;

use anon_core::{FrameLog, MaskEntry, MaskLog, Tier};
use anon_pipeline::{
    Leak, Models, PipelineError, Progress, Segment, Stage, VerifyResult, render_with_progress,
    scan_with_progress,
};

use crate::edit::{Edit, EditError, apply};
use crate::process::Tracker;
use crate::run::{EDITED_VIDEO, Run, RunError, discard_edits, save_edits};

/// Why a reviewer action failed.
#[derive(Debug, thiserror::Error)]
pub enum ReviewError {
    #[error(transparent)]
    Edit(#[from] EditError),
    #[error(transparent)]
    Run(#[from] RunError),
}

/// How a mask box is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoxKind {
    Confirmed,
    Probable,
    /// Drawn by a reviewer.
    Reviewer,
}

impl BoxKind {
    /// Lower-case name, as in the legend.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Confirmed => "confirmed",
            Self::Probable => "probable",
            Self::Reviewer => "reviewer",
        }
    }
}

/// Result of re-rendering the edited masks.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderReport {
    pub output: PathBuf,
    pub frames: u64,
    pub seconds: f64,
    pub verify: VerifyResult,
}

/// Everything a render needs, detached from the session so it can run on another thread.
#[derive(Debug, Clone)]
pub struct RenderJob {
    source: PathBuf,
    log: MaskLog,
    output: PathBuf,
    encoder: String,
    crf: u32,
}

impl RenderJob {
    /// Renders the masks to `anonymized.edited.mp4` and scans the result for leaks, reporting each
    /// frame to `tracker` (rendering as [`Stage::Anonymize`], scanning as [`Stage::Verify`]).
    ///
    /// # Errors
    /// [`PipelineError`] if decoding, encoding or the detectors fail, or
    /// [`PipelineError::Cancelled`] if the tracker was cancelled.
    pub fn run(&self, models: &Models, tracker: &Tracker) -> Result<RenderReport, PipelineError> {
        let started = Instant::now();
        let total = self.log.frames.len() as u64;
        let report = |stage| move |done| tracker.record(Progress { stage, done, total });
        let frames = render_with_progress(
            &self.source,
            &self.log,
            &self.output,
            &self.encoder,
            self.crf,
            &report(Stage::Anonymize),
        )?;
        let verify =
            scan_with_progress(&self.source, &self.output, &self.log.frames, models, &report(Stage::Verify))?;
        Ok(RenderReport {
            output: self.output.clone(),
            frames,
            seconds: (started.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            verify,
        })
    }
}

/// The review of one run.
#[derive(Debug, Clone)]
pub struct Session {
    run: Run,
    /// Saved edits, or a copy of `masks.json`.
    masks: MaskLog,
    /// Reviewer boxes get track ids above every detector track.
    max_detector_track: u64,
    leaks: Vec<Leak>,
    last_render: Option<RenderReport>,
    /// Whether `masks` differs from `masks.json`; kept up to date by every change of `masks`, since
    /// comparing whole logs on each redraw is costly.
    edited: bool,
    index: usize,
    from: usize,
    to: usize,
    selected: Option<u64>,
}

impl Session {
    /// Starts at frame 0 with a one-frame range; leaks come from the review queue.
    #[must_use]
    pub fn new(run: Run) -> Self {
        let masks = run.edited.clone().unwrap_or_else(|| run.original.clone());
        let max_detector_track = run.original.frames.iter().flat_map(|f| f.masks.iter().map(|m| m.5)).max();
        let leaks = run.review_queue.leak_candidates.clone();
        let edited = masks != run.original;
        Self {
            run,
            masks,
            edited,
            max_detector_track: max_detector_track.unwrap_or(0),
            leaks,
            last_render: None,
            index: 0,
            from: 0,
            to: 0,
            selected: None,
        }
    }

    #[must_use]
    pub fn run(&self) -> &Run {
        &self.run
    }

    /// Number of frames; never zero, [`Run::open`] refuses empty logs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.masks.frames.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.masks.frames.is_empty()
    }

    #[must_use]
    pub fn frames(&self) -> &[FrameLog] {
        &self.masks.frames
    }

    #[must_use]
    pub fn index(&self) -> usize {
        self.index
    }

    /// The current frame.
    #[must_use]
    pub fn frame(&self) -> Option<&FrameLog> {
        self.masks.frames.get(self.index)
    }

    /// Inclusive range the next edit applies to.
    #[must_use]
    pub fn range(&self) -> (usize, usize) {
        (self.from, self.to)
    }

    #[must_use]
    pub fn selected(&self) -> Option<u64> {
        self.selected
    }

    #[must_use]
    pub fn leaks(&self) -> &[Leak] {
        &self.leaks
    }

    #[must_use]
    pub fn segments(&self) -> &[Segment] {
        &self.run.review_queue.segments
    }

    #[must_use]
    pub fn last_render(&self) -> Option<&RenderReport> {
        self.last_render.as_ref()
    }

    /// Whether the masks differ from `masks.json`.
    #[must_use]
    pub fn is_edited(&self) -> bool {
        self.edited
    }

    fn clamp(&self, index: usize) -> usize {
        index.min(self.len().saturating_sub(1))
    }

    /// Moves to `index`, clamped to the video.
    pub fn go_to(&mut self, index: usize) {
        self.index = self.clamp(index);
    }

    /// Moves `delta` frames forwards (or backwards when negative), stopping at either end.
    pub fn step(&mut self, delta: isize) {
        self.go_to(self.index.saturating_add_signed(delta));
    }

    /// Sets the range to `a..=b` (either order), clamped to the video.
    pub fn set_range(&mut self, a: usize, b: usize) {
        let (a, b) = (self.clamp(a), self.clamp(b));
        (self.from, self.to) = (a.min(b), a.max(b));
    }

    /// Starts the range at the current frame, keeping its end unless that is now before the start.
    pub fn mark_from(&mut self) {
        self.set_range(self.index, self.index.max(self.to));
    }

    /// Ends the range at the current frame, keeping its start unless that is now after the end.
    pub fn mark_to(&mut self) {
        self.set_range(self.from.min(self.index), self.index);
    }

    /// Selects `track`, or deselects it if it was selected.
    pub fn toggle_select(&mut self, track: u64) {
        self.selected = if self.selected == Some(track) { None } else { Some(track) };
    }

    pub fn clear_selection(&mut self) {
        self.selected = None;
    }

    /// How to draw `mask`.
    #[must_use]
    pub fn kind(&self, mask: &MaskEntry) -> BoxKind {
        if mask.5 > self.max_detector_track {
            BoxKind::Reviewer
        } else if mask.4 == Tier::Probable {
            BoxKind::Probable
        } else {
            BoxKind::Confirmed
        }
    }

    /// Frame index (into the log) of `leak`; leak frame numbers count output frames, as log `i` does.
    #[must_use]
    pub fn leak_index(&self, leak: &Leak) -> Option<usize> {
        self.masks.frames.binary_search_by_key(&leak.i, |f| f.i).ok()
    }

    /// Leak candidates on the current frame.
    pub fn leaks_here(&self) -> impl Iterator<Item = &Leak> {
        let i = self.frame().map(|f| f.i);
        self.leaks.iter().filter(move |l| Some(l.i) == i)
    }

    /// Seconds from the start of the video at frame `index`.
    #[must_use]
    pub fn seconds(&self, index: usize) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "pts values are far below 2^52")]
        let pts = self.masks.frames.get(index).map_or(0.0, |f| f.pts as f64);
        pts * self.masks.time_base
    }

    /// Last frame starting at or before `seconds`.
    #[must_use]
    pub fn index_at(&self, seconds: f64) -> usize {
        let after = self.masks.frames.partition_point(|f| {
            #[expect(clippy::cast_precision_loss, reason = "pts values are far below 2^52")]
            let s = f.pts as f64 * self.masks.time_base;
            s <= seconds + 1e-6
        });
        after.saturating_sub(1)
    }

    /// Frames `first..=last` covered by `segment`.
    #[must_use]
    pub fn segment_range(&self, segment: &Segment) -> (usize, usize) {
        let first = self.index_at(segment.start_s);
        (first, first.max(self.index_at(segment.end_s - 1e-3)))
    }

    /// Mask regions of frame `index`, for the preview.
    #[must_use]
    pub fn regions(&self, index: usize) -> Vec<[i32; 4]> {
        self.masks
            .frames
            .get(index)
            .map(|f| f.masks.iter().map(MaskEntry::region).collect())
            .unwrap_or_default()
    }

    /// Applies `edit` and saves the result to `masks.edited.json`; returns how many frames changed.
    /// Nothing changes if applying or saving fails.
    ///
    /// # Errors
    /// [`ReviewError`] for an invalid edit or a failed save.
    pub fn edit(&mut self, edit: &Edit) -> Result<usize, ReviewError> {
        let mut next = self.masks.clone();
        let changed = apply(&mut next, edit, self.run.size)?;
        save_edits(&self.run.dir, &next)?;
        self.masks = next;
        self.edited = self.masks != self.run.original;
        if !matches!(edit, Edit::Add { .. }) {
            self.selected = None;
        }
        Ok(changed.len())
    }

    /// Deletes saved edits and goes back to `masks.json`, its leak candidates and no render.
    ///
    /// # Errors
    /// [`ReviewError::Run`] if the saved edits cannot be deleted.
    pub fn reset(&mut self) -> Result<(), ReviewError> {
        discard_edits(&self.run.dir)?;
        self.masks.clone_from(&self.run.original);
        self.edited = false;
        self.leaks.clone_from(&self.run.review_queue.leak_candidates);
        self.last_render = None;
        self.selected = None;
        Ok(())
    }

    /// A render of the current masks.
    #[must_use]
    pub fn render_job(&self) -> RenderJob {
        RenderJob {
            source: self.run.source.clone(),
            log: self.masks.clone(),
            output: self.run.dir.join(EDITED_VIDEO),
            encoder: self.run.encoder.clone(),
            crf: self.run.crf,
        }
    }

    /// Shows the leaks found in a finished render.
    pub fn finish_render(&mut self, report: RenderReport) {
        self.leaks.clone_from(&report.verify.leak_candidates);
        self.last_render = Some(report);
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use anon_pipeline::read_mask_log;

    use super::*;
    use crate::run::{EDITED_MASKS, write_fixture};

    fn session(dir: &Path) -> Session {
        let video = dir.join("video.webm");
        std::fs::write(&video, b"").expect("writes source");
        write_fixture(dir, &video);
        Session::new(Run::open(dir, None).expect("opens"))
    }

    fn leak(i: u64) -> Leak {
        Leak { i, pts: 0, rect: [1.0, 2.0, 3.0, 4.0], score: 0.9, detector: "yunet".to_owned() }
    }

    #[test]
    fn navigation_clamps_to_the_video() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut s = session(dir.path());
        s.step(-1);
        assert_eq!(s.index(), 0);
        s.step(10);
        assert_eq!(s.index(), 2);
        s.go_to(usize::MAX);
        assert_eq!(s.index(), 2);
    }

    #[test]
    fn range_marks_keep_from_before_to() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut s = session(dir.path());
        s.go_to(2);
        s.mark_to();
        assert_eq!(s.range(), (0, 2));
        s.go_to(1);
        s.mark_from();
        assert_eq!(s.range(), (1, 2));
        s.go_to(0);
        s.mark_to();
        assert_eq!(s.range(), (0, 0));
        s.set_range(9, 1);
        assert_eq!(s.range(), (1, 2));
    }

    #[test]
    fn edits_are_saved_and_reset_restores_everything() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut s = session(dir.path());
        assert!(!s.is_edited());
        let changed = s.edit(&Edit::Add { from: 0, to: 1, rect: [1, 1, 20, 20] }).expect("valid");
        assert_eq!(changed, 2);
        assert!(s.is_edited());
        let track = s.frames()[0].masks[0].5;
        assert_eq!(s.kind(&s.frames()[0].masks[0]), BoxKind::Reviewer);
        assert_eq!(read_mask_log(&dir.path().join(EDITED_MASKS)).expect("saved").frames[1].masks.len(), 1);
        assert_eq!(s.regions(1), vec![[1, 1, 20, 20]]);

        s.toggle_select(track);
        s.set_range(0, 2);
        assert_eq!(s.edit(&Edit::Remove { from: 0, to: 2, track }).expect("valid"), 2);
        assert_eq!(s.selected(), None);

        s.edit(&Edit::Add { from: 2, to: 2, rect: [1, 1, 9, 9] }).expect("valid");
        s.finish_render(RenderReport {
            output: dir.path().join(EDITED_VIDEO),
            frames: 3,
            seconds: 1.0,
            verify: VerifyResult {
                leak_candidates: vec![leak(2)],
                frames_scanned: 1,
                ssim_unmasked_mean: None,
                ssim_unmasked_min: None,
                ssim_samples: 0,
            },
        });
        assert_eq!(s.leaks().len(), 1);
        s.reset().expect("resets");
        assert!(!s.is_edited());
        assert!(s.leaks().is_empty());
        assert!(s.last_render().is_none());
        assert!(!dir.path().join(EDITED_MASKS).exists());
    }

    #[test]
    fn a_failed_edit_changes_nothing() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut s = session(dir.path());
        assert!(matches!(
            s.edit(&Edit::Add { from: 0, to: 0, rect: [500, 500, 600, 600] }),
            Err(ReviewError::Edit(_))
        ));
        assert!(!s.is_edited());
        assert!(!dir.path().join(EDITED_MASKS).exists());
    }

    #[test]
    fn leaks_and_segments_map_to_frames() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut s = session(dir.path());
        s.leaks = vec![leak(1), leak(7)];
        assert_eq!(s.leak_index(&s.leaks[0]), Some(1));
        assert_eq!(s.leak_index(&s.leaks[1]), None);
        s.go_to(1);
        assert_eq!(s.leaks_here().count(), 1);
        // Fixture frames are 40 ms apart.
        assert_eq!(s.index_at(0.045), 1);
        assert_eq!(s.index_at(10.0), 2);
        let segment = Segment {
            start_s: 0.04,
            end_s: 0.12,
            frames: 2,
            reasons: std::collections::BTreeMap::new(),
            first_frame: 1,
        };
        assert_eq!(s.segment_range(&segment), (1, 2));
    }

    #[test]
    fn detector_tiers_keep_their_kind() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut s = session(dir.path());
        s.max_detector_track = 4;
        assert_eq!(s.kind(&MaskEntry(0, 0, 1, 1, Tier::Probable, 4)), BoxKind::Probable);
        assert_eq!(s.kind(&MaskEntry(0, 0, 1, 1, Tier::Confirmed, 2)), BoxKind::Confirmed);
        assert_eq!(s.kind(&MaskEntry(0, 0, 1, 1, Tier::Confirmed, 5)), BoxKind::Reviewer);
    }

    /// Opens the run named by `REVIEW_RUN_DIR`, a real `anonymize --out` directory; `REVIEW_SOURCE`
    /// overrides its source video (needed when report.json recorded a relative path).
    fn real_run() -> Run {
        let dir =
            std::env::var_os("REVIEW_RUN_DIR").expect("set REVIEW_RUN_DIR to an anonymize --out directory");
        let source = std::env::var_os("REVIEW_SOURCE").map(PathBuf::from);
        Run::open(Path::new(&dir), source.as_deref()).expect("opens the run")
    }

    #[test]
    #[ignore = "needs a real run: REVIEW_RUN_DIR=<anonymize --out dir>"]
    fn real_frames_decode_to_full_bgra() {
        let run = real_run();
        let session = Session::new(run.clone());
        let (replies, mut inbox) = futures::channel::mpsc::unbounded();
        let frames = crate::frames::Frames::start(run.source.clone(), replies).expect("starts");
        let index = session.len() / 2;
        let pts = session.frames()[index].pts;
        let preview = Some(session.regions(index));
        frames.request(crate::frames::FrameRequest {
            index,
            pts,
            video: crate::frames::Video::Source,
            preview,
            generation: 7,
        });
        let (generation, still) =
            futures::executor::block_on(futures::StreamExt::next(&mut inbox)).expect("a reply");
        let still = still.expect("decodes");
        assert_eq!((generation, still.index), (7, index));
        assert_eq!((still.width, still.height), run.size);
        assert_eq!(still.bgra.len(), still.width as usize * still.height as usize * 4);
        assert!(still.bgra.as_chunks::<4>().0.iter().all(|p| p[3] == u8::MAX));
    }

    #[test]
    #[ignore = "needs a real run: REVIEW_RUN_DIR=<anonymize --out dir>"]
    fn real_render_writes_and_verifies_the_edited_video() {
        let run = real_run();
        let models = Models::in_dir(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models").as_path(),
            anon_detect::Backend::Cpu,
        );
        let mut session = Session::new(run.clone());
        let tracker = Tracker::default();
        let report = session.render_job().run(&models, &tracker).expect("renders and verifies");
        assert_eq!(tracker.snapshot().map(|p| p.stage), Some(Stage::Verify));
        assert_eq!(report.output, run.dir.join(EDITED_VIDEO));
        assert!(report.output.is_file());
        assert_eq!(usize::try_from(report.frames).expect("fits"), session.len());
        assert!(report.verify.ssim_unmasked_mean.is_some_and(|s| s > 0.9));
        eprintln!(
            "rendered {} frames in {}s, {} leaks, ssim {:?}",
            report.frames,
            report.seconds,
            report.verify.leak_candidates.len(),
            report.verify.ssim_unmasked_mean
        );
        session.finish_render(report);
        assert!(session.last_render().is_some());
    }
}
