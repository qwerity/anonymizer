//! Playing the video at its own speed, and switching the stage between the source and the rendered
//! output.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use gpui_kit::*;

use super::ReviewView;
use crate::frames::Video;
use crate::run::{DELIVERED_VIDEO, EDITED_MASKS, EDITED_VIDEO};

/// How often playback checks which frame is due; frames still change at the video's own rate.
pub(super) const TICK: Duration = Duration::from_millis(10);

/// Playback in progress: the frame and the moment it started from.
pub(super) struct Playback {
    from: usize,
    started: Instant,
    _tick: Task<()>,
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Whether the saved edits were changed after `video` was written; unknown times count as changed.
pub(super) fn edits_newer_than(dir: &Path, video: &Path) -> bool {
    match (modified(&dir.join(EDITED_MASKS)), modified(video)) {
        (Some(edits), Some(video)) => edits > video,
        _ => true,
    }
}

impl ReviewView {
    /// The rendered video to compare with: this session's last render; else, with saved edits, the
    /// render of an earlier session; else the job's output.
    pub(super) fn find_output(&self) -> Option<PathBuf> {
        let dir = &self.session.run().dir;
        if let Some(report) = self.session.last_render() {
            return report.output.is_file().then(|| report.output.clone());
        }
        let earlier = dir.join(EDITED_VIDEO);
        if self.session.is_edited() && earlier.is_file() {
            return Some(earlier);
        }
        let delivered = dir.join(DELIVERED_VIDEO);
        delivered.is_file().then_some(delivered)
    }

    /// The file the stage shows.
    pub(super) fn video(&self) -> Video {
        match (&self.output, self.showing_output) {
            (Some(path), true) => Video::Output { path: path.clone(), version: self.output_version },
            _ => Video::Source,
        }
    }

    /// The output was made from masks older than the current ones.
    pub(super) fn output_is_stale(&self) -> bool {
        if self.session.last_render().is_some() || self.edited_since_render {
            return self.edited_since_render;
        }
        match &self.output {
            Some(path) if path.ends_with(EDITED_VIDEO) => self.earlier_render_is_stale,
            _ => self.session.is_edited(),
        }
    }

    /// Shows the source or the rendered output; the output takes no edits.
    pub(super) fn show_output(&mut self, on: bool, cx: &mut Context<Self>) {
        let on = on && !self.busy && self.output.is_some();
        if on == self.showing_output {
            return;
        }
        self.showing_output = on;
        if on {
            self.drawing = false;
            self.draft = None;
            self.session.clear_selection();
        }
        self.request_frame();
        cx.notify();
    }

    pub(super) fn is_playing(&self) -> bool {
        self.playback.is_some()
    }

    /// Starts playing from the current frame (from the start at the last one), or pauses.
    pub(super) fn toggle_play(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // A clicked button keeps focus otherwise, and Space would press it as well.
        window.focus(&self.focus, cx);
        if self.playback.take().is_some() {
            cx.notify();
            return;
        }
        if self.session.index() + 1 >= self.session.len() {
            self.session.go_to(0);
            self.request_frame();
        }
        self.drawing = false;
        self.draft = None;
        let tick = cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(TICK).await;
                let playing = this.update(cx, |view, cx| view.advance_playback(cx));
                if !matches!(playing, Ok(true)) {
                    break;
                }
            }
        });
        let started = cx.background_executor().now();
        self.playback = Some(Playback { from: self.session.index(), started, _tick: tick });
        cx.notify();
    }

    pub(super) fn stop_playback(&mut self, cx: &mut Context<Self>) {
        if self.playback.take().is_some() {
            cx.notify();
        }
    }

    /// Moving by hand while playing goes on playing from the new frame.
    pub(super) fn restart_playback_here(&mut self, cx: &mut Context<Self>) {
        let now = cx.background_executor().now();
        if let Some(playback) = &mut self.playback {
            (playback.from, playback.started) = (self.session.index(), now);
        }
    }

    /// Shows the frame due now; returns whether playback goes on. Frames that decode too late are
    /// skipped, so the picture keeps to the clock.
    fn advance_playback(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(playback) = &self.playback else { return false };
        let elapsed = cx.background_executor().now().saturating_duration_since(playback.started);
        let due = self.session.index_at(self.session.seconds(playback.from) + elapsed.as_secs_f64());
        if due != self.session.index() {
            self.session.go_to(due);
            self.request_frame();
            cx.notify();
        }
        if due + 1 >= self.session.len() {
            self.playback = None;
            cx.notify();
            return false;
        }
        true
    }
}
