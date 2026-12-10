//! The review window: header, stage with mask overlay, toolbar, timeline, side lists.

mod colours;
mod panels;
mod playback;
mod shell;
#[cfg(feature = "shot")]
pub mod shot;
mod stage;
#[cfg(test)]
mod tests;
mod timeline;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anon_pipeline::{Models, PipelineError};
use futures::StreamExt as _;
use futures::channel::mpsc::UnboundedReceiver;
use gpui_kit::component::ActiveTheme as _;
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;

use crate::edit::Edit;
use crate::frames::{FrameError, FrameRequest, Frames, Still};
use crate::process::Tracker;
use crate::run::Run;
use crate::session::{RenderReport, Session};

pub(crate) use shell::Shell;

/// How long "Reset edits" waits for the confirming second click.
const RESET_CONFIRM: Duration = Duration::from_secs(4);
/// Drawn boxes smaller than this (source pixels, either side) are taken as a stray click.
const MIN_BOX: i32 = 6;
/// Bindings of the review keys; they stay off while a text field has focus.
const KEY_CONTEXT: &str = "Review";

actions!(
    review,
    [
        PrevFrame,
        NextFrame,
        BackTen,
        ForwardTen,
        FirstFrame,
        LastFrame,
        MarkFrom,
        MarkTo,
        ToggleDraw,
        TogglePreview,
        RemoveSelected,
        SelectNextBox,
        Cancel,
        TogglePlay,
        ToggleOutput,
        Quit,
        OpenVideo
    ]
);

/// Emitted by the review when the reviewer closes it, to go back to the start screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CloseReview;

/// Opens the application window and blocks until it is closed: the review of `run` when given, else
/// the start screen, where a video can be opened, processed and then reviewed. `models` run the
/// detectors.
pub fn open(run: Option<Run>, models: Models) {
    gpui_kit::application().run(move |cx| {
        gpui_kit::init(cx);
        bind_keys(cx);
        cx.on_action(|_: &Quit, cx| cx.quit());
        cx.on_window_closed(|cx, _| cx.quit()).detach();
        let options = WindowOptions {
            titlebar: Some(TitlebarOptions {
                title: Some("Anonymizer".into()),
                ..TitlebarOptions::default()
            }),
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(
                None,
                size(px(1440.), px(900.)),
                cx,
            ))),
            ..WindowOptions::default()
        };
        gpui_kit::open_window(options, cx, move |window, cx| {
            cx.new(|cx| Shell::new(run, models, crate::recent::default_file(), window, cx))
        })
        .detach_and_log_err(cx);
    });
}

/// The app-wide shortcuts: ⌘ on macOS, Ctrl elsewhere (gpui's static key parser has no
/// `secondary-`).
#[cfg(target_os = "macos")]
mod shortcut {
    pub const QUIT: &str = "cmd-q";
    pub const OPEN: &str = "cmd-o";
    pub const OPEN_LABEL: &str = "⌘O";
}
#[cfg(not(target_os = "macos"))]
mod shortcut {
    pub const QUIT: &str = "ctrl-q";
    pub const OPEN: &str = "ctrl-o";
    pub const OPEN_LABEL: &str = "Ctrl+O";
}

fn bind_keys(cx: &mut App) {
    let review = Some("Review && !Input");
    cx.bind_keys([
        KeyBinding::new("left", PrevFrame, review),
        KeyBinding::new("right", NextFrame, review),
        KeyBinding::new("shift-left", BackTen, review),
        KeyBinding::new("shift-right", ForwardTen, review),
        KeyBinding::new("home", FirstFrame, review),
        KeyBinding::new("end", LastFrame, review),
        KeyBinding::new("[", MarkFrom, review),
        KeyBinding::new("]", MarkTo, review),
        KeyBinding::new("d", ToggleDraw, review),
        KeyBinding::new("p", TogglePreview, review),
        KeyBinding::new("delete", RemoveSelected, review),
        KeyBinding::new("backspace", RemoveSelected, review),
        KeyBinding::new("s", SelectNextBox, review),
        KeyBinding::new("escape", Cancel, review),
        KeyBinding::new("space", TogglePlay, review),
        KeyBinding::new("o", ToggleOutput, review),
        KeyBinding::new(shortcut::QUIT, Quit, None),
        KeyBinding::new(shortcut::OPEN, OpenVideo, None),
    ]);
}

fn run_name(run: &Run) -> String {
    file_name(&run.dir)
}

/// The last part of `path`, or all of it when it has none.
fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
}

/// The status line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Status {
    text: SharedString,
    bad: bool,
}

/// A box being dragged out on the stage, in stage-relative pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Draft {
    start: Point<Pixels>,
    end: Point<Pixels>,
}

/// The window's root view.
pub struct ReviewView {
    session: Session,
    models: Arc<Models>,
    focus: FocusHandle,
    from_input: Entity<InputState>,
    to_input: Entity<InputState>,
    frames: Frames,
    /// Bumped on every frame request.
    generation: u64,
    /// Generation of the frame on screen.
    shown: u64,
    image: Option<Arc<RenderImage>>,
    loading: bool,
    preview: bool,
    drawing: bool,
    draft: Option<Draft>,
    scrubbing: bool,
    /// Last laid-out bounds of the stage and the timeline, for mouse handling.
    stage: Bounds<Pixels>,
    timeline: Bounds<Pixels>,
    busy: bool,
    /// Progress of the render in flight.
    render_progress: Option<Arc<Tracker>>,
    reset_armed: Option<Task<()>>,
    status: Status,
    /// The rendered video, when there is one (see [`ReviewView::find_output`]).
    output: Option<PathBuf>,
    /// Bumped whenever a render rewrites the output.
    output_version: u64,
    showing_output: bool,
    edited_since_render: bool,
    /// The saved edits are newer than the render an earlier session left; checked once on open.
    earlier_render_is_stale: bool,
    playback: Option<playback::Playback>,
    _frames_task: Task<()>,
}

impl ReviewView {
    fn new(
        session: Session,
        frames: Frames,
        mut inbox: UnboundedReceiver<(u64, Result<Still, FrameError>)>,
        models: Arc<Models>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus = cx.focus_handle();
        let from_input = cx.new(|cx| InputState::new(window, cx).default_value("0"));
        let to_input = cx.new(|cx| InputState::new(window, cx).default_value("0"));
        for input in [&from_input, &to_input] {
            cx.subscribe_in(input, window, |this, _, event: &InputEvent, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                    this.apply_range_inputs(window, cx);
                }
            })
            .detach();
        }
        let frames_task = cx.spawn_in(window, async move |this, cx| {
            while let Some((generation, result)) = inbox.next().await {
                if this
                    .update_in(cx, |view, window, cx| view.show_still(generation, result, window, cx))
                    .is_err()
                {
                    break;
                }
            }
        });
        window.focus(&focus, cx);
        let mut view = Self {
            session,
            models,
            focus,
            from_input,
            to_input,
            frames,
            generation: 0,
            shown: 0,
            image: None,
            loading: false,
            preview: false,
            drawing: false,
            draft: None,
            scrubbing: false,
            stage: Bounds::default(),
            timeline: Bounds::default(),
            busy: false,
            render_progress: None,
            reset_armed: None,
            status: Status::default(),
            output: None,
            output_version: 0,
            showing_output: false,
            edited_since_render: false,
            earlier_render_is_stale: false,
            playback: None,
            _frames_task: frames_task,
        };
        view.output = view.find_output();
        if let Some(path) = &view.output {
            view.earlier_render_is_stale = playback::edits_newer_than(&view.session.run().dir, path);
        }
        view.request_frame();
        view
    }

    /// Frees the frame on screen; called when the review closes, so its GPU memory goes with it.
    fn release(&mut self, window: &mut Window) {
        self.playback = None;
        if let Some(image) = self.image.take() {
            window.drop_image(image).ok();
        }
    }

    fn close(&mut self, cx: &mut Context<Self>) {
        if !self.busy {
            cx.emit(CloseReview);
        }
    }

    fn set_status(&mut self, text: impl Into<SharedString>, bad: bool) {
        self.status = Status { text: text.into(), bad };
    }

    // ---------- frames ----------

    fn request_frame(&mut self) {
        let index = self.session.index();
        let Some(pts) = self.session.frame().map(|f| f.pts) else { return };
        self.generation += 1;
        self.loading = true;
        self.frames.request(FrameRequest {
            index,
            pts,
            video: self.video(),
            preview: (self.preview && !self.showing_output).then(|| self.session.regions(index)),
            generation: self.generation,
        });
    }

    fn show_still(
        &mut self,
        generation: u64,
        result: Result<Still, FrameError>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let current = generation == self.generation;
        if current {
            self.loading = false;
        }
        match result {
            // Older frames still show while scrubbing; only a newer one may replace the picture.
            Ok(still) if generation > self.shown => {
                let Some(buffer) = image::RgbaImage::from_raw(still.width, still.height, still.bgra) else {
                    self.set_status("Decoded frame has the wrong size.", true);
                    return;
                };
                let image = Arc::new(RenderImage::new(vec![image::Frame::new(buffer)]));
                if let Some(old) = self.image.replace(image) {
                    // Frees the old frame's GPU atlas space; failing only leaves it to the cache.
                    window.drop_image(old).ok();
                }
                self.shown = generation;
            }
            Ok(_) => {}
            Err(error) if current => {
                self.set_status(format!("Cannot show frame {}: {error}", self.session.index()), true)
            }
            Err(_) => {}
        }
        cx.notify();
    }

    // ---------- navigation and range ----------

    fn go_to(&mut self, index: usize, cx: &mut Context<Self>) {
        if index != self.session.index() {
            self.session.go_to(index);
            self.request_frame();
            self.restart_playback_here(cx);
        }
        cx.notify();
    }

    fn step(&mut self, delta: isize, cx: &mut Context<Self>) {
        self.go_to(self.session.index().saturating_add_signed(delta), cx);
    }

    fn set_range(&mut self, a: usize, b: usize, window: &mut Window, cx: &mut Context<Self>) {
        self.session.set_range(a, b);
        self.sync_range_inputs(window, cx);
        cx.notify();
    }

    fn sync_range_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (from, to) = self.session.range();
        self.from_input.update(cx, |input, cx| input.set_value(from.to_string(), window, cx));
        self.to_input.update(cx, |input, cx| input.set_value(to.to_string(), window, cx));
    }

    fn apply_range_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let parse =
            |input: &Entity<InputState>, cx: &App| input.read(cx).value().trim().parse::<usize>().ok();
        match (parse(&self.from_input, cx), parse(&self.to_input, cx)) {
            (Some(from), Some(to)) => self.set_range(from, to, window, cx),
            _ => {
                self.set_status("From and To take frame numbers.", true);
                self.sync_range_inputs(window, cx);
                cx.notify();
            }
        }
    }

    /// Selects frames `a..=b` and shows the first.
    fn jump(&mut self, a: usize, b: usize, window: &mut Window, cx: &mut Context<Self>) {
        self.set_range(a, b, window, cx);
        self.go_to(a, cx);
        window.focus(&self.focus, cx);
    }

    // ---------- edits ----------

    fn edit(&mut self, edit: &Edit, description: &str, cx: &mut Context<Self>) {
        match self.session.edit(edit) {
            Ok(changed) => {
                self.edited_since_render = true;
                let plural = if changed == 1 { "" } else { "s" };
                self.set_status(format!("{description}: {changed} frame{plural} changed."), false);
                self.request_frame();
            }
            Err(error) => self.set_status(error.to_string(), true),
        }
        cx.notify();
    }

    fn remove_selected(&mut self, cx: &mut Context<Self>) {
        let Some(track) = self.session.selected() else { return };
        if self.busy || self.showing_output {
            return;
        }
        let (from, to) = self.session.range();
        self.edit(&Edit::Remove { from, to, track }, &format!("Removed track {track}"), cx);
    }

    fn clear_range(&mut self, cx: &mut Context<Self>) {
        if self.busy || self.showing_output {
            return;
        }
        let (from, to) = self.session.range();
        self.edit(&Edit::Clear { from, to }, "Cleared the range", cx);
    }

    fn toggle_draw(&mut self, on: bool, cx: &mut Context<Self>) {
        self.drawing = on && !self.busy && !self.showing_output;
        self.draft = None;
        if self.drawing {
            self.stop_playback(cx);
        }
        let (from, to) = self.session.range();
        let text = if self.drawing {
            format!("Drag a box; it is added to frames {from}–{to}.")
        } else {
            String::new()
        };
        self.set_status(text, false);
        cx.notify();
    }

    fn toggle_preview(&mut self, cx: &mut Context<Self>) {
        if self.showing_output {
            return;
        }
        self.preview = !self.preview;
        self.request_frame();
        cx.notify();
    }

    /// Selects the next box on this frame, so boxes can be picked without a mouse.
    fn select_next_box(&mut self, cx: &mut Context<Self>) {
        if self.showing_output {
            return;
        }
        let mut tracks: Vec<u64> =
            self.session.frame().map(|f| f.masks.iter().map(|m| m.5).collect()).unwrap_or_default();
        tracks.dedup();
        let next = match self.session.selected().and_then(|t| tracks.iter().position(|&x| x == t)) {
            Some(i) => tracks.get(i + 1).copied(),
            None => tracks.first().copied(),
        };
        self.session.clear_selection();
        if let Some(track) = next {
            self.session.toggle_select(track);
        }
        cx.notify();
    }

    // ---------- reset and render ----------

    fn reset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.busy || !self.session.is_edited() {
            return;
        }
        if self.reset_armed.take().is_none() {
            self.reset_armed = Some(cx.spawn(async move |this, cx| {
                cx.background_executor().timer(RESET_CONFIRM).await;
                this.update(cx, |view, cx| {
                    view.reset_armed = None;
                    cx.notify();
                })
                .ok();
            }));
            cx.notify();
            return;
        }
        match self.session.reset() {
            Ok(()) => {
                self.set_status("Edits discarded; back to masks.json.", false);
                self.stop_playback(cx);
                self.edited_since_render = false;
                self.output = self.find_output();
                self.showing_output &= self.output.is_some();
                self.request_frame();
                self.sync_range_inputs(window, cx);
            }
            Err(error) => self.set_status(error.to_string(), true),
        }
        cx.notify();
    }

    fn render_and_verify(&mut self, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        self.stop_playback(cx);
        // The render rewrites the output file; show the source until it is done.
        self.show_output(false, cx);
        self.busy = true;
        self.drawing = false;
        self.draft = None;
        self.set_status("Rendering the edited masks and scanning the result for leaks…", false);
        let job = self.session.render_job();
        let models = Arc::clone(&self.models);
        let tracker = Arc::new(Tracker::default());
        let worker_tracker = Arc::clone(&tracker);
        let (done, mut result) = futures::channel::oneshot::channel();
        let spawned = std::thread::Builder::new().name("render".to_owned()).spawn(move || {
            // The window may have closed; the result is then of no use.
            done.send(job.run(&models, &worker_tracker)).ok();
        });
        if let Err(error) = spawned {
            self.busy = false;
            self.set_status(format!("Cannot start rendering: {error}"), true);
            cx.notify();
            return;
        }
        self.render_progress = Some(tracker);
        // Polled, not awaited: a wake from the render thread would come from outside gpui's test
        // scheduler. Each poll also redraws the progress.
        cx.spawn(async move |this, cx| {
            let report = loop {
                cx.background_executor().timer(shell::POLL).await;
                match result.try_recv() {
                    Ok(Some(report)) => break Some(report),
                    Ok(None) => {
                        if this.update(cx, |_, cx| cx.notify()).is_err() {
                            return;
                        }
                    }
                    Err(_) => break None,
                }
            };
            this.update(cx, |view, cx| view.finish_render(report, cx)).ok();
        })
        .detach();
        cx.notify();
    }

    fn finish_render(&mut self, result: Option<Result<RenderReport, PipelineError>>, cx: &mut Context<Self>) {
        self.busy = false;
        self.render_progress = None;
        match result {
            Some(Ok(report)) => {
                let leaks = report.verify.leak_candidates.len();
                let ssim =
                    report.verify.ssim_unmasked_mean.map_or_else(|| "n/a".to_owned(), |s| format!("{s:.4}"));
                let plural = if leaks == 1 { "" } else { "s" };
                self.set_status(
                    format!(
                        "Rendered {} frames in {}s → {}. {leaks} leak candidate{plural}, unmasked SSIM \
                         {ssim}. Showing the output; O switches back to the source.",
                        report.frames,
                        report.seconds,
                        file_name(&report.output)
                    ),
                    false,
                );
                self.session.finish_render(report);
                self.edited_since_render = false;
                self.output_version += 1;
                self.output = self.find_output();
                self.show_output(true, cx);
            }
            Some(Err(error)) => self.set_status(format!("Render failed: {error}"), true),
            None => self.set_status("Render stopped unexpectedly.", true),
        }
        cx.notify();
    }

    // ---------- keys ----------

    fn on_cancel(&mut self, _: &Cancel, _: &mut Window, cx: &mut Context<Self>) {
        self.toggle_draw(false, cx);
        self.session.clear_selection();
        cx.notify();
    }

    fn on_mark_from(&mut self, _: &MarkFrom, window: &mut Window, cx: &mut Context<Self>) {
        self.session.mark_from();
        self.sync_range_inputs(window, cx);
        cx.notify();
    }

    fn on_mark_to(&mut self, _: &MarkTo, window: &mut Window, cx: &mut Context<Self>) {
        self.session.mark_to();
        self.sync_range_inputs(window, cx);
        cx.notify();
    }
}

impl EventEmitter<CloseReview> for ReviewView {}

impl Render for ReviewView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let (background, foreground) = (theme.background, theme.foreground);
        div()
            .id("review")
            .key_context(KEY_CONTEXT)
            .test_support()
            .track_focus(&self.focus)
            .on_action(cx.listener(|this, _: &PrevFrame, _, cx| this.step(-1, cx)))
            .on_action(cx.listener(|this, _: &NextFrame, _, cx| this.step(1, cx)))
            .on_action(cx.listener(|this, _: &BackTen, _, cx| this.step(-10, cx)))
            .on_action(cx.listener(|this, _: &ForwardTen, _, cx| this.step(10, cx)))
            .on_action(cx.listener(|this, _: &FirstFrame, _, cx| this.go_to(0, cx)))
            .on_action(cx.listener(|this, _: &LastFrame, _, cx| this.go_to(usize::MAX, cx)))
            .on_action(cx.listener(Self::on_mark_from))
            .on_action(cx.listener(Self::on_mark_to))
            .on_action(cx.listener(|this, _: &ToggleDraw, _, cx| this.toggle_draw(!this.drawing, cx)))
            .on_action(cx.listener(|this, _: &TogglePreview, _, cx| this.toggle_preview(cx)))
            .on_action(cx.listener(|this, _: &RemoveSelected, _, cx| this.remove_selected(cx)))
            .on_action(cx.listener(|this, _: &SelectNextBox, _, cx| this.select_next_box(cx)))
            .on_action(cx.listener(Self::on_cancel))
            .on_action(cx.listener(|this, _: &TogglePlay, window, cx| this.toggle_play(window, cx)))
            .on_action(
                cx.listener(|this, _: &ToggleOutput, _, cx| this.show_output(!this.showing_output, cx)),
            )
            .on_mouse_move(cx.listener(Self::pointer_move))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::pointer_up))
            .size_full()
            .flex()
            .flex_col()
            .bg(background)
            .text_color(foreground)
            .text_sm()
            .child(self.render_header(cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .child(self.render_main(window, cx))
                    .child(self.render_sidebar(cx)),
            )
    }
}
