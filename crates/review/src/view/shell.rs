//! The window's root: a start screen to open a video or a recently reviewed one, a progress screen
//! while a video is processed, then the review of the result.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anon_detect::{Backend, probe_gpu, processor_name};
use anon_pipeline::{JobOutcome, Models, PipelineError, Stage};
use futures::channel::mpsc::unbounded;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::progress::Progress as ProgressBar;
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Selectable as _, Sizable as _, h_flex, v_flex,
};
use gpui_kit::*;

use super::{CloseReview, OpenVideo, ReviewView, file_name, run_name};
use crate::frames::Frames;
use crate::process::{JobResult, Processing, claim_output_dir, overall_fraction};
use crate::recent::{self, Recent};
use crate::run::{Run, RunError};
use crate::session::Session;

/// How often the progress screen redraws.
pub(super) const POLL: Duration = Duration::from_millis(100);
/// Title of the window outside a review.
const APP_TITLE: &str = "Anonymizer";
/// The logo, 256 px square (sharp at 96 pt on a 2x display).
const LOGO_PNG: &[u8] = include_bytes!("../../../../assets/logo-256.png");

/// A message on the start screen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Notice {
    pub(super) text: SharedString,
    pub(super) bad: bool,
    pub(super) details: Vec<SharedString>,
}

/// What the start-up probe found out about the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Gpu {
    Probing,
    Found(Backend),
    Missing,
}

pub(super) enum Screen {
    Home,
    Processing { job: Processing, _poll: Task<()> },
    Review(Entity<ReviewView>),
}

/// The window's root view.
pub struct Shell {
    pub(super) screen: Screen,
    models: Arc<Models>,
    focus: FocusHandle,
    logo: Arc<Image>,
    pub(super) notice: Option<Notice>,
    /// Reviews opened lately, newest first, and the file they are kept in.
    pub(super) recent: Vec<Recent>,
    recent_file: Option<PathBuf>,
    pub(super) gpu: Gpu,
    /// The backend used when the GPU is chosen: the one named on the command line, else `Auto`.
    gpu_request: Backend,
    processor: Option<String>,
    _probe: Task<()>,
}

impl Shell {
    pub(super) fn new(
        start: Option<Run>,
        models: Models,
        recent_file: Option<PathBuf>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let gpu_request = if models.backend == Backend::Cpu { Backend::Auto } else { models.backend };
        let probe = Self::start_probe(models.yunet.clone(), gpu_request, cx);
        let mut shell = Self {
            screen: Screen::Home,
            models: Arc::new(models),
            focus,
            logo: Arc::new(Image::from_bytes(ImageFormat::Png, LOGO_PNG.to_vec())),
            notice: None,
            recent: recent_file.as_deref().map(recent::load).unwrap_or_default(),
            recent_file,
            gpu: Gpu::Probing,
            gpu_request,
            processor: None,
            _probe: probe,
        };
        window.set_window_title(APP_TITLE);
        if let Some(run) = start {
            shell.show_run(run, window, cx);
        }
        shell
    }

    /// Finds out on a worker thread whether `backend` really starts, then reports it to the window.
    /// A thread that cannot start drops the sender, which reads as no GPU.
    fn start_probe(yunet: PathBuf, backend: Backend, cx: &mut Context<Self>) -> Task<()> {
        let (done, mut result) = futures::channel::oneshot::channel();
        std::thread::Builder::new()
            .name("gpu-probe".to_owned())
            .spawn(move || {
                done.send((probe_gpu(&yunet, backend), processor_name())).ok();
            })
            .ok();
        // Polled like a job, not awaited: a wake from the probe thread would come from outside gpui's
        // test scheduler.
        cx.spawn(async move |this, cx| {
            let (gpu, processor) = loop {
                match result.try_recv() {
                    Ok(Some(answer)) => break answer,
                    Ok(None) => cx.background_executor().timer(POLL).await,
                    Err(_) => break (None, None),
                }
            };
            this.update(cx, |this, cx| this.gpu_probed(gpu, processor, cx)).ok();
        })
    }

    /// Records the probe's answer; without a usable GPU, a GPU choice becomes the CPU.
    pub(super) fn gpu_probed(
        &mut self,
        gpu: Option<Backend>,
        processor: Option<String>,
        cx: &mut Context<Self>,
    ) {
        self.gpu = gpu.map_or(Gpu::Missing, Gpu::Found);
        self.processor = processor;
        if self.gpu == Gpu::Missing && self.uses_gpu() {
            self.set_models_backend(Backend::Cpu);
        }
        cx.notify();
    }

    /// Whether the detectors are set to run on the GPU.
    pub(super) fn uses_gpu(&self) -> bool {
        self.models.backend != Backend::Cpu
    }

    /// Chooses the GPU or the CPU for the next video and review (not while one is processed).
    pub(super) fn choose_gpu(&mut self, gpu: bool, cx: &mut Context<Self>) {
        if !self.idle() || (gpu && self.gpu == Gpu::Missing) {
            return;
        }
        self.set_models_backend(if gpu { self.gpu_request } else { Backend::Cpu });
        cx.notify();
    }

    fn set_models_backend(&mut self, backend: Backend) {
        let mut models = Models::clone(&self.models);
        models.backend = backend;
        self.models = Arc::new(models);
    }

    /// Where the detectors run, in words, e.g. `GPU (CoreML)` or `CPU`.
    pub(super) fn device_label(&self) -> String {
        if self.uses_gpu() { self.gpu_label() } else { "CPU".to_owned() }
    }

    /// The GPU, named once the probe found its backend.
    fn gpu_label(&self) -> String {
        match self.gpu {
            Gpu::Found(backend) => format!("GPU ({})", backend.name()),
            Gpu::Probing | Gpu::Missing => "GPU".to_owned(),
        }
    }

    fn notify_home(&mut self, text: impl Into<SharedString>, bad: bool, details: Vec<SharedString>) {
        self.notice = Some(Notice { text: text.into(), bad, details });
    }

    #[cfg(any(test, feature = "shot"))]
    pub(super) fn screen_name(&self) -> &'static str {
        match self.screen {
            Screen::Home => "home",
            Screen::Processing { .. } => "processing",
            Screen::Review(_) => "review",
        }
    }

    fn idle(&self) -> bool {
        matches!(self.screen, Screen::Home)
    }

    // ---------- choosing what to open ----------

    fn pick(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.idle() {
            return;
        }
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Anonymize".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            let picked = match paths.await {
                Ok(Ok(Some(paths))) => paths.into_iter().next(),
                Ok(Ok(None)) | Err(_) => None,
                Ok(Err(error)) => {
                    this.update(cx, |this, cx| {
                        this.notify_home(format!("Cannot show the file dialog: {error}"), true, Vec::new());
                        cx.notify();
                    })
                    .ok();
                    None
                }
            };
            if let Some(path) = picked {
                this.update_in(cx, |this, window, cx| this.open_path(path, window, cx)).ok();
            }
        })
        .detach();
    }

    /// Processes a video file, or opens a run folder (for the CLI's screenshots and tests; the window
    /// itself offers videos and recent reviews only).
    pub(super) fn open_path(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        if !self.idle() {
            return;
        }
        if path.is_dir() {
            self.open_run(&path, None, window, cx);
        } else {
            self.process(path, window, cx);
        }
    }

    fn on_drop(&mut self, paths: &ExternalPaths, window: &mut Window, cx: &mut Context<Self>) {
        let Some(path) = paths.paths().first() else { return };
        if path.is_dir() {
            self.notify_home("Drop a video file; earlier results are listed under Recent.", true, Vec::new());
            cx.notify();
        } else {
            self.open_path(path.clone(), window, cx);
        }
    }

    /// Opens the review of a recent entry; when its run folder is gone but the video is not, the video
    /// is anonymized again.
    pub(super) fn open_recent(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(entry) = self.recent.get(index).cloned() else { return };
        if !self.idle() {
            return;
        }
        if entry.run.is_dir() {
            let source = entry.video.is_file().then_some(entry.video.as_path());
            self.open_run(&entry.run, source, window, cx);
        } else if entry.video.is_file() {
            self.process(entry.video, window, cx);
        } else {
            self.recent.remove(index);
            self.save_recent();
            self.notify_home(
                format!("{} and its results are no longer there.", entry.video.display()),
                true,
                Vec::new(),
            );
            cx.notify();
        }
    }

    fn remember(&mut self, run: &Run) {
        self.recent = recent::push(&self.recent, Recent::now(run.source.clone(), run.dir.clone()));
        self.save_recent();
    }

    fn save_recent(&self) {
        if let Some(file) = &self.recent_file {
            // The list is a convenience; failing to keep it must not get in the way of a review.
            recent::save(file, &self.recent).ok();
        }
    }

    // ---------- processing ----------

    fn process(&mut self, input: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let started = claim_output_dir(&input)
            .and_then(|out| Processing::start(input.clone(), out, Models::clone(&self.models)));
        let job = match started {
            Ok(job) => job,
            Err(error) => {
                self.notify_home(format!("Cannot process {}: {error}", input.display()), true, Vec::new());
                cx.notify();
                return;
            }
        };
        self.notice = None;
        window.set_window_title(&format!("{} · {APP_TITLE}", file_name(&input)));
        let poll = cx.spawn_in(window, async move |this, cx| {
            loop {
                cx.background_executor().timer(POLL).await;
                let finished = this.update_in(cx, |this, window, cx| {
                    let Screen::Processing { job, .. } = &mut this.screen else { return true };
                    match job.result.try_recv() {
                        Ok(None) => {
                            cx.notify();
                            false
                        }
                        Ok(Some(result)) => {
                            this.finish(Some(result), window, cx);
                            true
                        }
                        Err(_) => {
                            this.finish(None, window, cx);
                            true
                        }
                    }
                });
                if finished.unwrap_or(true) {
                    break;
                }
            }
        });
        self.screen = Screen::Processing { job, _poll: poll };
        cx.notify();
    }

    /// Asks the running job to stop; it removes its incomplete output folder.
    pub(super) fn cancel_job(&mut self, cx: &mut Context<Self>) {
        if let Screen::Processing { job, .. } = &self.screen {
            job.tracker.cancel();
            cx.notify();
        }
    }

    fn finish(&mut self, result: Option<JobResult>, window: &mut Window, cx: &mut Context<Self>) {
        let Screen::Processing { job, .. } = std::mem::replace(&mut self.screen, Screen::Home) else {
            return;
        };
        window.set_window_title(APP_TITLE);
        let name = file_name(&job.input);
        match result {
            Some(Ok(JobOutcome::Delivered { .. })) => {
                self.open_run(&job.out_dir, Some(&job.input), window, cx)
            }
            Some(Ok(JobOutcome::Rejected { issues })) => self.notify_home(
                format!(
                    "{name} was rejected by the quality check; details in {}.",
                    job.out_dir.join(anon_pipeline::REPORT_FILE).display()
                ),
                true,
                issues.into_iter().map(SharedString::from).collect(),
            ),
            Some(Err(PipelineError::Cancelled)) => self.notify_home(
                format!("Processing {name} was cancelled; its incomplete output folder was removed."),
                false,
                Vec::new(),
            ),
            Some(Err(error)) => {
                self.notify_home(format!("Processing {name} failed: {error}"), true, Vec::new())
            }
            None => self.notify_home(format!("Processing {name} stopped unexpectedly."), true, Vec::new()),
        }
        cx.notify();
    }

    // ---------- review ----------

    fn open_run(&mut self, dir: &Path, source: Option<&Path>, window: &mut Window, cx: &mut Context<Self>) {
        match Run::open(dir, source) {
            Ok(run) => self.show_run(run, window, cx),
            Err(RunError::SourceMissing(missing)) => {
                self.ask_for_source(dir.to_owned(), &missing, window, cx)
            }
            Err(error) => {
                self.notify_home(format!("Cannot open {}: {error}", dir.display()), true, Vec::new());
                cx.notify();
            }
        }
    }

    /// The run names a video that is not where it was; asks where it is now.
    fn ask_for_source(&mut self, dir: PathBuf, missing: &Path, window: &mut Window, cx: &mut Context<Self>) {
        self.notify_home(
            format!("The source video {} has moved; choose it to open the run.", missing.display()),
            false,
            Vec::new(),
        );
        cx.notify();
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Use as source".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await
                && let Some(source) = paths.into_iter().next()
            {
                this.update_in(cx, |this, window, cx| this.open_run(&dir, Some(&source), window, cx)).ok();
            }
        })
        .detach();
    }

    fn show_run(&mut self, run: Run, window: &mut Window, cx: &mut Context<Self>) {
        let (replies, inbox) = unbounded();
        let frames = match Frames::start(run.source.clone(), replies) {
            Ok(frames) => frames,
            Err(error) => {
                self.notify_home(format!("Cannot start decoding: {error}"), true, Vec::new());
                cx.notify();
                return;
            }
        };
        window.set_window_title(&format!("{} · Anonymization review", run_name(&run)));
        self.remember(&run);
        let models = Arc::clone(&self.models);
        let review = cx.new(|cx| ReviewView::new(Session::new(run), frames, inbox, models, window, cx));
        cx.subscribe_in(&review, window, |this, _, _: &CloseReview, window, cx| {
            this.close_review(window, cx)
        })
        .detach();
        self.notice = None;
        self.screen = Screen::Review(review);
        cx.notify();
    }

    fn close_review(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Screen::Review(review) = std::mem::replace(&mut self.screen, Screen::Home) {
            review.update(cx, |review, _| review.release(window));
        }
        window.set_window_title(APP_TITLE);
        window.focus(&self.focus, cx);
        cx.notify();
    }

    // ---------- drawing ----------

    fn render_home(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let muted = theme.muted_foreground;
        let notice = self.notice.as_ref().map(|notice| {
            let colour = if notice.bad { theme.danger } else { theme.foreground };
            v_flex()
                .id("notice")
                .test_support()
                .max_w(px(640.))
                .gap_1()
                .p_3()
                .rounded_md()
                .border_1()
                .border_color(if notice.bad { theme.danger } else { theme.border })
                .text_color(colour)
                .child(notice.text.clone())
                .children(notice.details.iter().map(|d| div().text_xs().child(format!("• {d}"))))
        });
        v_flex()
            .size_full()
            .items_center()
            .justify_center()
            .gap_4()
            .child(img(Arc::clone(&self.logo)).size(px(96.)))
            .child(div().text_2xl().font_weight(FontWeight::SEMIBOLD).child(APP_TITLE))
            .child(
                div().text_color(muted).child(
                    "Removes faces from head- and wrist-camera video and keeps hands, tools and timing.",
                ),
            )
            .child(
                div().flex().gap_2().child(
                    Button::new("open-video")
                        .label("Open video…")
                        .primary()
                        .large()
                        .tooltip(format!("Choose a video to anonymize ({})", super::shortcut::OPEN_LABEL))
                        .on_click(cx.listener(|this, _, window, cx| this.pick(window, cx))),
                ),
            )
            .child(div().text_xs().text_color(muted).child(
                "Or drop a video here. Results go to a new <name>-anonymized folder beside the video.",
            ))
            .child(self.render_device(cx))
            .children(notice)
            .children(self.render_recent(cx))
    }

    /// The GPU / CPU choice, with what the probe found.
    fn render_device(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        let on = self.processor.as_ref().map(|p| format!(" on {p}")).unwrap_or_default();
        let found = match self.gpu {
            Gpu::Probing => "detecting the GPU…".to_owned(),
            Gpu::Found(backend) => format!("{} found{on}", backend.name()),
            Gpu::Missing => format!("no usable GPU found{on}"),
        };
        let gpu = self.uses_gpu();
        h_flex()
            .id("device")
            .test_support()
            .gap_2()
            .text_xs()
            .child(div().text_color(muted).child("Run on"))
            .child(
                Button::new("device-gpu")
                    .label(self.gpu_label())
                    .small()
                    .selected(gpu)
                    .disabled(self.gpu == Gpu::Missing)
                    .tooltip("Detectors on the GPU; falls back to the CPU if it cannot start")
                    .on_click(cx.listener(|this, _, _, cx| this.choose_gpu(true, cx))),
            )
            .child(
                Button::new("device-cpu")
                    .label("CPU")
                    .small()
                    .selected(!gpu)
                    .tooltip("Detectors on the CPU: slower, identical results run to run")
                    .on_click(cx.listener(|this, _, _, cx| this.choose_gpu(false, cx))),
            )
            .child(div().text_color(muted).child(found))
    }

    /// The recent reviews, newest first; nothing when there are none.
    fn render_recent(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        if self.recent.is_empty() {
            return None;
        }
        let muted = cx.theme().muted_foreground;
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let rows = self.recent.iter().enumerate().map(|(i, entry)| {
            let missing = if entry.run.is_dir() { "" } else { " · results gone, opens to anonymize again" };
            Button::new(("recent", i))
                .ghost()
                .w_full()
                .h_auto()
                .py_1()
                .tooltip(entry.run.display().to_string())
                .child(
                    h_flex()
                        .w_full()
                        .gap_3()
                        .child(div().flex_1().min_w_0().truncate().child(file_name(&entry.video)))
                        .child(div().text_xs().text_color(muted).child(format!(
                            "{} · {}{missing}",
                            file_name(&entry.run),
                            ago(now, entry.opened)
                        ))),
                )
                .on_click(cx.listener(move |this, _, window, cx| this.open_recent(i, window, cx)))
        });
        Some(
            v_flex()
                .id("recent")
                .test_support()
                .w(px(520.))
                .gap_1()
                .pt_4()
                .child(div().text_xs().text_color(muted).child("Recent"))
                .children(rows),
        )
    }

    fn render_processing(job: &Processing, device: String, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let progress = job.tracker.snapshot();
        let stage = match progress {
            None => "Checking the video and loading the detectors…".to_owned(),
            Some(p) => {
                let what = match p.stage {
                    Stage::Anonymize => "Anonymizing",
                    Stage::Verify => "Verifying the result",
                };
                format!("{what}: frame {} of about {}", p.done, p.total)
            }
        };
        let elapsed = job.started.elapsed().as_secs();
        let cancelling = job.tracker.is_cancelled();
        v_flex()
            .id("processing")
            .test_support()
            .size_full()
            .items_center()
            .justify_center()
            .gap_3()
            .child(div().text_xl().font_weight(FontWeight::SEMIBOLD).child(file_name(&job.input)))
            .child(
                div()
                    .w(px(520.))
                    .child(ProgressBar::new("job-progress").value(overall_fraction(progress) * 100.0)),
            )
            .child(stage)
            .child(div().text_xs().text_color(theme.muted_foreground).child(format!(
                "{}:{:02} elapsed · on {device} · writing to {}",
                elapsed / 60,
                elapsed % 60,
                job.out_dir.display()
            )))
            .child(
                Button::new("cancel-job")
                    .label(if cancelling { "Cancelling…" } else { "Cancel" })
                    .disabled(cancelling)
                    .tooltip("Stop processing and remove the incomplete output folder")
                    .on_click(cx.listener(|this, _, _, cx| this.cancel_job(cx))),
            )
    }
}

/// How long ago `then` was, both in seconds since the Unix epoch, in words.
fn ago(now: u64, then: u64) -> String {
    match now.saturating_sub(then) {
        0..60 => "just now".to_owned(),
        s @ 60..3_600 => format!("{} min ago", s / 60),
        s @ 3_600..86_400 => format!("{} h ago", s / 3_600),
        86_400..172_800 => "yesterday".to_owned(),
        s => format!("{} days ago", s / 86_400),
    }
}

impl Render for Shell {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let (background, foreground, drop_bg) = (theme.background, theme.foreground, theme.accent);
        let idle = self.idle();
        let root = div()
            .id("shell")
            .test_support()
            .track_focus(&self.focus)
            .on_action(cx.listener(|this, _: &OpenVideo, window, cx| this.pick(window, cx)))
            .on_drop(cx.listener(Self::on_drop))
            .drag_over::<ExternalPaths>(move |style, _, _, _| if idle { style.bg(drop_bg) } else { style })
            .size_full()
            .bg(background)
            .text_color(foreground)
            .text_sm();
        match &self.screen {
            Screen::Home => root.child(self.render_home(cx)),
            Screen::Processing { job, .. } => {
                root.child(Self::render_processing(job, self.device_label(), cx))
            }
            Screen::Review(review) => root.child(review.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ago;

    #[test]
    fn ages_read_in_words() {
        let now = 10 * 86_400;
        assert_eq!(ago(now, now), "just now");
        assert_eq!(ago(now, now - 125), "2 min ago");
        assert_eq!(ago(now, now - 7_300), "2 h ago");
        assert_eq!(ago(now, now - 90_000), "yesterday");
        assert_eq!(ago(now, now - 3 * 86_400), "3 days ago");
        assert_eq!(ago(now, now + 50), "just now", "a clock set back reads as now");
    }
}
