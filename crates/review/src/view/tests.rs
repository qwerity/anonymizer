//! The window driven through GPUI Kit's test harness: real key bindings, focus and pointer events.

use std::path::Path;
use std::sync::Arc;

use anon_detect::Backend;
use anon_pipeline::Models;
use futures::channel::mpsc::unbounded;
use gpui_kit::base::Root;
use gpui_kit::test::{TestEventExt as _, TestWindowExt as _};
use gpui_kit::{
    AppContext as _, Entity, ExternalPaths, FileDropEvent, MouseButton, PlatformInput, TestAppContext,
    WindowHandle, point, px, size,
};

use super::shell::POLL;
use super::shell::{Gpu, Screen};
use super::{ReviewView, Shell, bind_keys};
use crate::frames::Frames;
use crate::run::{EDITED_MASKS, Run, write_fixture};
use crate::session::Session;

fn open(cx: &mut TestAppContext, dir: &Path) -> (WindowHandle<Root>, Entity<ReviewView>) {
    open_with(cx, dir, true)
}

/// Without `frame_replies`, decoded frames never reach the window, so only the clock the test
/// advances drives it.
fn open_with(
    cx: &mut TestAppContext,
    dir: &Path,
    frame_replies: bool,
) -> (WindowHandle<Root>, Entity<ReviewView>) {
    let video = dir.join("video.webm");
    std::fs::write(&video, b"").expect("writes source");
    write_fixture(dir, &video);
    let run = Run::open(dir, None).expect("opens");
    cx.update(|cx| {
        gpui_kit::init(cx);
        bind_keys(cx);
    });
    let (replies, inbox) = unbounded();
    let (unread, _) = unbounded();
    let frames =
        Frames::start(run.source.clone(), if frame_replies { replies } else { unread }).expect("starts");
    let models = Arc::new(Models::in_dir(Path::new("models"), Backend::Cpu));
    let mut content = None;
    let window = cx.open_window(size(px(1200.), px(800.)), |window, cx| {
        let view = cx.new(|cx| ReviewView::new(Session::new(run), frames, inbox, models, window, cx));
        content = Some(view.clone());
        Root::new(view, window, cx)
    });
    (window, content.expect("the window ran its builder"))
}

#[gpui_kit::test]
fn keys_work_on_launch_without_a_click(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let (window, view) = open(cx, dir.path());
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.press("right", cx);
        assert_eq!(view.read(cx).session.index(), 1);
        window.press("shift-right", cx);
        assert_eq!(view.read(cx).session.index(), 2, "clamped to the last frame");
        window.press("]", cx);
        assert_eq!(view.read(cx).session.range(), (0, 2));
        window.press("home", cx);
        window.press("right", cx);
        window.press("[", cx);
        assert_eq!(view.read(cx).session.range(), (1, 2));
        assert_eq!(window.find("from").value(), Some("1"), "the inputs follow the keys");
        window.press("p", cx);
        assert!(view.read(cx).preview);
        window.press("d", cx);
        assert!(view.read(cx).drawing);
        window.press("escape", cx);
        assert!(!view.read(cx).drawing);
    })
    .expect("window is open");
}

#[gpui_kit::test]
fn review_keys_stay_off_while_typing_a_frame_number(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let (window, view) = open(cx, dir.path());
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("to", cx);
        assert_eq!(window.find("to").focused(), Some(true));
        for key in ["d", "p", "right", "]"] {
            window.press(key, cx);
        }
        let v = view.read(cx);
        assert!(!v.drawing && !v.preview);
        assert_eq!((v.session.index(), v.session.range()), (0, (0, 0)));

        window.press(if cfg!(target_os = "macos") { "cmd-a" } else { "ctrl-a" }, cx);
        window.input("2", cx);
        window.press("enter", cx);
    })
    .expect("window is open");
    // Input events reach subscribers once the window update has returned.
    cx.run_until_parked();
    cx.update(|cx| assert_eq!(view.read(cx).session.range(), (0, 2)));
}

#[gpui_kit::test]
fn drag_adds_a_box_and_click_selects_it_for_removal(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let (window, view) = open(cx, dir.path());
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.press("d", cx);
        let stage = window.find("stage").bounds();
        let centre = stage.center();
        let (start, end) = (centre - point(px(100.), px(80.)), centre + point(px(100.), px(80.)));
        window.pointer_down(start, MouseButton::Left, cx);
        window.pointer_move(end, Some(MouseButton::Left), cx);
        assert!(view.read(cx).draft.is_some(), "the draft follows the pointer");
        window.pointer_up(end, MouseButton::Left, cx);

        let v = view.read(cx);
        assert!(!v.drawing, "drawing ends after one box");
        let masks = &v.session.frames()[0].masks;
        assert_eq!(masks.len(), 1);
        let [x0, y0, x1, y1] = masks[0].region();
        assert!(x0 < 32 && 32 < x1 && y0 < 24 && 24 < y1, "box covers the frame centre: {:?}", masks[0]);
        assert!(dir.path().join(EDITED_MASKS).exists());

        window.pointer_down(centre, MouseButton::Left, cx);
        window.pointer_up(centre, MouseButton::Left, cx);
        assert!(view.read(cx).session.selected().is_some());
        window.press("delete", cx);
        assert!(view.read(cx).session.frames()[0].masks.is_empty());
    })
    .expect("window is open");
}

#[gpui_kit::test]
fn tiny_drags_are_refused(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let (window, view) = open(cx, dir.path());
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.press("d", cx);
        let centre = window.find("stage").bounds().center();
        window.pointer_down(centre, MouseButton::Left, cx);
        window.pointer_move(centre + point(px(2.), px(2.)), Some(MouseButton::Left), cx);
        window.pointer_up(centre + point(px(2.), px(2.)), MouseButton::Left, cx);
        let v = view.read(cx);
        assert!(v.drawing, "still drawing after a refused box");
        assert!(v.session.frames()[0].masks.is_empty());
    })
    .expect("window is open");
}

#[gpui_kit::test]
fn timeline_click_seeks(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let (window, view) = open(cx, dir.path());
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        let timeline = window.find("timeline").bounds();
        window.pointer_down(timeline.top_right() + point(px(-2.), px(10.)), MouseButton::Left, cx);
        window.pointer_up(timeline.top_right() + point(px(-2.), px(10.)), MouseButton::Left, cx);
        assert_eq!(view.read(cx).session.index(), 2);
    })
    .expect("window is open");
}

#[gpui_kit::test]
fn a_release_outside_the_window_ends_the_gesture(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let (window, view) = open(cx, dir.path());
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        let timeline = window.find("timeline").bounds();
        let left = timeline.origin + point(px(2.), px(10.));
        window.pointer_down(left, MouseButton::Left, cx);
        window.pointer_move(timeline.top_right() + point(px(-2.), px(10.)), None, cx);
        let v = view.read(cx);
        assert_eq!(v.session.index(), 0, "moving without a button must not seek");
        assert!(!v.scrubbing);

        window.press("d", cx);
        let centre = window.find("stage").bounds().center();
        window.pointer_down(centre, MouseButton::Left, cx);
        window.pointer_move(centre + point(px(90.), px(90.)), None, cx);
        assert!(view.read(cx).draft.is_none());
        assert!(view.read(cx).session.frames()[0].masks.is_empty());
    })
    .expect("window is open");
}

fn open_shell(cx: &mut TestAppContext) -> (WindowHandle<Root>, Entity<Shell>) {
    open_shell_on(cx, None)
}

fn open_shell_on(cx: &mut TestAppContext, start: Option<Run>) -> (WindowHandle<Root>, Entity<Shell>) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        bind_keys(cx);
    });
    let models = Models::in_dir(Path::new("no-models"), Backend::Cpu);
    let mut content = None;
    let window = cx.open_window(size(px(1200.), px(800.)), |window, cx| {
        let shell = cx.new(|cx| Shell::new(start, models, None, window, cx));
        content = Some(shell.clone());
        Root::new(shell, window, cx)
    });
    (window, content.expect("the window ran its builder"))
}

#[gpui_kit::test]
fn a_file_that_is_not_a_video_comes_back_with_the_quality_check_reason(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = dir.path().join("notes.mp4");
    std::fs::write(&input, b"not a video").expect("writes");
    let (window, shell) = open_shell(cx);
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert!(window.try_find("open-video").is_some());
        shell.update(cx, |shell, cx| shell.open_path(input.clone(), window, cx));
        window.render_frame(cx);
        assert!(window.try_find("processing").is_some());
    })
    .expect("window is open");
    for _ in 0..500 {
        if cx.read(|cx| shell.read(cx).screen_name()) != "processing" {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        cx.executor().advance_clock(POLL);
        cx.run_until_parked();
    }
    cx.read(|cx| {
        let shell = shell.read(cx);
        assert_eq!(shell.screen_name(), "home");
        let notice = shell.notice.as_ref().expect("a notice");
        assert!(notice.bad && notice.text.contains("rejected"), "{notice:?}");
        assert!(!notice.details.is_empty());
    });
    assert!(dir.path().join("notes-anonymized/report.json").is_file());
}

#[gpui_kit::test]
fn a_run_folder_opens_its_review_and_close_returns_to_the_start(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let video = dir.path().join("video.webm");
    std::fs::write(&video, b"").expect("writes source");
    write_fixture(dir.path(), &video);
    let (window, shell) = open_shell(cx);
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        shell.update(cx, |shell, cx| shell.open_path(dir.path().to_owned(), window, cx));
        window.render_frame(cx);
        assert_eq!(shell.read(cx).screen_name(), "review");
        window.press("right", cx);
        let Screen::Review(review) = &shell.read(cx).screen else { panic!("not reviewing") };
        assert_eq!(review.read(cx).session.index(), 1, "review keys work inside the shell");
        window.click("close", cx);
    })
    .expect("window is open");
    cx.run_until_parked();
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(shell.read(cx).screen_name(), "home");
        assert!(window.try_find("open-video").is_some());
        assert!(window.try_find("open-run").is_none(), "run folders are not offered");
        assert!(window.try_find("review").is_none());
        assert!(window.try_find("recent").is_some(), "the review just closed is listed");
        let recent = &shell.read(cx).recent;
        assert_eq!(
            (recent.len(), recent[0].run.as_path(), recent[0].video.as_path()),
            (1, dir.path(), &*video)
        );
        shell.update(cx, |shell, cx| shell.open_recent(0, window, cx));
        window.render_frame(cx);
        assert_eq!(shell.read(cx).screen_name(), "review", "a recent entry reopens its review");
        assert_eq!(shell.read(cx).recent.len(), 1, "reopening does not duplicate the entry");
    })
    .expect("window is open");
}

#[gpui_kit::test]
fn a_recent_entry_whose_files_are_gone_is_dropped(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let (window, shell) = open_shell(cx);
    cx.update_window(window.into(), |_, window, cx| {
        shell.update(cx, |shell, _| {
            shell.recent = vec![crate::recent::Recent::now(
                dir.path().join("gone.mp4"),
                dir.path().join("gone-anonymized"),
            )];
        });
        window.render_frame(cx);
        assert!(window.try_find("recent").is_some());
        shell.update(cx, |shell, cx| shell.open_recent(0, window, cx));
        window.render_frame(cx);
        let shell = shell.read(cx);
        assert_eq!(shell.screen_name(), "home");
        assert!(shell.recent.is_empty());
        assert!(shell.notice.as_ref().is_some_and(|n| n.bad && n.text.contains("no longer there")));
        assert!(window.try_find("recent").is_none());
    })
    .expect("window is open");
}

#[gpui_kit::test]
fn the_device_choice_follows_the_gpu_probe(cx: &mut TestAppContext) {
    let (window, shell) = open_shell(cx);
    for _ in 0..500 {
        if cx.read(|cx| shell.read(cx).gpu) != Gpu::Probing {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        cx.executor().advance_clock(POLL);
        cx.run_until_parked();
    }
    cx.update_window(window.into(), |_, window, cx| {
        shell.update(cx, |shell, cx| {
            assert_eq!(shell.gpu, Gpu::Missing, "no model, so no GPU starts");
            shell.choose_gpu(true, cx);
            assert!(!shell.uses_gpu(), "the GPU cannot be chosen when none starts");
            shell.gpu_probed(Some(Backend::CoreMl), Some("Test chip".to_owned()), cx);
            shell.choose_gpu(true, cx);
            assert!(shell.uses_gpu());
            assert_eq!(shell.device_label(), "GPU (CoreML)");
        });
        window.render_frame(cx);
        assert!(window.try_find("device").is_some());
        window.click("device-cpu", cx);
        assert_eq!(shell.read(cx).device_label(), "CPU");
        window.click("device-gpu", cx);
        shell.update(cx, |shell, cx| {
            assert!(shell.uses_gpu());
            shell.gpu_probed(None, None, cx);
            assert_eq!(shell.device_label(), "CPU", "a GPU that stops starting falls back to the CPU");
        });
    })
    .expect("window is open");
}

/// Advances the test clock until the shell leaves the processing screen.
fn wait_while_processing(cx: &mut TestAppContext, shell: &Entity<Shell>) {
    for _ in 0..500 {
        if cx.read(|cx| shell.read(cx).screen_name()) != "processing" {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        cx.executor().advance_clock(POLL);
        cx.run_until_parked();
    }
}

fn garbage_video(dir: &Path) -> std::path::PathBuf {
    let input = dir.join("notes.mp4");
    std::fs::write(&input, b"not a video").expect("writes");
    input
}

#[gpui_kit::test]
fn the_open_button_and_cmd_o_ask_for_a_video_and_process_it(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = garbage_video(dir.path());
    let (window, shell) = open_shell(cx);
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.press(super::shortcut::OPEN, cx);
    })
    .expect("window is open");
    assert!(cx.did_prompt_for_paths(), "the open shortcut opens the file dialog");
    cx.simulate_path_prompt_response(|options| {
        assert!(options.files && !options.directories);
        None
    });
    cx.run_until_parked();
    assert_eq!(cx.read(|cx| shell.read(cx).screen_name()), "home", "a cancelled dialog changes nothing");
    cx.update_window(window.into(), |_, window, cx| window.click("open-video", cx)).expect("window is open");
    assert!(cx.did_prompt_for_paths(), "the button opens the file dialog");
    cx.simulate_path_prompt_response(|_| Some(vec![input.clone()]));
    cx.run_until_parked();
    wait_while_processing(cx, &shell);
    cx.read(|cx| {
        let notice = shell.read(cx).notice.as_ref().expect("a notice");
        assert!(notice.text.contains("rejected"), "{notice:?}");
    });
}

#[gpui_kit::test]
fn a_dropped_video_is_processed(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = garbage_video(dir.path());
    let (window, shell) = open_shell(cx);
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        let position = window.find("shell").bounds().center();
        let paths = ExternalPaths(vec![input.clone()].into());
        window.dispatch_event(PlatformInput::FileDrop(FileDropEvent::Entered { position, paths }), cx);
        window.dispatch_event(PlatformInput::FileDrop(FileDropEvent::Submit { position }), cx);
    })
    .expect("window is open");
    cx.run_until_parked();
    wait_while_processing(cx, &shell);
    cx.read(|cx| {
        let notice = shell.read(cx).notice.as_ref().expect("the drop was handled");
        assert!(notice.text.contains("notes.mp4") && notice.text.contains("rejected"), "{notice:?}");
    });
}

#[gpui_kit::test]
fn a_run_given_on_the_command_line_opens_straight_in_review(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let video = dir.path().join("video.webm");
    std::fs::write(&video, b"").expect("writes source");
    write_fixture(dir.path(), &video);
    let run = Run::open(dir.path(), None).expect("opens");
    let (window, shell) = open_shell_on(cx, Some(run));
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        assert_eq!(shell.read(cx).screen_name(), "review");
        window.press("right", cx);
        let Screen::Review(review) = &shell.read(cx).screen else { panic!("not reviewing") };
        assert_eq!(review.read(cx).session.index(), 1, "keys work without a click");
    })
    .expect("window is open");
}

#[gpui_kit::test]
#[ignore = "needs ../../data/raw/mechanic_30s.webm and ../../models"]
fn cancel_stops_a_real_job_and_removes_its_folder(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let input = dir.path().join("clip.webm");
    std::fs::copy("../../data/raw/mechanic_30s.webm", &input).expect("copies the clip");
    cx.update(|cx| {
        gpui_kit::init(cx);
        bind_keys(cx);
    });
    let models = Models::in_dir(Path::new("../../models"), Backend::Cpu);
    let mut content = None;
    let window = cx.open_window(size(px(1200.), px(800.)), |window, cx| {
        let shell = cx.new(|cx| Shell::new(None, models, None, window, cx));
        content = Some(shell.clone());
        Root::new(shell, window, cx)
    });
    let shell = content.expect("built");
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        shell.update(cx, |shell, cx| shell.open_path(input.clone(), window, cx));
    })
    .expect("window is open");
    let started = |cx: &TestAppContext| {
        cx.read(|cx| match &shell.read(cx).screen {
            Screen::Processing { job, .. } => job.tracker.snapshot().is_some_and(|p| p.done > 30),
            _ => false,
        })
    };
    for _ in 0..2000 {
        if started(cx) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        cx.executor().advance_clock(POLL);
        cx.run_until_parked();
    }
    assert!(started(cx), "the job got going");
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("cancel-job", cx);
    })
    .expect("window is open");
    wait_while_processing(cx, &shell);
    cx.read(|cx| {
        let notice = shell.read(cx).notice.as_ref().expect("a notice");
        assert!(notice.text.contains("cancelled") && !notice.bad, "{notice:?}");
    });
    assert!(!dir.path().join("clip-anonymized").exists());
    assert!(input.is_file());
}

#[gpui_kit::test]
fn play_follows_the_clock_and_stops_at_the_last_frame(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let (window, view) = open_with(cx, dir.path(), false);
    let index = |cx: &TestAppContext| cx.read(|cx| view.read(cx).session.index());
    let playing = |cx: &TestAppContext| cx.read(|cx| view.read(cx).is_playing());
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.press("space", cx);
    })
    .expect("window is open");
    assert!(playing(cx));
    // The fixture's frames are 40 ms apart.
    cx.executor().advance_clock(std::time::Duration::from_millis(45));
    cx.run_until_parked();
    assert_eq!(index(cx), 1);
    cx.executor().advance_clock(std::time::Duration::from_millis(60));
    cx.run_until_parked();
    assert_eq!(index(cx), 2);
    assert!(!playing(cx), "playback ends on the last frame");

    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.click("play", cx);
        assert!(view.read(cx).is_playing(), "play at the end starts over");
        assert_eq!(view.read(cx).session.index(), 0);
        window.render_frame(cx);
        window.press("space", cx);
        assert!(!view.read(cx).is_playing(), "space after a click pauses once");
        window.press("space", cx);
        window.press("d", cx);
        assert!(!view.read(cx).is_playing(), "drawing stops playback");
    })
    .expect("window is open");
}

#[gpui_kit::test]
fn the_output_view_shows_the_rendered_video_and_takes_no_edits(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let (window, view) = open(cx, dir.path());
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.press("o", cx);
        assert!(!view.read(cx).showing_output, "no rendered video yet");
    })
    .expect("window is open");

    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(dir.path().join(crate::run::DELIVERED_VIDEO), b"").expect("writes output");
    let (window, view) = open(cx, dir.path());
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        window.press("p", cx);
        window.click("show-output", cx);
        let v = view.read(cx);
        assert!(v.showing_output && !v.output_is_stale());
        assert!(matches!(v.video(), crate::frames::Video::Output { .. }));
        for key in ["d", "s", "p"] {
            window.press(key, cx);
        }
        let v = view.read(cx);
        assert!(!v.drawing && v.session.selected().is_none());
        assert_eq!(window.find("show-output").focused(), Some(false), "keys go back to the review");
        window.press("o", cx);
        assert!(!view.read(cx).showing_output);
        assert_eq!(view.read(cx).video(), crate::frames::Video::Source);
    })
    .expect("window is open");
}

#[gpui_kit::test]
fn a_finished_render_is_shown_and_edits_mark_it_stale(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(dir.path().join(crate::run::DELIVERED_VIDEO), b"").expect("writes output");
    let (window, view) = open(cx, dir.path());
    let edited = dir.path().join(crate::run::EDITED_VIDEO);
    std::fs::write(&edited, b"").expect("writes the render");
    cx.update_window(window.into(), |_, window, cx| {
        window.render_frame(cx);
        view.update(cx, |view, cx| {
            view.show_output(true, cx);
            view.busy = true;
            view.show_output(true, cx);
        });
        view.update(cx, |view, cx| {
            // What render_and_verify does before its thread starts.
            view.show_output(false, cx);
            assert!(!view.showing_output);
            view.show_output(true, cx);
            assert!(!view.showing_output, "no output while the file is being rewritten");
            let tracker = std::sync::Arc::new(crate::process::Tracker::default());
            assert!(
                tracker
                    .record(anon_pipeline::Progress {
                        stage: anon_pipeline::Stage::Anonymize,
                        done: 1,
                        total: 3
                    })
                    .is_continue()
            );
            view.render_progress = Some(tracker);
        });
        window.render_frame(cx);
        view.update(cx, |view, cx| {
            let verify = anon_pipeline::VerifyResult {
                leak_candidates: vec![],
                frames_scanned: 3,
                ssim_unmasked_mean: Some(0.99),
                ssim_unmasked_min: Some(0.98),
                ssim_samples: 1,
            };
            let report =
                crate::session::RenderReport { output: edited.clone(), frames: 3, seconds: 0.1, verify };
            view.finish_render(Some(Ok(report)), cx);
            assert!(view.render_progress.is_none());
        });
        let v = view.read(cx);
        assert!(v.showing_output && !v.output_is_stale());
        assert_eq!(v.video(), crate::frames::Video::Output { path: edited.clone(), version: 1 });
        window.press("o", cx);
        window.press("d", cx);
        window.press("escape", cx);
        window.render_frame(cx);
        window.click("clear", cx);
        assert!(view.read(cx).output_is_stale(), "an edit after the render makes it stale");
        window.render_frame(cx);
        assert_eq!(window.find("show-output").label(), Some("Output (older than edits)"));
    })
    .expect("window is open");
}

#[gpui_kit::test]
fn space_plays_after_clicking_any_toolbar_button(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("temp dir");
    let (window, view) = open_with(cx, dir.path(), false);
    cx.update_window(window.into(), |_, window, cx| {
        for button in ["next", "prev", "preview", "draw", "clear", "show-source"] {
            window.render_frame(cx);
            window.click(button, cx);
            let before = view.read(cx).preview;
            window.render_frame(cx);
            window.press("space", cx);
            assert!(view.read(cx).is_playing(), "space plays after clicking {button}");
            assert_eq!(view.read(cx).preview, before, "space did not also press {button}");
            window.press("space", cx);
            window.press("escape", cx);
        }
    })
    .expect("window is open");
}

#[gpui_kit::test]
fn a_render_from_an_earlier_session_is_offered_with_its_age(cx: &mut TestAppContext) {
    for edits_after_render in [false, true] {
        let dir = tempfile::tempdir().expect("temp dir");
        let video = dir.path().join("video.webm");
        std::fs::write(&video, b"").expect("writes source");
        write_fixture(dir.path(), &video);
        let mut edits = anon_pipeline::read_mask_log(&dir.path().join("masks.json")).expect("reads masks");
        edits.frames[0].masks.push(anon_core::MaskEntry(1, 1, 20, 20, anon_core::Tier::Confirmed, 99));
        std::fs::write(dir.path().join(EDITED_MASKS), serde_json::to_vec(&edits).expect("serialises"))
            .expect("saves edits");
        std::fs::write(dir.path().join(crate::run::DELIVERED_VIDEO), b"").expect("writes output");
        let earlier = dir.path().join(crate::run::EDITED_VIDEO);
        std::fs::write(&earlier, b"").expect("writes the earlier render");
        let past = std::time::SystemTime::now() - std::time::Duration::from_secs(60);
        let older = if edits_after_render { &earlier } else { &dir.path().join(EDITED_MASKS) };
        std::fs::File::options().write(true).open(older).and_then(|f| f.set_modified(past)).expect("ages");
        let (_, view) = open(cx, dir.path());
        cx.read(|cx| {
            let v = view.read(cx);
            assert_eq!(v.output.as_deref(), Some(earlier.as_path()));
            assert_eq!(v.output_is_stale(), edits_after_render);
        });
    }
}
