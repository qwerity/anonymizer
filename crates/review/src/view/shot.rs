//! Off-screen screenshots of the window with real Metal rendering, so the layout can be looked at
//! without a display or a screen-recording permission. Not part of the shipped binary:
//! `cargo run -p anon-review --features shot --example shot -- <out dir> [video | run dir]`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anon_pipeline::Models;
use gpui_kit::base::Root;
use gpui_kit::test::TestWindowExt as _;
use gpui_kit::{AnyWindowHandle, AppContext as _, Entity, VisualTestAppContext, px, size};

use super::shell::{POLL, Screen};
use super::{ReviewView, Shell, bind_keys};

/// Lets the worker threads run and the window catch up for `wall`.
fn settle(cx: &mut VisualTestAppContext, wall: Duration) {
    let until = Instant::now() + wall;
    while Instant::now() < until {
        std::thread::sleep(Duration::from_millis(25));
        cx.advance_clock(POLL);
        cx.run_until_parked();
    }
}

/// Resident memory of this process in MiB, as `ps` reports it.
fn resident_mib() -> String {
    let pid = std::process::id().to_string();
    std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map_or_else(|| "?".to_owned(), |kib| (kib / 1024).to_string())
}

/// Plays from the first frame for `wall` with the clock at real speed, drawing the window as often
/// as it can, and reports how many new frames reached the screen.
fn play(
    cx: &mut VisualTestAppContext,
    window: AnyWindowHandle,
    review: &Entity<ReviewView>,
    what: &str,
    wall: Duration,
) -> anyhow::Result<()> {
    cx.update_window(window, |_, window, cx| {
        window.press("home", cx);
        window.press("space", cx);
    })?;
    let started = Instant::now();
    let (mut last, mut shown, mut frames) = (started, cx.read(|cx| review.read(cx).shown), 0_u32);
    while started.elapsed() < wall {
        std::thread::sleep(Duration::from_millis(4));
        let now = Instant::now();
        cx.advance_clock(now - last);
        last = now;
        cx.run_until_parked();
        cx.update_window(window, |_, window, cx| window.render_frame(cx))?;
        let now_shown = cx.read(|cx| review.read(cx).shown);
        if now_shown != shown {
            (frames, shown) = (frames + 1, now_shown);
        }
    }
    let (index, playing) = cx.read(|cx| (review.read(cx).session.index(), review.read(cx).is_playing()));
    if playing {
        cx.update_window(window, |_, window, cx| window.press("space", cx))?;
    }
    let seconds = wall.as_secs_f64();
    eprintln!(
        "played {what}: {frames} frames shown in {seconds:.0} s ({:.1} fps), reached frame {index}, {} MiB",
        f64::from(frames) / seconds,
        resident_mib()
    );
    Ok(())
}

fn save(cx: &mut VisualTestAppContext, window: AnyWindowHandle, path: &Path) -> anyhow::Result<()> {
    cx.update_window(window, |_, window, cx| {
        window.refresh();
        window.render_frame(cx);
    })?;
    cx.capture_screenshot(window)?.save(path)?;
    eprintln!("saved {}", path.display());
    Ok(())
}

/// Saves `home.png`; with `open`, opens it (a video is processed, a folder reviewed) and saves
/// `processing.png` (videos only), `review.png`, `review-preview.png`, when the run has a rendered
/// video `review-output.png`, then `review-rendering.png` during a render and `home-recent.png`
/// after closing the review. Playback of the preview, the source and the output is timed
/// on the way.
///
/// # Errors
/// The window cannot be opened, rendered or saved.
pub fn capture(models: Models, open: Option<PathBuf>, out: &Path) -> anyhow::Result<()> {
    let platform = gpui_kit::platform::current_platform(false);
    let mut cx = VisualTestAppContext::with_asset_source(platform, Arc::new(gpui_kit::assets::AllAssets));
    cx.update(|cx| {
        gpui_kit::init(cx);
        bind_keys(cx);
    });
    let mut content: Option<Entity<Shell>> = None;
    let window = cx.open_offscreen_window(size(px(1440.), px(900.)), |window, cx| {
        let shell = cx.new(|cx| Shell::new(None, models, None, window, cx));
        content = Some(shell.clone());
        cx.new(|cx| Root::new(shell, window, cx))
    })?;
    let window: AnyWindowHandle = window.into();
    let shell = content.ok_or_else(|| anyhow::anyhow!("the window did not build"))?;
    settle(&mut cx, Duration::from_millis(300));
    save(&mut cx, window, &out.join("home.png"))?;
    let Some(path) = open else { return Ok(()) };
    let is_video = path.is_file();
    cx.update_window(window, |_, window, cx| shell.update(cx, |s, cx| s.open_path(path, window, cx)))?;
    if is_video {
        settle(&mut cx, Duration::from_secs(4));
        save(&mut cx, window, &out.join("processing.png"))?;
        let started = Instant::now();
        while cx.read(|cx| shell.read(cx).screen_name()) == "processing" && started.elapsed().as_secs() < 600
        {
            settle(&mut cx, Duration::from_millis(500));
        }
    }
    settle(&mut cx, Duration::from_secs(2));
    save(&mut cx, window, &out.join("review.png"))?;
    cx.update_window(window, |_, window, cx| {
        window.press("p", cx);
    })?;
    settle(&mut cx, Duration::from_secs(2));
    save(&mut cx, window, &out.join("review-preview.png"))?;
    let review = cx.read(|cx| match &shell.read(cx).screen {
        Screen::Review(review) => Some(review.clone()),
        _ => None,
    });
    let Some(review) = review else { return Ok(()) };
    eprintln!("before playing: {} MiB", resident_mib());
    play(&mut cx, window, &review, "with preview", Duration::from_secs(5))?;
    cx.update_window(window, |_, window, cx| window.press("p", cx))?;
    play(&mut cx, window, &review, "the source", Duration::from_secs(10))?;
    cx.update_window(window, |_, window, cx| window.press("o", cx))?;
    if cx.read(|cx| review.read(cx).showing_output) {
        play(&mut cx, window, &review, "the output", Duration::from_secs(32))?;
        cx.update_window(window, |_, window, cx| {
            window.press("home", cx);
            window.press("shift-right", cx);
        })?;
        settle(&mut cx, Duration::from_secs(1));
        save(&mut cx, window, &out.join("review-output.png"))?;
    }
    render_twice(&mut cx, window, &review, out)
}

/// Clears the masks of frame 10, renders twice through the Render button, and saves frame 10 of the
/// new output after each render, so a rewritten file is shown, not the old one.
fn render_twice(
    cx: &mut VisualTestAppContext,
    window: AnyWindowHandle,
    review: &Entity<ReviewView>,
    out: &Path,
) -> anyhow::Result<()> {
    cx.update_window(window, |_, window, cx| {
        window.press("o", cx);
        window.press("home", cx);
        window.press("shift-right", cx);
        window.press("[", cx);
        window.press("]", cx);
        window.render_frame(cx);
        window.click("clear", cx);
    })?;
    for pass in 1..=2 {
        cx.update_window(window, |_, window, cx| {
            window.render_frame(cx);
            window.click("render", cx);
        })?;
        let started = Instant::now();
        settle(cx, Duration::from_secs(3));
        if pass == 1 {
            save(cx, window, &out.join("review-rendering.png"))?;
        }
        while cx.read(|cx| review.read(cx).busy) && started.elapsed().as_secs() < 600 {
            settle(cx, Duration::from_millis(500));
        }
        settle(cx, Duration::from_secs(1));
        let (video, status, index) = cx.read(|cx| {
            let v = review.read(cx);
            (v.video(), v.status.clone(), v.session.index())
        });
        eprintln!(
            "render {pass}: {:.1}s, showing {video:?} at frame {index}; status: {}",
            started.elapsed().as_secs_f64(),
            status.text
        );
        anyhow::ensure!(!status.bad, "render {pass} failed: {}", status.text);
        save(cx, window, &out.join(format!("review-rendered-{pass}.png")))?;
    }
    cx.update_window(window, |_, window, cx| window.click("close", cx))?;
    settle(cx, Duration::from_secs(1));
    save(cx, window, &out.join("home-recent.png"))
}
