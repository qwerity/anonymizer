//! Header, toolbar, legend, status line and the side lists.

use anon_pipeline::{Leak, ReviewReason, Segment, Stage};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::Input;
use gpui_kit::component::progress::Progress as ProgressBar;
use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Selectable as _, Sizable as _, h_flex, v_flex,
};
use gpui_kit::*;

use super::{ReviewView, colours, file_name, run_name};
use crate::process::overall_fraction;

fn clock(seconds: f64) -> String {
    let seconds = seconds.max(0.0);
    let minutes = (seconds / 60.0).floor();
    format!("{minutes:.0}:{:05.2}", seconds - minutes * 60.0)
}

fn reason_name(reason: ReviewReason) -> &'static str {
    match reason {
        ReviewReason::ProbableFace => "probable face",
        ReviewReason::WeakFace => "weak face",
        ReviewReason::CoastingTrack => "coasting track",
        ReviewReason::TrackingUnreliable => "tracking unreliable",
        ReviewReason::LeakCandidate => "leak candidate",
        ReviewReason::LowQuality => "low quality",
    }
}

fn reasons(segment: &Segment) -> String {
    segment.reasons.iter().map(|(&r, n)| format!("{n} {}", reason_name(r))).collect::<Vec<_>>().join(" · ")
}

fn plural(n: usize, word: &str) -> String {
    format!("{n} {word}{}", if n == 1 { "" } else { "s" })
}

fn swatch(colour: Hsla, label: &'static str) -> impl IntoElement {
    h_flex().gap_1().child(div().w(px(12.)).h(px(3.)).bg(colour)).child(label)
}

impl ReviewView {
    pub(super) fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let run = self.session.run();
        let theme = cx.theme();
        let masked =
            run.summary.get("masked_area_pct_mean").map_or_else(|| "?".to_owned(), ToString::to_string);
        let meta = format!(
            "{} · {}×{} · {} · {masked}% masked",
            run_name(run),
            run.size.0,
            run.size.1,
            plural(self.session.len(), "frame")
        );
        let edited = self.session.is_edited();
        let badge = if edited { "Edited · saved to masks.edited.json" } else { "Original masks" };
        let reset = if self.reset_armed.is_some() { "Click again to discard edits" } else { "Reset edits" };
        h_flex()
            .gap_3()
            .px_4()
            .py_2()
            .border_b_1()
            .border_color(theme.border)
            .child(
                Button::new("close")
                    .label("← Close")
                    .ghost()
                    .disabled(self.busy)
                    .tooltip("Close this run and go back to the start screen")
                    .on_click(cx.listener(|this, _, _, cx| this.close(cx))),
            )
            .child(div().font_weight(FontWeight::SEMIBOLD).child("Anonymization review"))
            .child(div().text_color(theme.muted_foreground).child(meta))
            .child(
                div()
                    .px_2()
                    .rounded_md()
                    .text_xs()
                    .bg(if edited { colours::reviewer().opacity(0.15) } else { theme.muted })
                    .child(badge),
            )
            .child(div().flex_1())
            .child(
                Button::new("reset")
                    .label(reset)
                    .danger()
                    .disabled(!edited || self.busy)
                    .tooltip("Discard every edit and go back to masks.json (asks twice)")
                    .on_click(cx.listener(|this, _, window, cx| this.reset(window, cx))),
            )
            .child(
                Button::new("render")
                    .label(if self.busy { "Rendering…" } else { "Render & verify" })
                    .primary()
                    .loading(self.busy)
                    .disabled(self.busy)
                    .tooltip("Re-render with the current masks and scan the result for leaks")
                    .on_click(cx.listener(|this, _, _, cx| this.render_and_verify(cx))),
            )
    }

    pub(super) fn render_main(&self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let status_colour = if self.status.bad { theme.danger } else { theme.muted_foreground };
        let status = self.status.text.clone();
        v_flex()
            .flex_1()
            .min_w_0()
            .p_3()
            .gap_2()
            .child(self.render_stage(cx))
            .child(self.render_toolbar(cx))
            .child(self.render_timeline(cx))
            .child(
                h_flex()
                    .gap_4()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(swatch(colours::confirmed(), "masked"))
                    .child(swatch(colours::flagged(), "flagged"))
                    .child(swatch(colours::leak(), "leak candidate"))
                    .child(swatch(colours::reviewer(), "edit range"))
                    .child(div().flex_1())
                    .child(swatch(colours::probable(), "probable box"))
                    .child(swatch(colours::weak(), "weak candidate")),
            )
            .child(self.render_status(status, status_colour))
    }

    /// The status line; while a render runs, its progress bar and the frame it is at.
    fn render_status(&self, status: SharedString, colour: Hsla) -> impl IntoElement {
        let line = h_flex().id("status").w_full().min_h(px(20.)).gap_3().text_color(colour);
        let wrapping = |text: SharedString| div().flex_1().min_w_0().child(text);
        let Some(tracker) = &self.render_progress else { return line.child(wrapping(status)) };
        let progress = tracker.snapshot();
        let text = match progress {
            None => "Starting the render…".to_owned(),
            Some(p) => {
                let what = match p.stage {
                    Stage::Anonymize => "Rendering the edited masks",
                    Stage::Verify => "Scanning the result for leaks",
                };
                format!("{what}: frame {} of {}", p.done, p.total)
            }
        };
        line.child(
            div()
                .w(px(220.))
                .flex_none()
                .child(ProgressBar::new("render-progress").value(overall_fraction(progress) * 100.0)),
        )
        .child(wrapping(text.into()))
    }

    fn position(&self) -> String {
        let index = self.session.index();
        let masks = self.session.frame().map_or(0, |f| f.masks.len());
        let loading = if self.loading && !self.is_playing() { " · loading…" } else { "" };
        format!(
            "frame {index} of 0–{} · {} · {}{loading}",
            self.session.len() - 1,
            clock(self.session.seconds(index)),
            plural(masks, "mask")
        )
    }

    /// Source and output buttons; the output button names its file and says when edits are newer.
    fn render_video_switch(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let output_name = self.output.as_deref().map(file_name);
        let output_tip = match &output_name {
            None => "No rendered video yet; Render & verify makes one".to_owned(),
            Some(name) if self.output_is_stale() => format!("{name}, made before your latest edits (O)"),
            Some(name) => format!("{name}, the rendered video (O)"),
        };
        let stale = if self.output_is_stale() { " (older than edits)" } else { "" };
        h_flex()
            .child(
                Button::new("show-source")
                    .label("Source")
                    .small()
                    .selected(!self.showing_output)
                    .tooltip("The recorded video, with the mask boxes (O)")
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.show_output(false, cx);
                        window.focus(&this.focus, cx);
                    })),
            )
            .child(
                Button::new("show-output")
                    .label(format!("Output{stale}"))
                    .small()
                    .selected(self.showing_output)
                    .disabled(self.busy || self.output.is_none())
                    .tooltip(output_tip)
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.show_output(true, cx);
                        window.focus(&this.focus, cx);
                    })),
            )
    }

    fn render_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.busy;
        let output = self.showing_output;
        let group = || h_flex().flex_none().gap_2();
        let playback = group()
            .child(
                Button::new("prev")
                    .label("◀")
                    .small()
                    .tooltip("Previous frame (←, Shift+← ×10)")
                    .on_click(cx.listener(|this, _, _, cx| this.step(-1, cx))),
            )
            .child(
                Button::new("next")
                    .label("▶")
                    .small()
                    .tooltip("Next frame (→, Shift+→ ×10)")
                    .on_click(cx.listener(|this, _, _, cx| this.step(1, cx))),
            )
            .child(
                Button::new("play")
                    .label(if self.is_playing() { "❚❚ Pause" } else { "▶ Play" })
                    .small()
                    .selected(self.is_playing())
                    .tooltip("Play from this frame at the video's speed (Space)")
                    .on_click(cx.listener(|this, _, window, cx| this.toggle_play(window, cx))),
            )
            .child(div().min_w(px(280.)).child(self.position()));
        let view = group().child(self.render_video_switch(cx)).child(
            Button::new("preview")
                .label("Preview masks")
                .small()
                .selected(self.preview && !output)
                .disabled(output)
                .tooltip("Show the frame with the masks applied (P)")
                .on_click(cx.listener(|this, _, _, cx| this.toggle_preview(cx))),
        );
        let edit = group()
            .child("From")
            .child(div().w(px(80.)).child(Input::new(&self.from_input).id("from").small()))
            .child("To")
            .child(div().w(px(80.)).child(Input::new(&self.to_input).id("to").small()))
            .child(
                Button::new("draw")
                    .label("Draw box")
                    .small()
                    .selected(self.drawing)
                    .disabled(busy || output)
                    .tooltip("Drag on the frame to add a box over the range (D)")
                    .on_click(cx.listener(|this, _, _, cx| this.toggle_draw(!this.drawing, cx))),
            )
            .child(
                Button::new("remove")
                    .label("Remove track")
                    .small()
                    .disabled(busy || output || self.session.selected().is_none())
                    .tooltip("Remove the selected track over the range (Delete); S selects the next box")
                    .on_click(cx.listener(|this, _, _, cx| this.remove_selected(cx))),
            )
            .child(
                Button::new("clear")
                    .label("Clear range")
                    .small()
                    .danger()
                    .disabled(busy || output)
                    .tooltip("Remove every mask in the range")
                    .on_click(cx.listener(|this, _, _, cx| this.clear_range(cx))),
            );
        h_flex().flex_wrap().gap_x_4().gap_y_2().child(playback).child(view).child(edit)
    }

    pub(super) fn render_sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (muted, border) = (cx.theme().muted_foreground, cx.theme().border);
        let index = self.session.index();
        let segments: Vec<(usize, &Segment, (usize, usize))> = self
            .session
            .segments()
            .iter()
            .enumerate()
            .map(|(i, s)| (i, s, self.session.segment_range(s)))
            .collect();
        let leaks: Vec<(usize, &Leak, Option<usize>)> = self
            .session
            .leaks()
            .iter()
            .enumerate()
            .map(|(i, l)| (i, l, self.session.leak_index(l)))
            .collect();
        let heading = |title: &'static str, count: usize| {
            h_flex()
                .justify_between()
                .pt_2()
                .font_weight(FontWeight::SEMIBOLD)
                .child(title)
                .child(div().text_color(muted).child(count.to_string()))
        };
        let empty = |text: &'static str| div().text_color(muted).child(text);
        let mut list = v_flex()
            .id("sidebar")
            .w(px(300.))
            .flex_none()
            .overflow_y_scroll()
            .p_3()
            .gap_1()
            .border_l_1()
            .border_color(border)
            .child(heading("Review queue", segments.len()));
        if segments.is_empty() {
            list = list.child(empty("Nothing flagged."));
        }
        for (i, segment, (a, z)) in segments {
            let when = format!("{} – {}", clock(segment.start_s), clock(segment.end_s));
            list = list.child(self.list_item(("segment", i), when, reasons(segment), (a, z), index, cx));
        }
        list = list.child(heading("Leak candidates", leaks.len()));
        if leaks.is_empty() {
            list = list.child(empty("None found."));
        }
        for (i, leak, at) in leaks {
            let when = format!(
                "frame {} · {}",
                leak.i,
                at.map_or_else(|| "?".to_owned(), |a| clock(self.session.seconds(a)))
            );
            let why = format!("{} · score {:.2}", leak.detector, leak.score);
            match at {
                Some(a) => list = list.child(self.list_item(("leak", i), when, why, (a, a), index, cx)),
                None => list = list.child(div().text_color(muted).child(when)),
            }
        }
        list.child(div().pt_2().font_weight(FontWeight::SEMIBOLD).child("Keys")).child(
            div().text_xs().text_color(muted).child(
                "Space play / pause · ← → frame · Shift ×10 · Home End · O source / output · [ ] range start \
                 / end · D draw · S select next box · Del remove track · P preview · Esc deselect",
            ),
        )
    }

    fn list_item(
        &self,
        id: (&'static str, usize),
        when: String,
        why: String,
        (a, z): (usize, usize),
        index: usize,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let muted = cx.theme().muted_foreground;
        Button::new(id)
            .ghost()
            .w_full()
            .h_auto()
            .py_1()
            .selected((a..=z).contains(&index))
            .child(
                v_flex()
                    .w_full()
                    .items_start()
                    .child(div().font_family("Menlo").text_xs().child(when))
                    .child(div().w_full().whitespace_normal().text_xs().text_color(muted).child(why)),
            )
            .on_click(cx.listener(move |this, _, window, cx| this.jump(a, z, window, cx)))
    }
}

#[cfg(test)]
mod tests {
    use super::{clock, plural};

    #[test]
    fn clock_pads_seconds() {
        assert_eq!(clock(0.0), "0:00.00");
        assert_eq!(clock(65.25), "1:05.25");
        assert_eq!(clock(-1.0), "0:00.00");
    }

    #[test]
    fn plurals() {
        assert_eq!(plural(1, "mask"), "1 mask");
        assert_eq!(plural(0, "mask"), "0 masks");
    }
}
