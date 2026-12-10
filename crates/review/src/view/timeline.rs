//! The timeline: masked and flagged frames, leak candidates, the edit range and the playhead.

use gpui_kit::component::ActiveTheme as _;
use gpui_kit::*;

use super::{ReviewView, colours};
use crate::geometry::{runs, timeline_index, timeline_span};

/// What the timeline draws, copied out of the session for the paint closure.
#[derive(Debug, Clone, Default)]
struct Marks {
    frames: usize,
    masked: Vec<(usize, usize)>,
    flagged: Vec<(usize, usize)>,
    leaks: Vec<usize>,
    range: (usize, usize),
    index: usize,
}

fn bar(bounds: Bounds<Pixels>, x: f32, width: f32, top: f32, height: f32, colour: Hsla) -> PaintQuad {
    fill(
        Bounds::new(point(bounds.origin.x + px(x), bounds.origin.y + px(top)), size(px(width), px(height))),
        colour,
    )
}

fn paint_marks(window: &mut Window, bounds: Bounds<Pixels>, marks: &Marks, ink: Hsla) {
    let (width, height) = (bounds.size.width.as_f32(), bounds.size.height.as_f32());
    let span = |i: usize| timeline_span(i, marks.frames, width);
    let run_span = |(start, len): (usize, usize)| {
        let (x, _) = span(start);
        let (end, w) = span(start + len - 1);
        (x, end + w - x)
    };
    let (from, to) = marks.range;
    let (x, w) = run_span((from, to - from + 1));
    window.paint_quad(bar(bounds, x, w, 0., height, colours::reviewer().opacity(0.18)));
    for &run in &marks.masked {
        let (x, w) = run_span(run);
        window.paint_quad(bar(bounds, x, w, 8., 14., colours::confirmed()));
    }
    for &run in &marks.flagged {
        let (x, w) = run_span(run);
        window.paint_quad(bar(bounds, x, w, 26., 8., colours::flagged()));
    }
    for &i in &marks.leaks {
        window.paint_quad(bar(bounds, span(i).0 - 1., 3., 38., 12., colours::leak()));
    }
    window.paint_quad(bar(bounds, span(marks.index).0 - 1., 2., 0., height, ink));
}

impl ReviewView {
    fn marks(&self) -> Marks {
        let frames = self.session.frames();
        Marks {
            frames: frames.len(),
            masked: runs(frames.iter().map(|f| !f.masks.is_empty())),
            flagged: runs(frames.iter().map(|f| !f.flags.is_empty())),
            leaks: self.session.leaks().iter().filter_map(|l| self.session.leak_index(l)).collect(),
            range: self.session.range(),
            index: self.session.index(),
        }
    }

    pub(super) fn render_timeline(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let marks = self.marks();
        let theme = cx.theme();
        let (ink, idle) = (theme.foreground, theme.muted);
        let view = cx.entity().downgrade();
        div()
            .id("timeline")
            .test_support()
            .h(px(52.))
            .w_full()
            .flex_none()
            .rounded_md()
            .bg(idle)
            .cursor(CursorStyle::PointingHand)
            .on_mouse_down(MouseButton::Left, cx.listener(Self::timeline_down))
            .child(
                canvas(
                    move |bounds, _, cx| {
                        view.update(cx, |view, _| view.timeline = bounds).ok();
                    },
                    move |bounds, (), window, _| paint_marks(window, bounds, &marks, ink),
                )
                .size_full(),
            )
    }

    fn timeline_down(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus, cx);
        self.scrubbing = true;
        self.seek(event.position.x, cx);
    }

    /// Shows the frame under window position `x` on the timeline.
    pub(super) fn seek(&mut self, x: Pixels, cx: &mut Context<Self>) {
        let local = (x - self.timeline.origin.x).as_f32();
        let index = timeline_index(local, self.timeline.size.width.as_f32(), self.session.len());
        self.go_to(index, cx);
    }
}
