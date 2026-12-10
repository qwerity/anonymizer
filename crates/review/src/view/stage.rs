//! The stage: the current frame, letterboxed, with its masks, weak detections and leaks drawn over it.

use std::sync::Arc;

use gpui_kit::*;

use super::{Draft, MIN_BOX, ReviewView, colours};
use crate::edit::Edit;
use crate::geometry::{Fit, box_at};
use crate::session::BoxKind;

/// What one frame's overlay draws, copied out of the session for the paint closure.
#[derive(Debug, Clone, Default)]
struct Overlay {
    masks: Vec<([i32; 4], BoxKind, bool)>,
    weak: Vec<[f32; 4]>,
    leaks: Vec<[f32; 4]>,
    draft: Option<Draft>,
}

fn rect(origin: Point<Pixels>, (left, top, width, height): (f32, f32, f32, f32)) -> Bounds<Pixels> {
    Bounds::new(point(origin.x + px(left), origin.y + px(top)), size(px(width), px(height)))
}

fn outline_box(
    bounds: Bounds<Pixels>,
    width: f32,
    colour: Hsla,
    style: BorderStyle,
    fill: Hsla,
) -> PaintQuad {
    quad(bounds, px(0.), fill, px(width), colour, style)
}

fn paint_overlay(window: &mut Window, origin: Point<Pixels>, fit: &Fit, overlay: &Overlay) {
    for &w in &overlay.weak {
        window.paint_quad(outline_box(
            rect(origin, fit.xywh(w)),
            2.,
            colours::weak(),
            BorderStyle::Dashed,
            transparent_black(),
        ));
    }
    for &l in &overlay.leaks {
        window.paint_quad(outline_box(
            rect(origin, fit.xywh(l)),
            3.,
            colours::leak(),
            BorderStyle::Dashed,
            transparent_black(),
        ));
    }
    for &(corners, kind, selected) in &overlay.masks {
        let style = if kind == BoxKind::Probable { BorderStyle::Dashed } else { BorderStyle::Solid };
        let (width, fill) =
            if selected { (5., colours::reviewer().opacity(0.18)) } else { (3., transparent_black()) };
        window.paint_quad(outline_box(
            rect(origin, fit.corners(corners)),
            width,
            colours::of(kind),
            style,
            fill,
        ));
    }
    if let Some(draft) = overlay.draft {
        let bounds = Bounds::from_corners(draft.start.min(&draft.end), draft.start.max(&draft.end));
        let bounds = Bounds::new(origin + bounds.origin, bounds.size);
        window.paint_quad(outline_box(
            bounds,
            2.,
            colours::reviewer(),
            BorderStyle::Solid,
            colours::reviewer().opacity(0.15),
        ));
    }
}

impl ReviewView {
    fn overlay(&self) -> Overlay {
        let Some(frame) = self.session.frame() else { return Overlay::default() };
        if self.showing_output {
            // The output is already masked; its leak candidates come from scanning it.
            return Overlay {
                leaks: self.session.leaks_here().map(|l| l.rect).collect(),
                ..Overlay::default()
            };
        }
        let selected = self.session.selected();
        Overlay {
            masks: frame
                .masks
                .iter()
                .map(|m| (m.region(), self.session.kind(m), Some(m.5) == selected))
                .collect(),
            weak: frame.weak.iter().map(|w| w.rect).collect(),
            leaks: self.session.leaks_here().map(|l| l.rect).collect(),
            draft: self.draft,
        }
    }

    pub(super) fn render_stage(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (width, height) = self.session.run().size;
        let image = self.image.clone();
        let overlay = self.overlay();
        let view = cx.entity().downgrade();
        div()
            .id("stage")
            .test_support()
            .flex_1()
            .min_h(px(160.))
            .bg(black())
            .cursor(if self.drawing { CursorStyle::Crosshair } else { CursorStyle::Arrow })
            .on_mouse_down(MouseButton::Left, cx.listener(Self::stage_down))
            .child(
                canvas(
                    move |bounds, _, cx| {
                        view.update(cx, |view, _| view.stage = bounds).ok();
                    },
                    move |bounds, (), window, _| {
                        let Some(fit) =
                            Fit::new(bounds.size.width.as_f32(), bounds.size.height.as_f32(), width, height)
                        else {
                            return;
                        };
                        let frame = rect(bounds.origin, (fit.left, fit.top, fit.size().0, fit.size().1));
                        if let Some(image) = image {
                            // A failed paint leaves the stage black for this frame; the next one retries.
                            window
                                .paint_image(frame, frame, Corners::default(), Arc::clone(&image), 0, false)
                                .ok();
                        }
                        paint_overlay(window, bounds.origin, &fit, &overlay);
                    },
                )
                .size_full(),
            )
    }

    fn fit(&self) -> Option<Fit> {
        let (width, height) = self.session.run().size;
        Fit::new(self.stage.size.width.as_f32(), self.stage.size.height.as_f32(), width, height)
    }

    fn stage_down(&mut self, event: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus, cx);
        let local = event.position - self.stage.origin;
        if self.drawing {
            self.draft = Some(Draft { start: local, end: local });
        } else if let Some(fit) = self.fit().filter(|_| !self.showing_output) {
            let (x, y) = fit.to_source(local.x.as_f32(), local.y.as_f32());
            let masks = self.session.frame().map(|f| f.masks.clone()).unwrap_or_default();
            match box_at(masks.iter().map(anon_core::MaskEntry::region), x, y) {
                Some(i) => self.session.toggle_select(masks[i].5),
                None => self.session.clear_selection(),
            }
        }
        cx.notify();
    }

    /// Mouse moves anywhere in the window: dragging a box or scrubbing the timeline.
    pub(super) fn pointer_move(&mut self, event: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        if event.pressed_button != Some(MouseButton::Left) {
            // The button went up where this window did not see it: drop the gesture.
            if self.draft.take().is_some() || self.scrubbing {
                self.scrubbing = false;
                cx.notify();
            }
            return;
        }
        if let Some(draft) = &mut self.draft {
            draft.end = event.position - self.stage.origin;
            cx.notify();
        } else if self.scrubbing {
            self.seek(event.position.x, cx);
        }
    }

    pub(super) fn pointer_up(&mut self, _: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.scrubbing = false;
        if let Some(draft) = self.draft.take() {
            self.finish_draft(draft, cx);
        }
    }

    fn finish_draft(&mut self, draft: Draft, cx: &mut Context<Self>) {
        let Some(fit) = self.fit() else { return };
        let (x0, y0) = fit.to_source(draft.start.x.as_f32(), draft.start.y.as_f32());
        let (x1, y1) = fit.to_source(draft.end.x.as_f32(), draft.end.y.as_f32());
        if (x1 - x0).abs() < MIN_BOX || (y1 - y0).abs() < MIN_BOX {
            self.set_status("Box too small; drag a larger one.", true);
            cx.notify();
            return;
        }
        self.drawing = false;
        let (from, to) = self.session.range();
        self.edit(&Edit::Add { from, to, rect: [x0, y0, x1, y1] }, "Added a box", cx);
    }
}
