//! Mapping between source-video pixels and the letterboxed frame on screen, and the timeline strip.

/// Where a `width` x `height` frame sits when fitted, aspect preserved, into a stage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    /// Top-left corner of the frame, relative to the stage.
    pub left: f32,
    pub top: f32,
    /// Screen pixels per source pixel.
    pub scale: f32,
    width: u32,
    height: u32,
}

impl Fit {
    /// Centres a `width` x `height` frame in a `stage_w` x `stage_h` stage; `None` if either is empty.
    ///
    /// ```
    /// let fit = anon_review::Fit::new(200.0, 100.0, 100, 100).expect("non-empty");
    /// assert_eq!((fit.left, fit.top, fit.scale), (50.0, 0.0, 1.0));
    /// ```
    #[must_use]
    pub fn new(stage_w: f32, stage_h: f32, width: u32, height: u32) -> Option<Self> {
        let (w, h) = (pixels(width), pixels(height));
        if !(stage_w > 0.0 && stage_h > 0.0 && w > 0.0 && h > 0.0) {
            return None;
        }
        let scale = (stage_w / w).min(stage_h / h);
        Some(Self {
            left: (stage_w - w * scale) / 2.0,
            top: (stage_h - h * scale) / 2.0,
            scale,
            width,
            height,
        })
    }

    /// Size of the fitted frame on screen.
    #[must_use]
    pub fn size(&self) -> (f32, f32) {
        (pixels(self.width) * self.scale, pixels(self.height) * self.scale)
    }

    /// Screen position, relative to the stage, of source pixel `(x, y)`.
    #[must_use]
    pub fn to_stage(&self, x: f32, y: f32) -> (f32, f32) {
        (self.left + x * self.scale, self.top + y * self.scale)
    }

    /// Source pixel under stage position `(x, y)`, clamped into the frame (letterbox bars map to its edge).
    #[must_use]
    pub fn to_source(&self, x: f32, y: f32) -> (i32, i32) {
        let clamp = |v: f32, max: u32| (v.round().clamp(0.0, pixels(max)) as i64).try_into().unwrap_or(0);
        (clamp((x - self.left) / self.scale, self.width), clamp((y - self.top) / self.scale, self.height))
    }

    /// Stage rectangle `(left, top, width, height)` of source corners `[x0, y0, x1, y1]`.
    #[must_use]
    pub fn corners(&self, [x0, y0, x1, y1]: [i32; 4]) -> (f32, f32, f32, f32) {
        let (left, top) = self.to_stage(coord(x0), coord(y0));
        (left, top, coord(x1 - x0).max(0.0) * self.scale, coord(y1 - y0).max(0.0) * self.scale)
    }

    /// Stage rectangle `(left, top, width, height)` of a source box `[x, y, w, h]`.
    #[must_use]
    pub fn xywh(&self, [x, y, w, h]: [f32; 4]) -> (f32, f32, f32, f32) {
        let (left, top) = self.to_stage(x, y);
        (left, top, w.max(0.0) * self.scale, h.max(0.0) * self.scale)
    }
}

#[expect(clippy::cast_precision_loss, reason = "frame sizes are far below 2^24")]
fn pixels(v: u32) -> f32 {
    v as f32
}

#[expect(clippy::cast_precision_loss, reason = "pixel coordinates are far below 2^24")]
fn coord(v: i32) -> f32 {
    v as f32
}

/// Frame index under `x` on a timeline `width` wide showing `frames` frames, clamped to the video.
///
/// ```
/// assert_eq!(anon_review::timeline_index(50.0, 100.0, 10), 5);
/// assert_eq!(anon_review::timeline_index(-3.0, 100.0, 10), 0);
/// ```
#[must_use]
pub fn timeline_index(x: f32, width: f32, frames: usize) -> usize {
    if frames == 0 || width <= 0.0 {
        return 0;
    }
    let fraction = f64::from((x / width).clamp(0.0, 1.0));
    #[expect(clippy::cast_precision_loss, reason = "frame counts are far below 2^52")]
    let position = (fraction * frames as f64).floor();
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "clamped to 0..=frames")]
    let index = position as usize;
    index.min(frames - 1)
}

/// Left edge and width of frame `index` on a timeline `width` wide showing `frames` frames; at least
/// one pixel wide, so single frames stay visible on long videos.
#[must_use]
pub fn timeline_span(index: usize, frames: usize, width: f32) -> (f32, f32) {
    if frames == 0 {
        return (0.0, 0.0);
    }
    #[expect(clippy::cast_precision_loss, reason = "frame counts are far below 2^24")]
    let (i, n) = (index as f32, frames as f32);
    (i * width / n, (width / n).max(1.0))
}

/// Position of the smallest box (corners `[x0, y0, x1, y1]`) containing source pixel `(x, y)`; the
/// smallest wins so a box inside a larger one can still be picked.
///
/// ```
/// let boxes = [[0, 0, 100, 100], [10, 10, 20, 20]];
/// assert_eq!(anon_review::box_at(boxes, 15, 15), Some(1));
/// ```
#[must_use]
pub fn box_at(boxes: impl IntoIterator<Item = [i32; 4]>, x: i32, y: i32) -> Option<usize> {
    boxes
        .into_iter()
        .enumerate()
        .filter(|(_, [x0, y0, x1, y1])| (*x0..=*x1).contains(&x) && (*y0..=*y1).contains(&y))
        .min_by_key(|(_, [x0, y0, x1, y1])| i64::from(x1 - x0) * i64::from(y1 - y0))
        .map(|(i, _)| i)
}

/// Runs of consecutive `true` marks as `(start, length)`, so the timeline paints one bar per run.
///
/// ```
/// assert_eq!(anon_review::runs([true, true, false, true]), vec![(0, 2), (3, 1)]);
/// ```
#[must_use]
pub fn runs(marks: impl IntoIterator<Item = bool>) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, on) in marks.into_iter().enumerate() {
        match out.last_mut() {
            Some((start, len)) if on && *start + *len == i => *len += 1,
            _ if on => out.push((i, 1)),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_stage_letterboxes_left_and_right() {
        let fit = Fit::new(400.0, 100.0, 200, 100).expect("non-empty");
        assert_eq!((fit.left, fit.top, fit.scale), (100.0, 0.0, 1.0));
        assert_eq!(fit.size(), (200.0, 100.0));
    }

    #[test]
    fn tall_stage_letterboxes_top_and_bottom() {
        let fit = Fit::new(960.0, 1000.0, 1920, 1080).expect("non-empty");
        assert_eq!(fit.scale, 0.5);
        assert_eq!((fit.left, fit.top), (0.0, 230.0));
    }

    #[test]
    fn mapping_round_trips_and_clamps() {
        let fit = Fit::new(960.0, 1000.0, 1920, 1080).expect("non-empty");
        let (x, y) = fit.to_stage(640.0, 360.0);
        assert_eq!(fit.to_source(x, y), (640, 360));
        assert_eq!(fit.to_source(-50.0, 0.0), (0, 0));
        assert_eq!(fit.to_source(5000.0, 5000.0), (1920, 1080));
    }

    #[test]
    fn boxes_map_from_both_formats() {
        let fit = Fit::new(200.0, 100.0, 100, 100).expect("non-empty");
        assert_eq!(fit.corners([10, 20, 30, 60]), (60.0, 20.0, 20.0, 40.0));
        assert_eq!(fit.xywh([10.0, 20.0, 20.0, 40.0]), (60.0, 20.0, 20.0, 40.0));
        assert_eq!(fit.corners([30, 20, 10, 60]).2, 0.0);
    }

    #[test]
    fn empty_sizes_have_no_fit() {
        assert!(Fit::new(0.0, 100.0, 10, 10).is_none());
        assert!(Fit::new(100.0, 100.0, 0, 10).is_none());
    }

    #[test]
    fn smallest_box_under_the_pointer_wins() {
        let boxes = [[0, 0, 100, 100], [10, 10, 20, 20], [50, 50, 60, 60]];
        assert_eq!(box_at(boxes, 15, 15), Some(1));
        assert_eq!(box_at(boxes, 80, 80), Some(0));
        assert_eq!(box_at(boxes, 100, 100), Some(0));
        assert_eq!(box_at(boxes, 101, 5), None);
        assert_eq!(box_at([], 0, 0), None);
    }

    #[test]
    fn runs_merge_neighbours() {
        assert_eq!(runs([false, true, true, true, false, false, true]), vec![(1, 3), (6, 1)]);
        assert!(runs([false, false]).is_empty());
        assert!(runs(std::iter::empty()).is_empty());
    }

    #[test]
    fn timeline_hits_and_spans() {
        assert_eq!(timeline_index(99.999, 100.0, 10), 9);
        assert_eq!(timeline_index(100.0, 100.0, 10), 9);
        assert_eq!(timeline_index(5.0, 100.0, 0), 0);
        assert_eq!(timeline_span(3, 10, 100.0), (30.0, 10.0));
        assert_eq!(timeline_span(500, 1000, 100.0), (50.0, 1.0));
    }
}
