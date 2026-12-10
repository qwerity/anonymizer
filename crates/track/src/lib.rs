//! Moves face boxes between keyframes with pyramidal Lucas-Kanade optical flow.
//!
//! Features are picked inside the box, tracked forwards and backwards, and only points that
//! return to within a pixel of where they started are trusted. The box moves by their median
//! shift and scales by their median spread ratio.

use anon_core::Rect;
use anon_imgproc::Gray;
use image::GrayImage;
use optical_flow_lk::{
    DEFAULT_MIN_EIGEN_THRESHOLD, TrackParams, TrackResult, TrackStatus, build_pyramid, calc_optical_flow_ex,
    good_features_to_track,
};

/// Pyramid levels including the full-resolution one (OpenCV `maxLevel = 3`).
/// A point in level-0 pixel coordinates.
type Point = (f32, f32);

const LEVELS: usize = 4;
const MAX_FEATURES: usize = 40;
const QUALITY: f32 = 0.01;
const MIN_DISTANCE: u32 = 3;
const MIN_POINTS: usize = 4;
const FB_MAX_ERROR: f32 = 1.0;
const SCALE_RANGE: (f32, f32) = (0.8, 1.25);
const PARAMS: TrackParams =
    TrackParams { window_size: 15, max_iterations: 30, min_eigen_threshold: DEFAULT_MIN_EIGEN_THRESHOLD };

/// A greyscale frame prepared for tracking; build it once per frame and reuse it for every box.
#[derive(Debug, Clone)]
pub struct Pyramid(Vec<GrayImage>);

impl Pyramid {
    /// Builds the image pyramid of a greyscale analysis frame.
    #[must_use]
    pub fn new(gray: &Gray) -> Self {
        let base = GrayImage::from_raw(gray.width(), gray.height(), gray.as_bytes().to_vec());
        // `from_raw` only fails on a size mismatch, which `Gray` rules out; an empty pyramid
        // would make every step report a lost track rather than panic.
        Self(base.map(|b| build_pyramid(&b, LEVELS)).unwrap_or_default())
    }

    fn base(&self) -> Option<&GrayImage> {
        self.0.first()
    }
}

/// OpenCV reports converged and iteration-capped points alike as found.
fn found(result: &TrackResult) -> bool {
    match result.status {
        TrackStatus::Tracked | TrackStatus::Diverged => true,
        TrackStatus::OutOfBounds | TrackStatus::LowTexture | TrackStatus::FbInconsistent => false,
    }
}

/// Up to [`MAX_FEATURES`] Shi-Tomasi corners inside `[x0, x1) x [y0, y1)`.
fn features_in(base: &GrayImage, (x0, y0, x1, y1): (u32, u32, u32, u32)) -> Vec<(f32, f32)> {
    // Detect on a crop with a small margin, so gradients at the box edge see real pixels.
    let m = 2;
    let (cx0, cy0) = (x0.saturating_sub(m), y0.saturating_sub(m));
    let (cx1, cy1) = ((x1 + m).min(base.width()), (y1 + m).min(base.height()));
    let crop = image::imageops::crop_imm(base, cx0, cy0, cx1 - cx0, cy1 - cy0).to_image();
    #[expect(clippy::cast_precision_loss, reason = "frame sizes are far below 2^24")]
    let inside = |(x, y): (f32, f32)| x >= x0 as f32 && x < x1 as f32 && y >= y0 as f32 && y < y1 as f32;
    #[expect(clippy::cast_precision_loss, reason = "frame sizes are far below 2^24")]
    let offset = (cx0 as f32, cy0 as f32);
    good_features_to_track(&crop, QUALITY, MIN_DISTANCE)
        .iter()
        .map(|c| {
            let (x, y) = c.position();
            (x + offset.0, y + offset.1)
        })
        .filter(|&p| inside(p))
        .take(MAX_FEATURES)
        .collect()
}

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    let n = values.len();
    Some(if n % 2 == 1 { values[n / 2] } else { f32::midpoint(values[n / 2 - 1], values[n / 2]) })
}

/// Median spread ratio of the tracked points around their centroids, clipped to [`SCALE_RANGE`].
fn scale_ratio(a: &[(f32, f32)], b: &[(f32, f32)]) -> f32 {
    #[expect(clippy::cast_precision_loss, reason = "few points")]
    let centroid = |p: &[(f32, f32)]| {
        let n = p.len() as f32;
        (p.iter().map(|v| v.0).sum::<f32>() / n, p.iter().map(|v| v.1).sum::<f32>() / n)
    };
    let (ca, cb) = (centroid(a), centroid(b));
    let mut ratios: Vec<f32> = a
        .iter()
        .zip(b)
        .filter_map(|(pa, pb)| {
            let da = (pa.0 - ca.0).hypot(pa.1 - ca.1);
            (da > 1.0).then(|| (pb.0 - cb.0).hypot(pb.1 - cb.1) / da)
        })
        .collect();
    let ratio = if ratios.len() >= 3 { median(&mut ratios).unwrap_or(1.0) } else { 1.0 };
    ratio.clamp(SCALE_RANGE.0, SCALE_RANGE.1)
}

/// Moves `rect` from frame `prev` to frame `cur`.
///
/// Returns the new box and whether tracking succeeded; on failure the box is returned unchanged
/// so the caller can widen it instead.
#[must_use]
pub fn klt_step(prev: &Pyramid, cur: &Pyramid, rect: Rect) -> (Rect, bool) {
    let (Some(base), Some(_)) = (prev.base(), cur.base()) else { return (rect, false) };
    #[expect(clippy::cast_possible_truncation, reason = "truncation towards zero, as the reference")]
    let (x, y, w, h) = (rect.x as i64, rect.y as i64, rect.w as i64, rect.h as i64);
    let (fw, fh) = (i64::from(base.width()), i64::from(base.height()));
    let (x0, y0, x1, y1) = (x.max(0), y.max(0), (x + w).min(fw), (y + h).min(fh));
    if x1 - x0 < 4 || y1 - y0 < 4 {
        return (rect, false);
    }
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "clipped to the frame")]
    let region = (x0 as u32, y0 as u32, x1 as u32, y1 as u32);
    let points = features_in(base, region);
    if points.len() < MIN_POINTS {
        return (rect, false);
    }
    let forward = calc_optical_flow_ex(&prev.0, &cur.0, &points, None, PARAMS);
    let moved: Vec<(f32, f32)> = forward.iter().map(|r| r.pos).collect();
    let backward = calc_optical_flow_ex(&cur.0, &prev.0, &moved, None, PARAMS);
    let (a, b): (Vec<Point>, Vec<Point>) = points
        .iter()
        .zip(forward.iter().zip(&backward))
        .filter(|(p, (f, r))| found(f) && found(r) && (p.0 - r.pos.0).hypot(p.1 - r.pos.1) < FB_MAX_ERROR)
        .map(|(p, (f, _))| (*p, f.pos))
        .unzip();
    if a.len() < MIN_POINTS {
        return (rect, false);
    }
    let mut dx: Vec<f32> = a.iter().zip(&b).map(|(p, q)| q.0 - p.0).collect();
    let mut dy: Vec<f32> = a.iter().zip(&b).map(|(p, q)| q.1 - p.1).collect();
    let (Some(sx), Some(sy)) = (median(&mut dx), median(&mut dy)) else { return (rect, false) };
    let scale = scale_ratio(&a, &b);
    let (cx, cy) = rect.center();
    let (nw, nh) = (rect.w * scale, rect.h * scale);
    (Rect::new(cx + sx - nw / 2.0, cy + sy - nh / 2.0, nw, nh), true)
}

/// Carries `rect` from `frames[0]` through every following frame.
///
/// Returns one box per frame in `frames[1..]` and the number of steps where tracking failed.
#[must_use]
pub fn propagate(frames: &[&Pyramid], rect: Rect) -> (Vec<Rect>, usize) {
    let mut boxes = Vec::with_capacity(frames.len().saturating_sub(1));
    let (mut lost, mut cur) = (0, rect);
    for pair in frames.windows(2) {
        let (next, ok) = klt_step(pair[0], pair[1], cur);
        lost += usize::from(!ok);
        cur = next;
        boxes.push(cur);
    }
    (boxes, lost)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured frame: smooth blobs whose positions are shifted by `(dx, dy)`.
    fn frame(dx: f32, dy: f32) -> Pyramid {
        let (w, h) = (160_u32, 120_u32);
        let data = (0..w * h)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "small test image")]
                let (x, y) = ((i % w) as f32 - dx, (i / w) as f32 - dy);
                let v = 128.0 + 60.0 * (x * 0.31).sin() * (y * 0.23).cos() + 40.0 * ((x + y) * 0.11).sin();
                #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "in 0..=255")]
                let px = v.clamp(0.0, 255.0) as u8;
                px
            })
            .collect();
        Pyramid::new(&Gray::from_vec(w, h, data).expect("valid size"))
    }

    #[test]
    fn pyramid_has_four_levels() {
        assert_eq!(frame(0.0, 0.0).0.len(), LEVELS);
    }

    #[test]
    fn follows_a_translation() {
        let (a, b) = (frame(0.0, 0.0), frame(3.0, -2.0));
        let (moved, ok) = klt_step(&a, &b, Rect::new(50.0, 40.0, 40.0, 40.0));
        assert!(ok);
        assert!((moved.x - 53.0).abs() < 0.3 && (moved.y - 38.0).abs() < 0.3, "{moved:?}");
        assert!((moved.w - 40.0).abs() < 2.0, "{moved:?}");
    }

    #[test]
    fn flat_or_tiny_boxes_report_failure_unchanged() {
        let flat = Pyramid::new(&Gray::from_vec(64, 64, vec![90; 64 * 64]).expect("valid size"));
        let rect = Rect::new(10.0, 10.0, 20.0, 20.0);
        assert_eq!(klt_step(&flat, &flat, rect), (rect, false));
        let tiny = Rect::new(10.0, 10.0, 3.0, 3.0);
        assert_eq!(klt_step(&frame(0.0, 0.0), &frame(0.0, 0.0), tiny), (tiny, false));
    }

    #[test]
    fn propagate_counts_lost_steps() {
        let frames = [frame(0.0, 0.0), frame(1.0, 0.0), frame(2.0, 0.0)];
        let refs: Vec<&Pyramid> = frames.iter().collect();
        let (boxes, lost) = propagate(&refs, Rect::new(50.0, 40.0, 40.0, 40.0));
        assert_eq!((boxes.len(), lost), (2, 0));
        assert!((boxes[1].x - 52.0).abs() < 0.3, "{boxes:?}");
    }
}
