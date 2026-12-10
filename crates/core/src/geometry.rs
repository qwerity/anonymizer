//! Boxes and the deterministic landmark plausibility check.

use serde::{Deserialize, Serialize};

/// Five `[x, y]` points: right eye, left eye, nose tip, right mouth corner, left mouth corner.
pub type Landmarks = [[f32; 2]; 5];

/// An axis-aligned box `(x, y, w, h)` in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    /// A box from its top-left corner and size.
    #[must_use]
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    /// The box scaled by `(sx, sy)` about the origin.
    #[must_use]
    pub fn scaled(self, sx: f32, sy: f32) -> Self {
        Self::new(self.x * sx, self.y * sy, self.w * sx, self.h * sy)
    }

    /// Centre point.
    #[must_use]
    pub fn center(self) -> (f32, f32) {
        (self.x + self.w / 2.0, self.y + self.h / 2.0)
    }

    /// Intersection over union; zero when either box is empty.
    #[must_use]
    pub fn iou(self, other: Self) -> f32 {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = (self.x + self.w).min(other.x + other.w);
        let y2 = (self.y + self.h).min(other.y + other.h);
        let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
        let union = self.w * self.h + other.w * other.h - inter;
        if union > 0.0 { inter / union } else { 0.0 }
    }

    /// Expands the box by `pad` times its size on every side and clips it to a `width` x `height`
    /// frame; returns integer `[x0, y0, x1, y1]`.
    ///
    /// Truncation towards zero matches the original Python prototype's mask logs.
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "values are clipped to the frame first")]
    pub fn padded(self, pad: f32, width: u32, height: u32) -> [i32; 4] {
        #[expect(clippy::cast_precision_loss, reason = "frame sizes are far below 2^24")]
        let (w, h) = (width as f32, height as f32);
        [
            (self.x - pad * self.w).max(0.0) as i32,
            (self.y - pad * self.h).max(0.0) as i32,
            (self.x + self.w * (1.0 + pad)).min(w) as i32,
            (self.y + self.h * (1.0 + pad)).min(h) as i32,
        ]
    }

    /// Whether the box touches the frame border within `margin` of the larger frame side.
    #[must_use]
    pub fn touches_edge(self, width: f32, height: f32, margin: f32) -> bool {
        let m = margin * width.max(height);
        self.x <= m || self.y <= m || self.x + self.w >= width - m || self.y + self.h >= height - m
    }
}

/// Checks that YuNet's landmarks are arranged like a face.
///
/// Works in the frame aligned with the eye axis, so in-plane head tilt is tolerated. Eyes must sit
/// above the nose, the nose above the mouth, and the eye spacing must suit the box width.
#[must_use]
pub fn landmarks_plausible(rect: Rect, landmarks: Option<&Landmarks>) -> bool {
    let Some(lm) = landmarks else { return false };
    let eye = [lm[1][0] - lm[0][0], lm[1][1] - lm[0][1]];
    let eye_dist = eye[0].hypot(eye[1]);
    if eye_dist < 1e-3 || !(0.2..=0.75).contains(&(eye_dist / rect.w.max(1e-3))) {
        return false;
    }
    let ux = [eye[0] / eye_dist, eye[1] / eye_dist];
    let uy = [-ux[1], ux[0]];
    let origin = [(lm[0][0] + lm[1][0]) / 2.0, (lm[0][1] + lm[1][1]) / 2.0];
    let local = lm.map(|[x, y]| {
        let (dx, dy) = (x - origin[0], y - origin[1]);
        [dx * ux[0] + dy * ux[1], dx * uy[0] + dy * uy[1]]
    });
    let nose = local[2];
    let mouth = [(local[3][0] + local[4][0]) / 2.0, (local[3][1] + local[4][1]) / 2.0];
    let mouth_w = (local[4][0] - local[3][0]).abs();
    0.15 * eye_dist < nose[1]
        && nose[1] < mouth[1]
        && mouth[1] < 1.6 * eye_dist
        && nose[0].abs() < 0.6 * eye_dist
        && 0.3 * eye_dist < mouth_w
        && mouth_w < 1.6 * eye_dist
}

#[cfg(test)]
mod tests {
    use super::*;

    const FACE: Landmarks = [[38.0, 45.0], [62.0, 45.0], [50.0, 58.0], [41.0, 70.0], [59.0, 70.0]];

    #[test]
    fn iou_of_identical_boxes_is_one_and_disjoint_is_zero() {
        let a = Rect::new(0.0, 0.0, 10.0, 10.0);
        assert!((a.iou(a) - 1.0).abs() < 1e-6);
        assert!(a.iou(Rect::new(20.0, 20.0, 5.0, 5.0)).abs() < 1e-6);
        assert!((a.iou(Rect::new(5.0, 0.0, 10.0, 10.0)) - 50.0 / 150.0).abs() < 1e-6);
    }

    #[test]
    fn padded_clips_to_the_frame() {
        assert_eq!(Rect::new(10.0, 10.0, 100.0, 100.0).padded(0.25, 1920, 1080), [0, 0, 135, 135]);
        assert_eq!(Rect::new(1850.0, 1000.0, 100.0, 100.0).padded(0.0, 1920, 1080), [1850, 1000, 1920, 1080]);
    }

    #[test]
    fn upright_and_tilted_faces_are_plausible() {
        let rect = Rect::new(25.0, 25.0, 50.0, 60.0);
        assert!(landmarks_plausible(rect, Some(&FACE)));
        let (s, c) = 0.5_f32.sin_cos();
        let tilted = FACE.map(|[x, y]| {
            let (dx, dy) = (x - 50.0, y - 55.0);
            [50.0 + dx * c - dy * s, 55.0 + dx * s + dy * c]
        });
        assert!(landmarks_plausible(rect, Some(&tilted)));
    }

    #[test]
    fn scrambled_or_missing_landmarks_are_rejected() {
        let rect = Rect::new(25.0, 25.0, 50.0, 60.0);
        let upside_down = FACE.map(|[x, y]| [x, 110.0 - y]);
        assert!(!landmarks_plausible(rect, Some(&upside_down)));
        assert!(!landmarks_plausible(Rect::new(0.0, 0.0, 500.0, 500.0), Some(&FACE)));
        assert!(!landmarks_plausible(rect, None));
    }
}
