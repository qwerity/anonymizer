//! Cheap deterministic per-frame signals that decide when the costlier detectors must run.

use anon_imgproc::{Gray, GrayHistogram, ImageError, laplacian_variance, mean, mean_abs_diff, resize_area};

const THUMB: (u32, u32) = (160, 90);

/// Measurements on a 160 x 90 greyscale thumbnail.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Signals {
    /// Mean absolute difference to the previous thumbnail (0-255).
    pub motion: f32,
    /// This frame starts a new shot.
    pub scene_cut: bool,
    /// Laplacian variance; low values mean blur.
    pub sharpness: f32,
    /// Mean grey level.
    pub brightness: f32,
}

/// Computes motion, shot changes, blur and exposure.
///
/// A shot change is declared when the grey-level histogram decorrelates or the mean absolute
/// difference spikes; the second test catches cuts between similar-looking shots. False cuts are
/// safe: they only stop tracks being carried across and force a detection.
#[derive(Debug, Clone)]
pub struct Gate {
    scene_cut: f32,
    cut_motion: f32,
    prev: Option<(Gray, GrayHistogram)>,
}

impl Gate {
    /// A gate with the histogram-correlation and motion thresholds for shot changes.
    #[must_use]
    pub fn new(scene_cut: f32, cut_motion: f32) -> Self {
        Self { scene_cut, cut_motion, prev: None }
    }

    /// Measures one frame given its greyscale analysis image.
    ///
    /// # Errors
    /// Only for an empty image.
    pub fn measure(&mut self, gray: &Gray) -> Result<Signals, ImageError> {
        let thumb = resize_area(gray, THUMB.0, THUMB.1)?;
        let hist = GrayHistogram::of(&thumb);
        let (motion, scene_cut) = match &self.prev {
            Some((prev, prev_hist)) => {
                let motion = mean_abs_diff(&thumb, prev).unwrap_or(0.0);
                (motion, hist.correlation(prev_hist) < self.scene_cut || motion > self.cut_motion)
            }
            None => (0.0, false),
        };
        let signals =
            Signals { motion, scene_cut, sharpness: laplacian_variance(&thumb), brightness: mean(&thumb) };
        self.prev = Some((thumb, hist));
        Ok(signals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(v: u8) -> Gray {
        Gray::from_vec(320, 180, vec![v; 320 * 180]).expect("valid size")
    }

    #[test]
    fn first_frame_has_no_motion_and_a_jump_is_a_cut() {
        let mut gate = Gate::new(0.6, 25.0);
        let first = gate.measure(&flat(100)).expect("non-empty");
        assert!(first.motion.abs() < 1e-6 && !first.scene_cut);
        assert!(!gate.measure(&flat(102)).expect("non-empty").scene_cut);
        let jump = gate.measure(&flat(200)).expect("non-empty");
        assert!(jump.scene_cut && (jump.motion - 98.0).abs() < 1e-3);
        assert!((jump.brightness - 200.0).abs() < 1e-3);
    }
}
