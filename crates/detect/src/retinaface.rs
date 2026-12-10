//! RetinaFace with a ResNet50 backbone (biubug6/Pytorch_Retinaface, MIT), the independently
//! trained verifier.
//!
//! The model must have symbolic height and width (see the README for the one-time export). Its
//! anchors and decoding follow the reference `detect.py`: three strides, two anchor sizes each, and
//! box and landmark offsets scaled by variances 0.1 and 0.2.

use std::path::Path;

use anon_core::{Detection, Landmarks, Rect, Source};
use anon_imgproc::Bgr;
use ort::value::TensorRef;

use crate::sessions::{Sessions, Shape};
use crate::{Backend, DetectError, inference, nms};

const LEVELS: [(usize, [f32; 2]); 3] = [(8, [16.0, 32.0]), (16, [64.0, 128.0]), (32, [256.0, 512.0])];
const MEAN_BGR: [f32; 3] = [104.0, 117.0, 123.0];
const VARIANCE: [f32; 2] = [0.1, 0.2];
const NMS_IOU: f32 = 0.4;
const TOP_K: usize = 5000;
const SHAPE: Shape = Shape { height: "h", width: "w", fixed: &[("b", 1)] };

/// The RetinaFace ResNet50 face detector.
pub struct RetinaFace {
    sessions: Sessions,
    /// Minimum face probability kept.
    threshold: f32,
    blob: Vec<f32>,
}

impl RetinaFace {
    /// Loads the dynamic-input model; [`Backend::Auto`] picks the first GPU backend that opens,
    /// else the CPU.
    ///
    /// # Errors
    /// [`DetectError::Load`] if the model is missing or unusable, or a named GPU backend cannot start.
    pub fn load(model: &Path, backend: Backend, threshold: f32) -> Result<Self, DetectError> {
        Ok(Self { sessions: Sessions::load(model, backend, SHAPE)?, threshold, blob: Vec::new() })
    }

    /// The backend inference runs on (never [`Backend::Auto`]).
    #[must_use]
    pub const fn backend(&self) -> Backend {
        self.sessions.backend()
    }

    /// Detects faces in a BGR image of any size; results are in that image's pixels.
    ///
    /// # Errors
    /// [`DetectError::Inference`] or [`DetectError::OutputShape`] if the model misbehaves.
    pub fn detect(&mut self, image: &Bgr) -> Result<Vec<Detection>, DetectError> {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let (pw, ph) = (w.div_ceil(32) * 32, h.div_ceil(32) * 32);
        fill_blob(&mut self.blob, image, pw, ph);
        let tensor =
            TensorRef::from_array_view(([1_usize, 3, ph, pw], self.blob.as_slice())).map_err(inference)?;
        let outputs = self.sessions.get(pw, ph)?.run(ort::inputs!["input" => tensor]).map_err(inference)?;
        let anchors = anchors(pw, ph);
        let get = |name: &str, width: usize| -> Result<&[f32], DetectError> {
            let value = outputs
                .get(name)
                .ok_or_else(|| DetectError::OutputShape { name: name.to_owned(), dims: vec![] })?;
            let (dims, data) = value.try_extract_tensor::<f32>().map_err(inference)?;
            if data.len() != anchors.len() * width {
                return Err(DetectError::OutputShape {
                    name: name.to_owned(),
                    dims: dims.iter().copied().collect(),
                });
            }
            Ok(data)
        };
        let (loc, conf, landms) = (get("loc", 4)?, get("conf", 2)?, get("landms", 10)?);
        let mut candidates = Vec::new();
        for (k, anchor) in anchors.iter().enumerate() {
            let score = conf[k * 2 + 1];
            if score >= self.threshold {
                candidates.push(decode(anchor, &loc[k * 4..k * 4 + 4], &landms[k * 10..k * 10 + 10], score));
            }
        }
        let boxes: Vec<Rect> = candidates.iter().map(|d| d.rect).collect();
        let scores: Vec<f32> = candidates.iter().map(|d| d.score).collect();
        Ok(nms(&boxes, &scores, self.threshold, NMS_IOU, TOP_K)
            .into_iter()
            .map(|i| candidates[i].clone())
            .collect())
    }
}

/// Anchor centres and sizes `(cx, cy, size)` in pixels, in the model's output order.
fn anchors(pw: usize, ph: usize) -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    for (stride, sizes) in LEVELS {
        #[expect(clippy::cast_precision_loss, reason = "feature-map coordinates are small")]
        for row in 0..ph.div_ceil(stride) {
            for col in 0..pw.div_ceil(stride) {
                for size in sizes {
                    let s = stride as f32;
                    out.push([(col as f32 + 0.5) * s, (row as f32 + 0.5) * s, size]);
                }
            }
        }
    }
    out
}

/// One detection from its anchor and raw box (`dx, dy, dw, dh`) and landmark offsets.
fn decode(anchor: &[f32; 3], loc: &[f32], landms: &[f32], score: f32) -> Detection {
    let [cx, cy, size] = *anchor;
    let (x, y) = (cx + loc[0] * VARIANCE[0] * size, cy + loc[1] * VARIANCE[0] * size);
    let (w, h) = (size * (loc[2] * VARIANCE[1]).exp(), size * (loc[3] * VARIANCE[1]).exp());
    let landmarks: Landmarks = std::array::from_fn(|i| {
        [cx + landms[2 * i] * VARIANCE[0] * size, cy + landms[2 * i + 1] * VARIANCE[0] * size]
    });
    Detection::new(Rect::new(x - w / 2.0, y - h / 2.0, w, h), score, Some(landmarks), Source::RetinaFace)
}

/// Writes the image as a BGR float blob in CHW layout with the training mean subtracted, padded
/// with zeros (the mean colour) on the bottom and right to `pw` x `ph`.
fn fill_blob(blob: &mut Vec<f32>, image: &Bgr, pw: usize, ph: usize) {
    blob.clear();
    blob.resize(3 * pw * ph, 0.0);
    let w = image.width() as usize;
    for (y, row) in image.as_bytes().chunks_exact(w * 3).enumerate() {
        for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
            for (c, &v) in px.iter().enumerate() {
                blob[c * pw * ph + y * pw + x] = f32::from(v) - MEAN_BGR[c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_follow_the_reference_layout() {
        let a = anchors(64, 32);
        assert_eq!(a.len(), (8 * 4 + 4 * 2 + 2) * 2);
        assert_eq!(a[0], [4.0, 4.0, 16.0]);
        assert_eq!(a[1], [4.0, 4.0, 32.0]);
        assert_eq!(a[2], [12.0, 4.0, 16.0]);
        assert_eq!(a[64], [8.0, 8.0, 64.0]);
        assert_eq!(a[80], [16.0, 16.0, 256.0]);
    }

    #[test]
    fn zero_offsets_give_the_anchor_box() {
        let d = decode(&[100.0, 50.0, 32.0], &[0.0; 4], &[0.0; 10], 0.9);
        assert_eq!(d.rect, Rect::new(84.0, 34.0, 32.0, 32.0));
        assert_eq!(d.landmarks, Some([[100.0, 50.0]; 5]));
        let d = decode(&[100.0, 50.0, 32.0], &[1.0, -1.0, 0.0, 0.0], &[1.0; 10], 0.9);
        assert!((d.rect.x - (84.0 + 3.2)).abs() < 1e-4 && (d.rect.y - (34.0 - 3.2)).abs() < 1e-4);
    }
}
