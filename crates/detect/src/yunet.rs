//! YuNet (OpenCV Zoo, 2023mar), run directly on ONNX Runtime.
//!
//! The model must have symbolic height and width (see the README for the one-time export); the
//! decoding below follows OpenCV's `FaceDetectorYN` and matched it to within 3e-4 px in tests.

use std::path::Path;

use anon_core::{Detection, Landmarks, Rect, Source};
use anon_imgproc::Bgr;
use ort::value::TensorRef;

use crate::sessions::{Sessions, Shape};
use crate::{Backend, DetectError, inference, nms};

const STRIDES: [usize; 3] = [8, 16, 32];
const NMS_IOU: f32 = 0.3;
const TOP_K: usize = 5000;
const SHAPE: Shape = Shape { height: "height", width: "width", fixed: &[] };

/// The YuNet face detector.
pub struct YuNet {
    sessions: Sessions,
    /// Minimum score kept; low by default because fusion decides what is a face.
    threshold: f32,
    blob: Vec<f32>,
}

impl YuNet {
    /// Loads the dynamic-input YuNet model; [`Backend::Auto`] picks the first GPU backend that
    /// opens, else the CPU.
    ///
    /// # Errors
    /// [`DetectError::Load`] if the model is missing or unusable, or a named GPU backend cannot start.
    pub fn load(model: &Path, backend: Backend, threshold: f32) -> Result<Self, DetectError> {
        Ok(Self { sessions: Sessions::load(model, backend, SHAPE)?, threshold, blob: Vec::new() })
    }

    /// The backend inference runs on (never [`Backend::Auto`]). With CoreML chosen automatically it
    /// becomes [`Backend::Cpu`] if CoreML fails on the first frame.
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
        let mut candidates = Vec::new();
        for stride in STRIDES {
            let n = (pw / stride) * (ph / stride);
            let get = |name: String, width: usize| -> Result<&[f32], DetectError> {
                let value = outputs
                    .get(&name)
                    .ok_or_else(|| DetectError::OutputShape { name: name.clone(), dims: vec![] })?;
                let (dims, data) = value.try_extract_tensor::<f32>().map_err(inference)?;
                if data.len() != n * width {
                    return Err(DetectError::OutputShape { name, dims: dims.iter().copied().collect() });
                }
                Ok(data)
            };
            let level = Level {
                stride,
                cols: pw / stride,
                cls: get(format!("cls_{stride}"), 1)?,
                obj: get(format!("obj_{stride}"), 1)?,
                bbox: get(format!("bbox_{stride}"), 4)?,
                kps: get(format!("kps_{stride}"), 10)?,
            };
            level.decode(self.threshold, &mut candidates);
        }
        let boxes: Vec<Rect> = candidates.iter().map(|d| d.rect).collect();
        let scores: Vec<f32> = candidates.iter().map(|d| d.score).collect();
        Ok(nms(&boxes, &scores, self.threshold, NMS_IOU, TOP_K)
            .into_iter()
            .map(|i| candidates[i].clone())
            .collect())
    }
}

/// Writes the image as a BGR float blob in CHW layout (0..255, no normalisation), padded with
/// zeros on the bottom and right to `pw` x `ph`.
fn fill_blob(blob: &mut Vec<f32>, image: &Bgr, pw: usize, ph: usize) {
    blob.clear();
    blob.resize(3 * pw * ph, 0.0);
    let w = image.width() as usize;
    for (y, row) in image.as_bytes().chunks_exact(w * 3).enumerate() {
        for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
            for (c, &v) in px.iter().enumerate() {
                blob[c * pw * ph + y * pw + x] = f32::from(v);
            }
        }
    }
}

/// Raw outputs for one stride.
struct Level<'a> {
    stride: usize,
    cols: usize,
    cls: &'a [f32],
    obj: &'a [f32],
    bbox: &'a [f32],
    kps: &'a [f32],
}

impl Level<'_> {
    fn decode(&self, threshold: f32, out: &mut Vec<Detection>) {
        #[expect(clippy::cast_precision_loss, reason = "strides and grid positions are small")]
        let s = self.stride as f32;
        for i in 0..self.cls.len() {
            let score = (self.cls[i].clamp(0.0, 1.0) * self.obj[i].clamp(0.0, 1.0)).sqrt();
            if score <= threshold {
                continue;
            }
            #[expect(clippy::cast_precision_loss, reason = "grid positions are small")]
            let (r, c) = ((i / self.cols) as f32, (i % self.cols) as f32);
            let b = &self.bbox[i * 4..i * 4 + 4];
            let (cx, cy) = ((c + b[0]) * s, (r + b[1]) * s);
            let (bw, bh) = (b[2].exp() * s, b[3].exp() * s);
            let k = &self.kps[i * 10..i * 10 + 10];
            let landmarks: Landmarks = std::array::from_fn(|j| [(k[2 * j] + c) * s, (k[2 * j + 1] + r) * s]);
            out.push(Detection::new(
                Rect::new(cx - bw / 2.0, cy - bh / 2.0, bw, bh),
                score,
                Some(landmarks),
                Source::Yunet,
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_is_channel_major_and_zero_padded() {
        let image = Bgr::from_vec(2, 1, vec![1, 2, 3, 4, 5, 6]).expect("2x1 BGR");
        let mut blob = Vec::new();
        fill_blob(&mut blob, &image, 4, 2);
        assert_eq!(&blob[0..4], &[1.0, 4.0, 0.0, 0.0]);
        assert_eq!(&blob[8..12], &[2.0, 5.0, 0.0, 0.0]);
        assert_eq!(&blob[16..20], &[3.0, 6.0, 0.0, 0.0]);
        assert!(blob[4..8].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn decode_places_anchors_on_the_grid() {
        let level = Level {
            stride: 8,
            cols: 2,
            cls: &[0.0, 0.0, 0.0, 1.0],
            obj: &[0.0, 0.0, 0.0, 0.81],
            bbox: &[0.0; 12].iter().chain(&[0.5, 0.5, 0.0, 0.0]).copied().collect::<Vec<_>>(),
            kps: &[0.0; 40],
        };
        let mut out = Vec::new();
        level.decode(0.3, &mut out);
        assert_eq!(out.len(), 1);
        assert!((out[0].score - 0.9).abs() < 1e-6);
        assert_eq!(out[0].rect, Rect::new(8.0, 8.0, 8.0, 8.0));
        assert_eq!(out[0].landmarks.map(|l| l[0]), Some([8.0, 8.0]));
    }
}
