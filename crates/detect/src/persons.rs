//! Person detector: a COCO YOLO model exported by Ultralytics with a fixed input size (raw output
//! `[1, 4 + classes, anchors]`, class 0 `person`).
//!
//! Faces in wide shots (CCTV, room cameras) are a few pixels wide at the analysis size, below what
//! YuNet finds. People stay large enough to detect, so their boxes say where to look for faces at
//! a larger scale.

use std::path::Path;

use anon_core::Rect;
use anon_imgproc::{Bgr, resize_area};
use ort::session::Session;
use ort::value::TensorRef;

use crate::{Backend, DetectError, inference, nms, open};

/// Letterbox padding value Ultralytics trains with.
const PAD_VALUE: f32 = 114.0 / 255.0;
/// Boxes of people overlapping more than this are one person.
const NMS_IOU: f32 = 0.7;
const TOP_K: usize = 300;

/// One detected person, in the pixels of the image given to [`Persons::detect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Person {
    pub rect: Rect,
    pub score: f32,
}

/// How an image was scaled and padded into the model input.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Letterbox {
    scale: f32,
    pad_x: usize,
    pad_y: usize,
    width: u32,
    height: u32,
}

impl Letterbox {
    fn fit(image: (u32, u32), input: (usize, usize)) -> Self {
        #[expect(clippy::cast_precision_loss, reason = "image and input sizes are far below 2^24")]
        let scale = (input.0 as f32 / image.0 as f32).min(input.1 as f32 / image.1 as f32);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "a positive size no larger than the input"
        )]
        let size = |v: u32, max: usize| ((v as f32 * scale).round() as usize).clamp(1, max);
        let (width, height) = (size(image.0, input.0), size(image.1, input.1));
        Self {
            scale,
            pad_x: (input.0 - width) / 2,
            pad_y: (input.1 - height) / 2,
            width: u32::try_from(width).unwrap_or(1),
            height: u32::try_from(height).unwrap_or(1),
        }
    }
}

/// A YOLO person detector.
pub struct Persons {
    session: Session,
    /// Model input (width, height).
    input: (usize, usize),
    /// Number of rows in the output, 4 box values plus one score per class, where the model says.
    rows: Option<usize>,
    threshold: f32,
    blob: Vec<f32>,
}

/// Reads the fixed `[1, 3, height, width]` input size of the model.
fn input_size(session: &Session) -> Result<(usize, usize), String> {
    let shape = session
        .inputs()
        .first()
        .and_then(|input| input.dtype().tensor_shape())
        .ok_or_else(|| "the model has no tensor input".to_owned())?;
    match **shape {
        [1, 3, h, w] if h > 0 && w > 0 => {
            Ok((usize::try_from(w).unwrap_or(0), usize::try_from(h).unwrap_or(0)))
        }
        _ => Err(format!("expected a fixed [1, 3, height, width] input, found {:?}", &**shape)),
    }
}

/// Checks that class 0 is `person` where the exporter stored class names, and returns the number
/// of output rows the class count implies (`None` when no names are stored).
fn class_rows(session: &Session) -> Result<Option<usize>, String> {
    let metadata = session.metadata().map_err(|e| e.to_string())?;
    let Some(names) = metadata.custom("names") else { return Ok(None) };
    if !names.starts_with("{0: 'person'") {
        return Err(format!("class 0 of the model is not 'person': {names:.60}"));
    }
    Ok(Some(4 + names.matches(": '").count()))
}

impl Persons {
    /// Loads a person model; [`Backend::Auto`] picks the first GPU backend that opens, else the CPU.
    /// Detections scoring at or below `threshold` are dropped.
    ///
    /// # Errors
    /// [`DetectError::Load`] if the model is missing, has no fixed input size, or class 0 is not
    /// `person`.
    pub fn load(model: &Path, backend: Backend, threshold: f32) -> Result<Self, DetectError> {
        let load_error = |message: String| DetectError::Load { path: model.display().to_string(), message };
        let (session, _) = open(model, backend, &[])?;
        let input = input_size(&session).map_err(load_error)?;
        let rows = class_rows(&session).map_err(load_error)?;
        Ok(Self { session, input, rows, threshold, blob: Vec::new() })
    }

    /// Detects people in a BGR image of any size; results are in that image's pixels.
    ///
    /// # Errors
    /// [`DetectError::Inference`] or [`DetectError::OutputShape`] if the model misbehaves.
    pub fn detect(&mut self, image: &Bgr) -> Result<Vec<Person>, DetectError> {
        let fit = Letterbox::fit((image.width(), image.height()), self.input);
        let scaled =
            resize_area(image, fit.width, fit.height).map_err(|e| DetectError::Inference(e.to_string()))?;
        fill_blob(&mut self.blob, &scaled, self.input, fit);
        let (w, h) = self.input;
        let tensor =
            TensorRef::from_array_view(([1_usize, 3, h, w], self.blob.as_slice())).map_err(inference)?;
        let outputs = self.session.run(ort::inputs![tensor]).map_err(inference)?;
        let (dims, data) = outputs[0].try_extract_tensor::<f32>().map_err(inference)?;
        let (rows, anchors) = match **dims {
            [1, rows, anchors] if rows > 4 && anchors > 0 => {
                (usize::try_from(rows).unwrap_or(0), usize::try_from(anchors).unwrap_or(0))
            }
            _ => return Err(DetectError::OutputShape { name: "output0".to_owned(), dims: dims.to_vec() }),
        };
        if self.rows.is_some_and(|expected| expected != rows) || data.len() != rows * anchors {
            return Err(DetectError::OutputShape { name: "output0".to_owned(), dims: dims.to_vec() });
        }
        Ok(decode(data, anchors, fit, self.threshold))
    }
}

/// Writes the letterboxed image as an RGB float blob in CHW layout, scaled to 0..1.
fn fill_blob(blob: &mut Vec<f32>, scaled: &Bgr, (w, h): (usize, usize), fit: Letterbox) {
    blob.clear();
    blob.resize(3 * w * h, PAD_VALUE);
    let sw = scaled.width() as usize;
    for (y, row) in scaled.as_bytes().chunks_exact(sw * 3).enumerate() {
        for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
            let at = (y + fit.pad_y) * w + x + fit.pad_x;
            for (c, &v) in px.iter().rev().enumerate() {
                blob[c * w * h + at] = f32::from(v) / 255.0;
            }
        }
    }
}

/// Person boxes (class row 4) above `threshold`, mapped back to image pixels, after NMS.
fn decode(data: &[f32], anchors: usize, fit: Letterbox, threshold: f32) -> Vec<Person> {
    let row = |r: usize, a: usize| data[r * anchors + a];
    #[expect(clippy::cast_precision_loss, reason = "padding is far below 2^24")]
    let (px, py) = (fit.pad_x as f32, fit.pad_y as f32);
    #[expect(clippy::cast_precision_loss, reason = "image sizes are far below 2^24")]
    let (iw, ih) = (fit.width as f32 / fit.scale, fit.height as f32 / fit.scale);
    let mut found = Vec::new();
    for a in 0..anchors {
        let score = row(4, a);
        if score <= threshold {
            continue;
        }
        let (cx, cy, bw, bh) = (row(0, a), row(1, a), row(2, a), row(3, a));
        let x0 = ((cx - bw / 2.0 - px) / fit.scale).clamp(0.0, iw);
        let y0 = ((cy - bh / 2.0 - py) / fit.scale).clamp(0.0, ih);
        let x1 = ((cx + bw / 2.0 - px) / fit.scale).clamp(0.0, iw);
        let y1 = ((cy + bh / 2.0 - py) / fit.scale).clamp(0.0, ih);
        if x1 > x0 && y1 > y0 {
            found.push(Person { rect: Rect::new(x0, y0, x1 - x0, y1 - y0), score });
        }
    }
    let boxes: Vec<Rect> = found.iter().map(|p| p.rect).collect();
    let scores: Vec<f32> = found.iter().map(|p| p.score).collect();
    nms(&boxes, &scores, threshold, NMS_IOU, TOP_K).into_iter().map(|i| found[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_centres_a_wide_frame() {
        let fit = Letterbox::fit((1920, 1080), (640, 640));
        assert_eq!((fit.width, fit.height, fit.pad_x, fit.pad_y), (640, 360, 0, 140));
        assert!((fit.scale - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn decode_keeps_people_above_the_threshold_in_image_pixels() {
        let fit = Letterbox::fit((1920, 1080), (640, 640));
        // Two anchors, one class: rows cx, cy, w, h, person.
        let data = [
            320.0, 100.0, // cx
            320.0, 100.0, // cy
            30.0, 10.0, // w
            60.0, 10.0, // h
            0.9, 0.1, // person
        ];
        let people = decode(&data, 2, fit, 0.25);
        assert_eq!(people.len(), 1);
        let r = people[0].rect;
        assert!((r.x - 915.0).abs() < 1e-3 && (r.y - 450.0).abs() < 1e-3, "{r:?}");
        assert!((r.w - 90.0).abs() < 1e-3 && (r.h - 180.0).abs() < 1e-3, "{r:?}");
    }

    #[test]
    fn blob_is_rgb_channel_major_inside_the_padding() {
        let image = Bgr::from_vec(2, 1, vec![10, 20, 30, 40, 50, 60]).expect("2x1 BGR");
        let fit = Letterbox::fit((2, 1), (2, 3));
        let mut blob = Vec::new();
        fill_blob(&mut blob, &image, (2, 3), fit);
        assert_eq!(fit.pad_y, 1);
        assert!((blob[2] - 30.0 / 255.0).abs() < 1e-6, "red plane, row 1: {blob:?}");
        assert!((blob[6 + 2] - 20.0 / 255.0).abs() < 1e-6, "green plane");
        assert!((blob[12 + 3] - 40.0 / 255.0).abs() < 1e-6, "blue plane");
        assert!((blob[0] - PAD_VALUE).abs() < 1e-6, "padding");
    }
}
