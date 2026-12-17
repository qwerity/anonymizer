//! Faces looked for where people's heads are: the top of each person box is cut from the full
//! frame and resized to one size, so faces a few pixels wide in the analysis frame (people far from
//! a wide-angle camera) are seen at a size the detectors handle.

use anon_core::{Detection, Rect};
use anon_detect::{Person, RetinaFace, YuNet};
use anon_imgproc::{Bgr, resize_area};

use crate::PipelineError;

/// Side every head region is resized to: a multiple of 32 for the detectors, and one size so CoreML
/// compiles one more model per detector, not one per person.
pub const HEAD_INPUT: u32 = 224;
/// Smallest head region side, in source pixels.
const MIN_SIDE: f32 = 32.0;
/// Largest head region searched, as a share of the frame's shorter side. Faces in larger regions
/// are big enough for the full-frame detectors, and a person box that large is usually a close-up
/// of arms or a body, where the resized region makes textures look like faces. A larger region is
/// not returned either, so a face inside it gets no `head_face_score` rule in fusion.
const MAX_SIDE_SHARE: f32 = 0.25;
/// People per keyframe whose heads are searched, highest score first.
pub const MAX_HEADS: usize = 16;

/// Faces found in head regions, in source pixels.
#[derive(Debug, Default)]
pub struct HeadFaces {
    /// The searched regions.
    pub regions: Vec<Rect>,
    /// YuNet detections.
    pub primary: Vec<Detection>,
    /// RetinaFace detections.
    pub verifier: Vec<Detection>,
}

/// The square around the head of `person`, inside a `frame` (width, height) image.
///
/// The square is 1.2 times the person's width or 0.4 times their height, whichever is larger, and
/// starts a little above the box: for someone standing that covers head and shoulders, for someone
/// sitting or bending most of the box.
#[must_use]
pub fn head_region(person: Rect, frame: (f32, f32)) -> Rect {
    let side = (person.w * 1.2).max(person.h * 0.4).max(MIN_SIDE).min(frame.0).min(frame.1);
    let x = (person.x + person.w / 2.0 - side / 2.0).clamp(0.0, frame.0 - side);
    let y = (person.y - 0.1 * side).clamp(0.0, frame.1 - side);
    Rect::new(x, y, side, side)
}

/// Whether region `r` is small enough to search, in a `frame` (width, height) image.
fn small_enough(r: Rect, frame: (f32, f32)) -> bool {
    r.w <= MAX_SIDE_SHARE * frame.0.min(frame.1)
}

/// `d`, found in an image that maps to source pixels by scaling with `k` and moving by `origin`.
fn placed(d: &Detection, k: (f32, f32), origin: (f32, f32)) -> Detection {
    let mut out = d.scaled(k.0, k.1);
    out.rect.x += origin.0;
    out.rect.y += origin.1;
    if let Some(points) = &mut out.landmarks {
        for p in points {
            p[0] += origin.0;
            p[1] += origin.1;
        }
    }
    out
}

/// Runs both face detectors on the head regions of the [`MAX_HEADS`] highest-scoring `people` in
/// `full` (people in `full`'s pixels) whose region is small enough ([`MAX_SIDE_SHARE`]).
///
/// # Errors
/// Detector or image errors.
pub fn search(
    full: &Bgr,
    people: &[Person],
    yunet: &mut YuNet,
    retinaface: &mut RetinaFace,
) -> Result<HeadFaces, PipelineError> {
    #[expect(clippy::cast_precision_loss, reason = "frame sizes are far below 2^24")]
    let frame = (full.width() as f32, full.height() as f32);
    let mut people = people.to_vec();
    people.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut found = HeadFaces::default();
    let regions =
        people.iter().map(|person| head_region(person.rect, frame)).filter(|r| small_enough(*r, frame));
    for r in regions.take(MAX_HEADS) {
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "inside the frame")]
        let (x0, y0, x1, y1) =
            (r.x.floor() as u32, r.y.floor() as u32, (r.x + r.w).ceil() as u32, (r.y + r.h).ceil() as u32);
        let Some(crop) = full.crop(x0, y0, x1, y1) else { continue };
        let input = resize_area(&crop, HEAD_INPUT, HEAD_INPUT)?;
        #[expect(clippy::cast_precision_loss, reason = "crop sizes are far below 2^24")]
        let k = (crop.width() as f32 / HEAD_INPUT as f32, crop.height() as f32 / HEAD_INPUT as f32);
        #[expect(clippy::cast_precision_loss, reason = "frame sizes are far below 2^24")]
        let origin = (x0 as f32, y0 as f32);
        found.primary.extend(yunet.detect(&input)?.iter().map(|d| placed(d, k, origin)));
        found.verifier.extend(retinaface.detect(&input)?.iter().map(|d| placed(d, k, origin)));
        found.regions.push(r);
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use anon_core::Source;

    use super::*;

    #[test]
    fn a_standing_person_gets_a_square_over_head_and_shoulders() {
        let r = head_region(Rect::new(1000.0, 300.0, 60.0, 180.0), (1920.0, 1080.0));
        assert!((r.w - 72.0).abs() < 1e-4 && (r.h - 72.0).abs() < 1e-4, "{r:?}");
        assert!((r.x - 994.0).abs() < 1e-4 && (r.y - 292.8).abs() < 1e-4, "{r:?}");
    }

    #[test]
    fn regions_stay_inside_the_frame_and_are_never_tiny() {
        let r = head_region(Rect::new(0.0, 0.0, 5.0, 10.0), (100.0, 80.0));
        assert_eq!(r, Rect::new(0.0, 0.0, 32.0, 32.0));
        let r = head_region(Rect::new(90.0, 70.0, 300.0, 300.0), (100.0, 80.0));
        assert_eq!(r, Rect::new(20.0, 0.0, 80.0, 80.0));
    }

    #[test]
    fn only_small_head_regions_are_searched() {
        let frame = (1920.0, 1080.0);
        assert!(small_enough(head_region(Rect::new(1000.0, 300.0, 60.0, 180.0), frame), frame));
        assert!(!small_enough(head_region(Rect::new(0.0, 0.0, 1200.0, 1080.0), frame), frame));
    }

    #[test]
    fn detections_are_placed_back_in_source_pixels() {
        let d =
            Detection::new(Rect::new(10.0, 20.0, 30.0, 40.0), 0.9, Some([[10.0, 20.0]; 5]), Source::Yunet);
        let p = placed(&d, (0.5, 0.5), (100.0, 200.0));
        assert_eq!(p.rect, Rect::new(105.0, 210.0, 15.0, 20.0));
        assert_eq!(p.landmarks.map(|l| l[0]), Some([105.0, 210.0]));
    }
}
