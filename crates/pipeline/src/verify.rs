//! Post-hoc verification of an anonymized output, independent of the pass that produced it.
//!
//! * Leak scan: faces are detected again on the output at 1280 px with both detectors; any hit
//!   whose centre lies outside every logged mask is a leak candidate for review.
//! * Quality: SSIM between source and output with the masked regions excluded.

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::Path;

use anon_core::{FrameLog, Rect, landmarks_plausible};
use anon_detect::{RetinaFace, YuNet};
use anon_imgproc::{Bgr, Gray, gaussian_blur, resize_area};
use anon_video::{DecodedFrame, Decoder, VideoError};
use serde::{Deserialize, Serialize};

use crate::{Models, PipelineError, round};

const SCAN_WIDTH: u32 = 1280;
const YUNET_THRESHOLD: f32 = 0.5;
const VERIFIER_THRESHOLD: f32 = 0.7;
const VERIFIER_WIDTH: u32 = 640;
/// Leak scan stride in frames.
const SCAN_EVERY: u64 = 5;
/// SSIM sample stride in frames.
const SSIM_EVERY: u64 = 30;

/// A face-like detection outside every mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Leak {
    pub i: u64,
    pub pts: i64,
    /// Box `[x, y, w, h]` in output pixels.
    #[serde(rename = "box")]
    pub rect: [f32; 4],
    pub score: f32,
    /// `yunet` or `retinaface`.
    pub detector: String,
}

/// Outcome of the scan.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VerifyResult {
    pub leak_candidates: Vec<Leak>,
    pub frames_scanned: usize,
    pub ssim_unmasked_mean: Option<f64>,
    pub ssim_unmasked_min: Option<f64>,
    pub ssim_samples: usize,
}

fn inside_any(rect: Rect, regions: &[[i32; 4]]) -> bool {
    let (cx, cy) = rect.center();
    #[expect(clippy::cast_precision_loss, reason = "pixel coordinates are small")]
    let hit = regions
        .iter()
        .any(|r| r[0] as f32 <= cx && cx <= r[2] as f32 && r[1] as f32 <= cy && cy <= r[3] as f32);
    hit
}

/// Mean structural similarity of two equally sized grey images (11 x 11 Gaussian, sigma 1.5).
fn ssim(a: &Gray, b: &Gray) -> f64 {
    let (w, h) = (a.width() as usize, a.height() as usize);
    let fa: Vec<f32> = a.as_bytes().iter().map(|&v| f32::from(v)).collect();
    let fb: Vec<f32> = b.as_bytes().iter().map(|&v| f32::from(v)).collect();
    let blur = |p: &[f32]| gaussian_blur(p, w, h, 11, 1.5);
    let product = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).collect::<Vec<f32>>();
    let (mu_a, mu_b) = (blur(&fa), blur(&fb));
    let (saa, sbb, sab) = (blur(&product(&fa, &fa)), blur(&product(&fb, &fb)), blur(&product(&fa, &fb)));
    let (c1, c2) = ((0.01_f64 * 255.0).powi(2), (0.03_f64 * 255.0).powi(2));
    let mut total = 0.0_f64;
    for i in 0..fa.len() {
        let (ma, mb) = (f64::from(mu_a[i]), f64::from(mu_b[i]));
        let (va, vb, cov) =
            (f64::from(saa[i]) - ma * ma, f64::from(sbb[i]) - mb * mb, f64::from(sab[i]) - ma * mb);
        total += ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2));
    }
    #[expect(clippy::cast_precision_loss, reason = "pixel counts are far below 2^52")]
    let mean = total / fa.len() as f64;
    mean
}

/// Copies the masked regions of `src` into `out`, so SSIM measures only the unmasked area.
fn restore_regions(out: &mut Gray, src: &Gray, regions: &[[i32; 4]]) {
    for r in regions {
        let to_u32 = |v: i32| u32::try_from(v.max(0)).unwrap_or(0);
        if let Some(patch) = src.crop(to_u32(r[0]), to_u32(r[1]), to_u32(r[2]), to_u32(r[3])) {
            out.paste(&patch, to_u32(r[0]), to_u32(r[1]));
        }
    }
}

/// `image` resized to `width` (height in proportion) and the factor that maps its pixels back.
fn at_width(image: &Bgr, width: u32) -> Result<(Bgr, f32), PipelineError> {
    let (w, h) = (image.width(), image.height());
    let height = u32::try_from(u64::from(width) * u64::from(h) / u64::from(w)).unwrap_or(h).max(1);
    #[expect(clippy::cast_precision_loss, reason = "frame sizes are far below 2^24")]
    let back = w as f32 / width as f32;
    Ok((resize_area(image, width, height)?, back))
}

/// The next frame, converted only when `keep`; `None` at the end. A frame that is not kept is not
/// converted (nor checked for errors).
fn next_frame(decoder: &mut Decoder, keep: bool) -> Option<Option<Result<DecodedFrame, VideoError>>> {
    if keep { decoder.next().map(Some) } else { decoder.skip_frame().map(|_| None) }
}

/// Leak scan on every fifth output frame and SSIM on every thirtieth frame.
///
/// # Errors
/// Video or detector errors.
pub fn scan(
    src: &Path,
    out: &Path,
    log: &[FrameLog],
    models: &Models,
) -> Result<VerifyResult, PipelineError> {
    scan_with_progress(src, out, log, models, &|_| ControlFlow::Continue(()))
}

/// [`scan`], calling `progress` with the number of frame pairs read so far after each pair; when it
/// returns [`ControlFlow::Break`], the scan stops.
///
/// # Errors
/// Video or detector errors, or [`PipelineError::Cancelled`].
pub fn scan_with_progress(
    src: &Path,
    out: &Path,
    log: &[FrameLog],
    models: &Models,
    progress: &dyn Fn(u64) -> ControlFlow<()>,
) -> Result<VerifyResult, PipelineError> {
    let by_index: HashMap<u64, &FrameLog> = log.iter().map(|e| (e.i, e)).collect();
    let mut yunet = YuNet::load(&models.yunet, models.backend, YUNET_THRESHOLD)?;
    let mut retinaface = RetinaFace::load(&models.retinaface, models.backend, VERIFIER_THRESHOLD)?;
    let (mut leaks, mut ssims, mut scanned) = (Vec::new(), Vec::new(), 0);
    let (mut source, mut output) = (Decoder::open(src)?, Decoder::open(out)?);
    for i in 0_u64.. {
        let (scan_leaks, scan_ssim) = (i.is_multiple_of(SCAN_EVERY), i.is_multiple_of(SSIM_EVERY));
        let Some(fa) = next_frame(&mut source, scan_ssim) else { break };
        let Some(fb) = next_frame(&mut output, scan_leaks || scan_ssim) else { break };
        if progress(i + 1).is_break() {
            return Err(PipelineError::Cancelled);
        }
        let Some(fb) = fb.transpose()? else { continue };
        let fa = fa.transpose()?;
        let regions: Vec<[i32; 4]> = by_index
            .get(&i)
            .map(|e| e.masks.iter().map(anon_core::MaskEntry::region).collect())
            .unwrap_or_default();
        if scan_leaks {
            scanned += 1;
            let (big, s) = at_width(&fb.image, SCAN_WIDTH)?;
            let mut candidates: Vec<(Rect, f32, &str)> = yunet
                .detect(&big)?
                .into_iter()
                .filter(|d| landmarks_plausible(d.rect, d.landmarks.as_ref()))
                .map(|d| (d.rect.scaled(s, s), d.score, "yunet"))
                .collect();
            let (small, k) = at_width(&fb.image, VERIFIER_WIDTH)?;
            candidates.extend(
                retinaface.detect(&small)?.into_iter().map(|d| (d.rect.scaled(k, k), d.score, "retinaface")),
            );
            for (rect, score, detector) in candidates {
                if !inside_any(rect, &regions) {
                    #[expect(clippy::cast_possible_truncation, reason = "rounding for the report")]
                    let r = [rect.x, rect.y, rect.w, rect.h].map(|v| round(f64::from(v), 1) as f32);
                    #[expect(clippy::cast_possible_truncation, reason = "rounding for the report")]
                    let score = round(f64::from(score), 3) as f32;
                    leaks.push(Leak { i, pts: fb.pts, rect: r, score, detector: detector.to_owned() });
                }
            }
        }
        if let Some(fa) = fa {
            let (ga, mut gb) = (fa.image.to_gray(), fb.image.to_gray());
            restore_regions(&mut gb, &ga, &regions);
            ssims.push(ssim(&ga, &gb));
        }
    }
    let mean = (!ssims.is_empty()).then(|| {
        #[expect(clippy::cast_precision_loss, reason = "few samples")]
        let m = ssims.iter().sum::<f64>() / ssims.len() as f64;
        round(m, 4)
    });
    let min = ssims.iter().copied().reduce(f64::min).map(|m| round(m, 4));
    Ok(VerifyResult {
        leak_candidates: leaks,
        frames_scanned: scanned,
        ssim_unmasked_mean: mean,
        ssim_unmasked_min: min,
        ssim_samples: ssims.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_images_have_ssim_one() {
        let data: Vec<u8> = (0..40 * 30).map(|i| u8::try_from(i % 251).expect("below 251")).collect();
        let img = Gray::from_vec(40, 30, data).expect("valid size");
        assert!((ssim(&img, &img) - 1.0).abs() < 1e-6);
        let inverted =
            Gray::from_vec(40, 30, img.as_bytes().iter().map(|v| 255 - v).collect()).expect("valid size");
        assert!(ssim(&img, &inverted) < 0.5);
    }

    #[test]
    fn leak_test_uses_the_box_centre() {
        let regions = [[10, 10, 50, 50]];
        assert!(inside_any(Rect::new(0.0, 0.0, 40.0, 40.0), &regions));
        assert!(!inside_any(Rect::new(60.0, 60.0, 10.0, 10.0), &regions));
    }

    #[test]
    fn restored_regions_come_from_the_source() {
        let src = Gray::from_vec(4, 4, vec![9; 16]).expect("valid size");
        let mut out = Gray::zeros(4, 4).expect("valid size");
        restore_regions(&mut out, &src, &[[1, 1, 3, 3]]);
        assert_eq!(out.as_bytes().iter().filter(|v| **v == 9).count(), 4);
    }
}
