//! Irreversible face obscuring: each region's ellipse is replaced by a 3 x 3 colour field, so no
//! facial detail survives, and the edge is feathered so the patch does not draw the eye.

use anon_imgproc::{Bgr, ImageError, erode_rect, fill_ellipse, gaussian_blur, resize_area, resize_bilinear};

/// Obscures every `[x0, y0, x1, y1]` region of `image` in place. Regions are clipped to the image;
/// those narrower or shorter than 2 px are skipped.
///
/// # Errors
/// Only if an internal resize gets an empty size, which the clipping rules out.
pub fn obscure(image: &mut Bgr, regions: &[[i32; 4]]) -> Result<(), ImageError> {
    for &[x0, y0, x1, y1] in regions {
        let clip = |v: i32, max: u32| u32::try_from(v.max(0)).unwrap_or(0).min(max);
        let (x0, y0) = (clip(x0, image.width()), clip(y0, image.height()));
        let (x1, y1) = (clip(x1, image.width()), clip(y1, image.height()));
        if x1 < x0 + 2 || y1 < y0 + 2 {
            continue;
        }
        let Some(roi) = image.crop(x0, y0, x1, y1) else { continue };
        let patch = obscure_patch(&roi)?;
        image.paste(&patch, x0, y0);
    }
    Ok(())
}

/// The obscured version of one region.
fn obscure_patch(roi: &Bgr) -> Result<Bgr, ImageError> {
    let (rw, rh) = (roi.width(), roi.height());
    let fill = resize_bilinear(&resize_area(roi, 3, 3)?, rw, rh)?;
    let (w, h) = (rw as usize, rh as usize);
    #[expect(clippy::cast_precision_loss, reason = "region sizes are far below 2^24")]
    let ellipse = fill_ellipse(
        w,
        h,
        (w / 2) as f32,
        (h / 2) as f32,
        (w / 2).saturating_sub(1).max(1) as f32,
        (h / 2).saturating_sub(1).max(1) as f32,
    );
    let k = ((w.min(h) / 8) | 1).max(3);
    let blurred = gaussian_blur(&ellipse, w, h, k, 0.0);
    let core = erode_rect(&ellipse, w, h, k);
    let mut out = roi.clone();
    for (i, (px, fill_px)) in out.as_bytes_mut().iter_mut().zip(fill.as_bytes()).enumerate() {
        let m = blurred[i / 3].max(core[i / 3]);
        // Truncation, not rounding, matches the reference's `astype(uint8)`.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a blend of two u8 values"
        )]
        let v = (f32::from(*px) * (1.0 - m) + f32::from(*fill_px) * m) as u8;
        *px = v;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checker(w: u32, h: u32) -> Bgr {
        let data = (0..w * h)
            .flat_map(|i| if (i % w / 4 + i / w / 4).is_multiple_of(2) { [255; 3] } else { [0; 3] })
            .collect();
        Bgr::from_vec(w, h, data).expect("valid size")
    }

    #[test]
    fn centre_becomes_flat_and_outside_is_untouched() {
        let mut img = checker(64, 64);
        let original = img.clone();
        obscure(&mut img, &[[16, 16, 48, 48]]).expect("valid regions");
        let at = |im: &Bgr, x: usize, y: usize| im.as_bytes()[(y * 64 + x) * 3];
        let centre: Vec<u8> =
            (28..36).flat_map(|y| (28..36).map(move |x| (x, y))).map(|(x, y)| at(&img, x, y)).collect();
        let spread = centre.iter().max().copied().unwrap_or(0) - centre.iter().min().copied().unwrap_or(0);
        assert!(spread < 40, "centre still textured: {centre:?}");
        assert_eq!(at(&img, 5, 5), at(&original, 5, 5));
        assert_eq!(at(&img, 60, 60), at(&original, 60, 60));
    }

    #[test]
    fn degenerate_and_out_of_frame_regions_are_safe() {
        let mut img = checker(16, 16);
        let original = img.clone();
        obscure(&mut img, &[[5, 5, 6, 30], [-10, -10, -2, -2], [20, 20, 40, 40]]).expect("valid regions");
        assert_eq!(img, original);
        obscure(&mut img, &[[-5, -5, 10, 10]]).expect("clipped region");
        assert_ne!(img, original);
    }
}
