//! Cheap per-frame statistics used by the activity gate.

use crate::Gray;

/// Mean grey level.
#[must_use]
pub fn mean(img: &Gray) -> f32 {
    let sum: u64 = img.as_bytes().iter().map(|&v| u64::from(v)).sum();
    #[expect(clippy::cast_precision_loss, reason = "a mean does not need exact integers")]
    let m = sum as f64 / img.as_bytes().len() as f64;
    #[expect(clippy::cast_possible_truncation, reason = "grey levels fit in f32")]
    let out = m as f32;
    out
}

/// Mean absolute difference between two equally sized images; `None` if their sizes differ.
#[must_use]
pub fn mean_abs_diff(a: &Gray, b: &Gray) -> Option<f32> {
    if (a.width(), a.height()) != (b.width(), b.height()) {
        return None;
    }
    let sum: u64 = a.as_bytes().iter().zip(b.as_bytes()).map(|(&x, &y)| u64::from(x.abs_diff(y))).sum();
    #[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation, reason = "a mean")]
    let m = (sum as f64 / a.as_bytes().len() as f64) as f32;
    Some(m)
}

/// Variance of the 4-neighbour Laplacian (`cv2.Laplacian(ksize=1)`, `BORDER_REFLECT_101`): a
/// sharpness measure that drops for blurred frames.
#[must_use]
pub fn laplacian_variance(img: &Gray) -> f32 {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let px = img.as_bytes();
    let at = |x: isize, y: isize| {
        let r = |i: isize, n: usize| -> usize {
            #[expect(clippy::cast_possible_wrap, reason = "image sizes are far below isize::MAX")]
            let n = n as isize;
            let i = if i < 0 {
                -i
            } else if i >= n {
                2 * n - 2 - i
            } else {
                i
            };
            #[expect(clippy::cast_sign_loss, reason = "clamped into the image")]
            let out = i.clamp(0, n - 1) as usize;
            out
        };
        f64::from(px[r(y, h) * w + r(x, w)])
    };
    let (mut sum, mut sq) = (0.0_f64, 0.0_f64);
    for y in 0..h {
        for x in 0..w {
            #[expect(clippy::cast_possible_wrap, reason = "image sizes are far below isize::MAX")]
            let (xi, yi) = (x as isize, y as isize);
            let v = at(xi - 1, yi) + at(xi + 1, yi) + at(xi, yi - 1) + at(xi, yi + 1) - 4.0 * at(xi, yi);
            sum += v;
            sq += v * v;
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "pixel counts are far below 2^52")]
    let n = (w * h) as f64;
    #[expect(clippy::cast_possible_truncation, reason = "variance fits in f32")]
    let out = (sq / n - (sum / n).powi(2)) as f32;
    out
}

/// A 32-bin grey-level histogram, L2-normalised (`calcHist` + `normalize`).
#[derive(Debug, Clone, PartialEq)]
pub struct GrayHistogram([f32; 32]);

impl GrayHistogram {
    /// Builds the normalised histogram of `img`.
    #[must_use]
    pub fn of(img: &Gray) -> Self {
        let mut bins = [0.0_f32; 32];
        for &v in img.as_bytes() {
            bins[usize::from(v / 8)] += 1.0;
        }
        let norm = bins.iter().map(|b| b * b).sum::<f32>().sqrt();
        if norm > 0.0 {
            bins.iter_mut().for_each(|b| *b /= norm);
        }
        Self(bins)
    }

    /// Pearson correlation with another histogram (`HISTCMP_CORREL`); 1 for identical shapes.
    #[must_use]
    pub fn correlation(&self, other: &Self) -> f32 {
        let (ma, mb) = (self.0.iter().sum::<f32>() / 32.0, other.0.iter().sum::<f32>() / 32.0);
        let (mut num, mut da, mut db) = (0.0_f32, 0.0_f32, 0.0_f32);
        for (a, b) in self.0.iter().zip(&other.0) {
            num += (a - ma) * (b - mb);
            da += (a - ma).powi(2);
            db += (b - mb).powi(2);
        }
        let denom = (da * db).sqrt();
        if denom > f32::EPSILON { num / denom } else { 1.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gray(w: u32, h: u32, data: Vec<u8>) -> Gray {
        Gray::from_vec(w, h, data).expect("valid size")
    }

    #[test]
    fn flat_images_have_zero_laplacian_variance() {
        assert!(laplacian_variance(&gray(5, 4, vec![80; 20])).abs() < 1e-6);
        let stripes: Vec<u8> = (0..20).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect();
        assert!(laplacian_variance(&gray(5, 4, stripes)) > 1000.0);
    }

    #[test]
    fn histogram_correlation_separates_bright_and_dark_frames() {
        let dark = GrayHistogram::of(&gray(4, 4, vec![10; 16]));
        let bright = GrayHistogram::of(&gray(4, 4, vec![240; 16]));
        assert!((dark.correlation(&dark) - 1.0).abs() < 1e-6);
        assert!(dark.correlation(&bright) < 0.6);
    }

    #[test]
    fn mean_abs_diff_requires_equal_sizes() {
        let a = gray(2, 1, vec![0, 10]);
        assert_eq!(mean_abs_diff(&a, &gray(2, 1, vec![4, 4])), Some(5.0));
        assert_eq!(mean_abs_diff(&a, &gray(1, 2, vec![0, 0])), None);
        assert!((mean(&a) - 5.0).abs() < 1e-6);
    }
}
