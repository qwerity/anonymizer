//! Float-plane filters: Gaussian blur, rectangular erosion and filled ellipses.

/// OpenCV's fixed kernels for small odd sizes when no sigma is given (`getGaussianKernel`).
const SMALL_KERNELS: [&[f32]; 4] = [
    &[1.0],
    &[0.25, 0.5, 0.25],
    &[0.0625, 0.25, 0.375, 0.25, 0.0625],
    &[0.031_25, 0.109_375, 0.218_75, 0.281_25, 0.218_75, 0.109_375, 0.031_25],
];

/// OpenCV's Gaussian kernel for size `k`; `sigma <= 0` derives sigma from `k` as OpenCV does,
/// including its fixed tables for sizes up to 7.
#[must_use]
pub fn gaussian_kernel(k: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.0 && k % 2 == 1 && k <= 7 {
        return SMALL_KERNELS[k / 2].to_vec();
    }
    #[expect(clippy::cast_precision_loss, reason = "kernel sizes are tiny")]
    let sigma = if sigma > 0.0 { sigma } else { 0.3 * ((k as f64 - 1.0) * 0.5 - 1.0) + 0.8 };
    #[expect(clippy::cast_precision_loss, reason = "kernel sizes are tiny")]
    let half = (k as f64 - 1.0) / 2.0;
    #[expect(clippy::cast_precision_loss, reason = "kernel sizes are tiny")]
    let raw: Vec<f64> =
        (0..k).map(|i| (-((i as f64 - half).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f64 = raw.iter().sum();
    #[expect(clippy::cast_possible_truncation, reason = "weights are in [0, 1]")]
    raw.iter().map(|v| (v / sum) as f32).collect()
}

/// Index with `BORDER_REFLECT_101` (`gfedcb|abcdefgh|gfedcba`), OpenCV's default border.
fn reflect101(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    #[expect(clippy::cast_possible_wrap, reason = "image sizes are far below isize::MAX")]
    let n = n as isize;
    let period = 2 * (n - 1);
    let mut i = i.rem_euclid(period);
    if i >= n {
        i = period - i;
    }
    #[expect(clippy::cast_sign_loss, reason = "i is in [0, n) here")]
    let out = i as usize;
    out
}

/// Blurs a `width` x `height` float plane with a separable Gaussian of odd size `k`
/// (`BORDER_REFLECT_101`).
#[must_use]
pub fn gaussian_blur(plane: &[f32], width: usize, height: usize, k: usize, sigma: f64) -> Vec<f32> {
    let kernel = gaussian_kernel(k, sigma);
    let half = k / 2;
    // Horizontal pass over a reflected copy of each row, so the inner loop has no index logic.
    let mut tmp = vec![0.0_f32; plane.len()];
    let mut row_buf = vec![0.0_f32; width + 2 * half];
    for (src, dst) in plane.chunks_exact(width).zip(tmp.chunks_exact_mut(width)) {
        for (j, v) in row_buf.iter_mut().enumerate() {
            #[expect(clippy::cast_possible_wrap, reason = "image sizes are far below isize::MAX")]
            let i = j as isize - half as isize;
            *v = src[reflect101(i, width)];
        }
        for (x, out) in dst.iter_mut().enumerate() {
            *out = row_buf[x..x + k].iter().zip(&kernel).map(|(a, w)| a * w).sum();
        }
    }
    // Vertical pass: accumulate whole rows, which keeps memory access sequential.
    let mut out = vec![0.0_f32; plane.len()];
    for (y, dst) in out.chunks_exact_mut(width).enumerate() {
        for (j, w) in kernel.iter().enumerate() {
            #[expect(clippy::cast_possible_wrap, reason = "image sizes are far below isize::MAX")]
            let sy = reflect101(y as isize + j as isize - half as isize, height);
            for (o, v) in dst.iter_mut().zip(&tmp[sy * width..(sy + 1) * width]) {
                *o += w * v;
            }
        }
    }
    out
}

/// Erodes a float plane with a `k` x `k` rectangle; pixels outside the plane are ignored, as with
/// OpenCV's default erosion border.
#[must_use]
pub fn erode_rect(plane: &[f32], width: usize, height: usize, k: usize) -> Vec<f32> {
    let half = k / 2;
    let mut tmp = vec![0.0_f32; plane.len()];
    let mut row_buf = vec![f32::INFINITY; width + 2 * half];
    for (src, dst) in plane.chunks_exact(width).zip(tmp.chunks_exact_mut(width)) {
        row_buf[half..half + width].copy_from_slice(src);
        for (x, out) in dst.iter_mut().enumerate() {
            *out = row_buf[x..x + 2 * half + 1].iter().copied().fold(f32::INFINITY, f32::min);
        }
    }
    let mut out = vec![f32::INFINITY; plane.len()];
    for (y, dst) in out.chunks_exact_mut(width).enumerate() {
        for sy in y.saturating_sub(half)..(y + half + 1).min(height) {
            for (o, v) in dst.iter_mut().zip(&tmp[sy * width..(sy + 1) * width]) {
                *o = o.min(*v);
            }
        }
    }
    out
}

/// A `width` x `height` plane that is 1 inside the filled ellipse with centre `(cx, cy)` and
/// semi-axes `(ax, ay)`, and 0 elsewhere.
#[must_use]
pub fn fill_ellipse(width: usize, height: usize, cx: f32, cy: f32, ax: f32, ay: f32) -> Vec<f32> {
    let (ax, ay) = (ax.max(0.5), ay.max(0.5));
    let mut plane = vec![0.0_f32; width * height];
    for y in 0..height {
        #[expect(clippy::cast_precision_loss, reason = "image sizes are far below 2^24")]
        let dy = (y as f32 - cy) / ay;
        for x in 0..width {
            #[expect(clippy::cast_precision_loss, reason = "image sizes are far below 2^24")]
            let dx = (x as f32 - cx) / ax;
            if dx * dx + dy * dy <= 1.0 {
                plane[y * width + x] = 1.0;
            }
        }
    }
    plane
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_matches_opencv_for_size_five() {
        let k = gaussian_kernel(5, 0.0);
        let expected = [0.0625, 0.25, 0.375, 0.25, 0.0625];
        assert!(k.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6), "{k:?}");
    }

    #[test]
    fn reflect101_mirrors_without_repeating_the_edge() {
        let idx: Vec<usize> = (-3..7).map(|i| reflect101(i, 4)).collect();
        assert_eq!(idx, vec![3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
    }

    #[test]
    fn blur_preserves_constant_planes() {
        let out = gaussian_blur(&[7.0; 30], 6, 5, 11, 1.5);
        assert!(out.iter().all(|v| (v - 7.0).abs() < 1e-4));
    }

    #[test]
    fn erosion_shrinks_a_square_and_ignores_the_border() {
        let mut plane = vec![0.0_f32; 49];
        for y in 1..6 {
            for x in 1..6 {
                plane[y * 7 + x] = 1.0;
            }
        }
        let out = erode_rect(&plane, 7, 7, 3);
        assert_eq!(out.iter().filter(|v| **v > 0.5).count(), 9);
        assert_eq!(erode_rect(&[1.0; 9], 3, 3, 3), vec![1.0; 9]);
    }

    #[test]
    fn ellipse_covers_about_pi_a_b() {
        let plane = fill_ellipse(101, 61, 50.0, 30.0, 40.0, 20.0);
        let area: f32 = plane.iter().sum();
        assert!((area - std::f32::consts::PI * 800.0).abs() < 40.0, "{area}");
    }
}
