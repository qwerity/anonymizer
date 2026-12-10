//! Resampling: area averaging for downscaling (`INTER_AREA`) and bilinear (`INTER_LINEAR`).

use crate::{Image, ImageError};

/// Per-axis area weights: for every destination index, the source indices it covers and the share
/// of each.
fn area_weights(src: u32, dst: u32) -> Vec<Vec<(usize, f32)>> {
    let scale = f64::from(src) / f64::from(dst);
    (0..dst)
        .map(|d| {
            let (start, end) = (f64::from(d) * scale, f64::from(d + 1) * scale);
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "start >= 0")]
            let first = start.floor() as usize;
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "end > 0")]
            let last = (end.ceil() as usize).min(src as usize);
            (first..last)
                .filter_map(|s| {
                    #[expect(clippy::cast_precision_loss, reason = "image sizes are far below 2^52")]
                    let (lo, hi) = ((s as f64).max(start), ((s + 1) as f64).min(end));
                    #[expect(clippy::cast_possible_truncation, reason = "weights are in [0, 1]")]
                    let w = ((hi - lo) / scale) as f32;
                    (w > 1e-7).then_some((s, w))
                })
                .collect()
        })
        .collect()
}

/// Per-axis bilinear taps with OpenCV's half-pixel convention and edge clamping.
fn linear_taps(src: u32, dst: u32) -> Vec<[(usize, f32); 2]> {
    let scale = f64::from(src) / f64::from(dst);
    let max = src as usize - 1;
    (0..dst)
        .map(|d| {
            let pos = ((f64::from(d) + 0.5) * scale - 0.5).max(0.0);
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "pos >= 0")]
            let i0 = (pos.floor() as usize).min(max);
            let i1 = (i0 + 1).min(max);
            #[expect(clippy::cast_possible_truncation, reason = "fraction is in [0, 1)")]
            let f = if i0 == max { 0.0 } else { (pos - pos.floor()) as f32 };
            [(i0, 1.0 - f), (i1, f)]
        })
        .collect()
}

fn to_u8(v: f32) -> u8 {
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "clamped to 0..=255")]
    let out = v.round().clamp(0.0, 255.0) as u8;
    out
}

/// Separable resampling with arbitrary per-axis tap lists.
///
/// Each output row is produced by blending its source rows first and resampling that one row
/// horizontally, so no full-size intermediate image is allocated.
fn separable<const C: usize, T: AsRef<[(usize, f32)]>>(
    img: &Image<C>,
    width: u32,
    height: u32,
    xs: &[T],
    ys: &[T],
) -> Result<Image<C>, ImageError> {
    let src_row = img.width as usize * C;
    let mut column = vec![0.0_f32; src_row];
    let mut out = Vec::with_capacity(width as usize * height as usize * C);
    for taps in ys {
        column.fill(0.0);
        for &(sy, w) in taps.as_ref() {
            for (acc, &v) in column.iter_mut().zip(&img.data[sy * src_row..(sy + 1) * src_row]) {
                *acc += f32::from(v) * w;
            }
        }
        for taps in xs {
            let mut px = [0.0_f32; C];
            for &(sx, w) in taps.as_ref() {
                for (p, v) in px.iter_mut().zip(&column[sx * C..sx * C + C]) {
                    *p += v * w;
                }
            }
            out.extend(px.map(to_u8));
        }
    }
    Image::from_vec(width, height, out)
}

/// Exact integer downscale by `fx` x `fy`: each output pixel is the rounded mean of its block.
fn box_average<const C: usize>(img: &Image<C>, fx: u32, fy: u32) -> Result<Image<C>, ImageError> {
    let (sw, dw, dh) = (img.width as usize, (img.width / fx) as usize, (img.height / fy) as usize);
    let (fx, fy) = (fx as usize, fy as usize);
    let count = u32::try_from(fx * fy).unwrap_or(u32::MAX);
    let mut sums = vec![0_u32; dw * C];
    let mut out = Vec::with_capacity(dw * dh * C);
    for dy in 0..dh {
        sums.fill(0);
        for sy in dy * fy..(dy + 1) * fy {
            let row = &img.data[sy * sw * C..(sy + 1) * sw * C];
            for (sum, block) in sums.as_chunks_mut::<C>().0.iter_mut().zip(row.chunks_exact(fx * C)) {
                for px in block.as_chunks::<C>().0 {
                    for (acc, &v) in sum.iter_mut().zip(px) {
                        *acc += u32::from(v);
                    }
                }
            }
        }
        #[expect(clippy::cast_possible_truncation, reason = "a mean of u8 values fits in u8")]
        out.extend(sums.iter().map(|&s| ((s + count / 2) / count) as u8));
    }
    Image::from_vec(img.width / fx as u32, img.height / fy as u32, out)
}

/// Resizes by averaging the source area under each destination pixel (OpenCV `INTER_AREA`).
///
/// For enlargement, area averaging is undefined; like OpenCV this falls back to bilinear.
///
/// # Errors
/// [`ImageError::Empty`] for a zero target size.
pub fn resize_area<const C: usize>(img: &Image<C>, width: u32, height: u32) -> Result<Image<C>, ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::Empty { width, height });
    }
    if width > img.width || height > img.height {
        return resize_bilinear(img, width, height);
    }
    if img.width.is_multiple_of(width) && img.height.is_multiple_of(height) {
        return box_average(img, img.width / width, img.height / height);
    }
    separable(img, width, height, &area_weights(img.width, width), &area_weights(img.height, height))
}

/// Resizes with bilinear interpolation (OpenCV `INTER_LINEAR`, half-pixel centres).
///
/// # Errors
/// [`ImageError::Empty`] for a zero target size.
pub fn resize_bilinear<const C: usize>(
    img: &Image<C>,
    width: u32,
    height: u32,
) -> Result<Image<C>, ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::Empty { width, height });
    }
    separable(img, width, height, &linear_taps(img.width, width), &linear_taps(img.height, height))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Bgr, Gray};

    #[test]
    fn integer_area_downscale_is_a_box_average() {
        let img = Gray::from_vec(4, 2, vec![0, 10, 20, 30, 40, 50, 60, 70]).expect("valid size");
        assert_eq!(resize_area(&img, 2, 1).expect("valid size").as_bytes(), &[25, 45]);
    }

    #[test]
    fn integer_fast_path_matches_the_general_path() {
        let data: Vec<u8> = (0..12 * 6 * 3).map(|i| u8::try_from(i * 37 % 256).expect("below 256")).collect();
        let img = Bgr::from_vec(12, 6, data).expect("valid size");
        let fast = resize_area(&img, 4, 2).expect("valid size");
        let general = separable(&img, 4, 2, &area_weights(12, 4), &area_weights(6, 2)).expect("valid size");
        let worst = fast.as_bytes().iter().zip(general.as_bytes()).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(worst <= Some(1), "{worst:?}");
    }

    #[test]
    fn fractional_area_downscale_weights_partial_pixels() {
        let img = Gray::from_vec(3, 1, vec![0, 90, 180]).expect("valid size");
        // 3 -> 2: each output covers 1.5 source pixels.
        assert_eq!(resize_area(&img, 2, 1).expect("valid size").as_bytes(), &[30, 150]);
    }

    #[test]
    fn bilinear_keeps_constant_images_constant_and_preserves_channels() {
        let img = Bgr::from_vec(2, 2, [10, 20, 30].repeat(4)).expect("valid size");
        let up = resize_bilinear(&img, 5, 3).expect("valid size");
        assert!(up.as_bytes().as_chunks::<3>().0.iter().all(|p| *p == [10, 20, 30]));
    }

    #[test]
    fn bilinear_upscale_interpolates_between_neighbours() {
        let img = Gray::from_vec(2, 1, vec![0, 100]).expect("valid size");
        assert_eq!(resize_bilinear(&img, 4, 1).expect("valid size").as_bytes(), &[0, 25, 75, 100]);
    }
}
