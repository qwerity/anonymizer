//! YUV 4:2:0 <-> BGR conversion with an explicit colour matrix and range.
//!
//! FFmpeg's swscale converts with BT.601 unless told otherwise, which shifts the colours of HD
//! footage (BT.709). The encoder uses [`bgr_to_yuv420`] so frames go back with the source matrix;
//! decoding stays on swscale (told the matrix), which is faster and matches OpenCV/PyAV bit for bit.

use crate::{Bgr, ImageError};

/// Luma coefficients of a YUV colour matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Matrix {
    /// SD video, and FFmpeg's default for untagged streams.
    #[default]
    Bt601,
    /// HD video.
    Bt709,
    /// UHD / HDR video (non-constant luminance).
    Bt2020,
}

impl Matrix {
    /// `(Kr, Kb)`.
    fn coefficients(self) -> (f32, f32) {
        match self {
            Self::Bt601 => (0.299, 0.114),
            Self::Bt709 => (0.2126, 0.0722),
            Self::Bt2020 => (0.2627, 0.0593),
        }
    }
}

/// How YUV samples map to colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct YuvColour {
    pub matrix: Matrix,
    /// Full (0-255) instead of limited (16-235 luma, 16-240 chroma) range.
    pub full_range: bool,
}

impl YuvColour {
    fn scales(self) -> (f32, f32, f32) {
        if self.full_range { (0.0, 255.0, 255.0) } else { (16.0, 219.0, 224.0) }
    }
}

/// One plane: its bytes and the distance between rows.
pub type Plane<'a> = (&'a [u8], usize);
/// One writable plane: its bytes and the distance between rows.
pub type PlaneMut<'a> = (&'a mut [u8], usize);

/// Fixed-point scale of the conversion coefficients.
const SHIFT: u32 = 16;
const ONE: f32 = (1 << SHIFT) as f32;
const HALF: i32 = 1 << (SHIFT - 1);

fn fixed(v: f32) -> i32 {
    #[expect(clippy::cast_possible_truncation, reason = "coefficients are below 2^15 in fixed point")]
    let out = (v * ONE).round() as i32;
    out
}

fn clamp_u8(v: i32) -> u8 {
    #[expect(clippy::cast_sign_loss, reason = "clamped to 0..=255")]
    let out = (v >> SHIFT).clamp(0, 255) as u8;
    out
}

fn check_planes(width: u32, height: u32, planes: [(usize, usize); 3]) -> Result<(), ImageError> {
    let (w, h) = (width as usize, height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    for ((len, stride), (pw, ph)) in planes.into_iter().zip([(w, h), (cw, ch), (cw, ch)]) {
        let needed = stride * ph.saturating_sub(1) + pw;
        if len < needed || stride < pw {
            return Err(ImageError::Size { got: len, expected: needed, width, height, channels: 1 });
        }
    }
    Ok(())
}

/// Lookup tables for YUV -> BGR: each sample's fixed-point contribution to each channel.
struct ToBgrTables {
    luma: [i32; 256],
    b_u: [i32; 256],
    g_u: [i32; 256],
    g_v: [i32; 256],
    r_v: [i32; 256],
}

impl ToBgrTables {
    fn new(colour: YuvColour) -> Self {
        let (kr, kb) = colour.matrix.coefficients();
        let kg = 1.0 - kr - kb;
        let (offset, y_scale, c_scale) = colour.scales();
        let (r_v, b_u) = (2.0 * (1.0 - kr), 2.0 * (1.0 - kb));
        let (g_u, g_v) = (-b_u * kb / kg, -r_v * kr / kg);
        let table = |f: &dyn Fn(f32) -> f32| {
            std::array::from_fn(|s| fixed(f(f32::from(u8::try_from(s).unwrap_or(u8::MAX)))))
        };
        let chroma = |s: f32| (s - 128.0) * 255.0 / c_scale;
        Self {
            luma: table(&|s| (s - offset) * 255.0 / y_scale),
            b_u: table(&|s| b_u * chroma(s)),
            g_u: table(&|s| g_u * chroma(s)),
            g_v: table(&|s| g_v * chroma(s)),
            r_v: table(&|s| r_v * chroma(s)),
        }
    }
}

/// Converts planar YUV 4:2:0 to packed BGR. Each chroma sample covers a 2 x 2 block (as FFmpeg's
/// unscaled converter does).
///
/// # Errors
/// [`ImageError::Size`] if a plane is too short for `width` x `height` and its stride.
pub fn yuv420_to_bgr(
    width: u32,
    height: u32,
    y: Plane<'_>,
    u: Plane<'_>,
    v: Plane<'_>,
    colour: YuvColour,
) -> Result<Bgr, ImageError> {
    check_planes(width, height, [(y.0.len(), y.1), (u.0.len(), u.1), (v.0.len(), v.1)])?;
    let (w, h) = (width as usize, height as usize);
    let t = ToBgrTables::new(colour);
    let mut out = vec![0_u8; w * h * 3];
    let band = band_rows(h);
    std::thread::scope(|scope| {
        for (i, dst) in out.chunks_mut(band * w * 3).enumerate() {
            let t = &t;
            scope.spawn(move || bgr_band(t, (y, u, v), w, i * band, dst));
        }
    });
    Bgr::from_vec(width, height, out)
}

/// Rows per thread: even, so a band never splits a chroma row, and large enough to pay for a thread.
fn band_rows(height: usize) -> usize {
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get).min(8);
    height.div_ceil(threads).next_multiple_of(2).max(64)
}

/// Converts the rows of `dst` (packed BGR, starting at image row `first`).
fn bgr_band(
    t: &ToBgrTables,
    (y, u, v): (Plane<'_>, Plane<'_>, Plane<'_>),
    w: usize,
    first: usize,
    dst: &mut [u8],
) {
    for (i, dst) in dst.chunks_exact_mut(w * 3).enumerate() {
        let row = first + i;
        let yr = &y.0[row * y.1..row * y.1 + w];
        let (ur, vr) = (&u.0[(row / 2) * u.1..], &v.0[(row / 2) * v.1..]);
        let pixels = dst.as_chunks_mut::<3>().0;
        for (((pair, luma), &us), &vs) in pixels.chunks_mut(2).zip(yr.chunks(2)).zip(ur).zip(vr) {
            let (bu, rv) = (t.b_u[usize::from(us)], t.r_v[usize::from(vs)]);
            let g = t.g_u[usize::from(us)] + t.g_v[usize::from(vs)];
            for (px, &ys) in pair.iter_mut().zip(luma) {
                let l = t.luma[usize::from(ys)] + HALF;
                *px = [clamp_u8(l + bu), clamp_u8(l + g), clamp_u8(l + rv)];
            }
        }
    }
}

/// Fixed-point weights for BGR -> YUV, in B, G, R order.
struct ToYuvWeights {
    y: [i32; 3],
    u: [i32; 3],
    v: [i32; 3],
    offset: i32,
}

impl ToYuvWeights {
    fn new(colour: YuvColour) -> Self {
        let (kr, kb) = colour.matrix.coefficients();
        let kg = 1.0 - kr - kb;
        let (offset, y_scale, c_scale) = colour.scales();
        let (ys, us, vs) =
            (y_scale / 255.0, c_scale / (255.0 * 2.0 * (1.0 - kb)), c_scale / (255.0 * 2.0 * (1.0 - kr)));
        #[expect(clippy::cast_possible_truncation, reason = "the offset is 0 or 16")]
        let offset = offset as i32;
        Self {
            y: [fixed(kb * ys), fixed(kg * ys), fixed(kr * ys)],
            u: [fixed((1.0 - kb) * us), fixed(-kg * us), fixed(-kr * us)],
            v: [fixed(-kb * vs), fixed(-kg * vs), fixed((1.0 - kr) * vs)],
            offset,
        }
    }
}

fn dot(w: [i32; 3], px: [i32; 3]) -> i32 {
    w[0] * px[0] + w[1] * px[1] + w[2] * px[2]
}

/// Converts packed BGR to planar YUV 4:2:0, averaging chroma over each 2 x 2 block.
///
/// # Errors
/// [`ImageError::Size`] if a plane is too short for the image and its stride.
pub fn bgr_to_yuv420(
    img: &Bgr,
    y: PlaneMut<'_>,
    u: PlaneMut<'_>,
    v: PlaneMut<'_>,
    colour: YuvColour,
) -> Result<(), ImageError> {
    check_planes(img.width(), img.height(), [(y.0.len(), y.1), (u.0.len(), u.1), (v.0.len(), v.1)])?;
    let w = img.width() as usize;
    let wt = ToYuvWeights::new(colour);
    let rows: Vec<&[[u8; 3]]> = img.as_bytes().chunks_exact(w * 3).map(|r| r.as_chunks::<3>().0).collect();
    let band = band_rows(rows.len());
    std::thread::scope(|scope| {
        let planes =
            y.0.chunks_mut(band * y.1)
                .zip(u.0.chunks_mut(band / 2 * u.1))
                .zip(v.0.chunks_mut(band / 2 * v.1));
        for (src, ((yb, ub), vb)) in rows.chunks(band).zip(planes) {
            let wt = &wt;
            scope.spawn(move || yuv_band(wt, src, (yb, y.1), (ub, u.1), (vb, v.1)));
        }
    });
    Ok(())
}

/// Converts a band of BGR rows into the matching luma rows and chroma rows.
fn yuv_band(wt: &ToYuvWeights, rows: &[&[[u8; 3]]], y: PlaneMut<'_>, u: PlaneMut<'_>, v: PlaneMut<'_>) {
    let y_bias = (wt.offset << SHIFT) + HALF;
    for (row, src) in rows.iter().enumerate() {
        for (dst, px) in y.0[row * y.1..].iter_mut().zip(src.iter()) {
            *dst = clamp_u8(dot(wt.y, px.map(i32::from)) + y_bias);
        }
    }
    for (crow, pair) in rows.chunks(2).enumerate() {
        let w = pair[0].len();
        let (us, vs) = (&mut u.0[crow * u.1..], &mut v.0[crow * v.1..]);
        for (ccol, (du, dv)) in us.iter_mut().zip(vs.iter_mut()).take(w.div_ceil(2)).enumerate() {
            let (mut sum, mut n) = ([0_i32; 3], 0_i32);
            for src in pair {
                for px in &src[ccol * 2..(ccol * 2 + 2).min(w)] {
                    for (s, &c) in sum.iter_mut().zip(px) {
                        *s += i32::from(c);
                    }
                    n += 1;
                }
            }
            // Always positive: |chroma| stays below 128 in every range.
            let scale = n << SHIFT;
            let bias = 128 * scale + scale / 2;
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the quotient is in 0..=255"
            )]
            let (cu, cv) = (((dot(wt.u, sum) + bias) / scale) as u8, ((dot(wt.v, sum) + bias) / scale) as u8);
            (*du, *dv) = (cu, cv);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITED_709: YuvColour = YuvColour { matrix: Matrix::Bt709, full_range: false };

    #[test]
    fn limited_range_extremes_map_to_black_and_white() {
        let img = yuv420_to_bgr(2, 2, (&[16, 235, 16, 235], 2), (&[128], 1), (&[128], 1), LIMITED_709)
            .expect("valid planes");
        assert_eq!(img.as_bytes(), &[0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255]);
    }

    #[test]
    fn round_trip_keeps_flat_colours_for_every_matrix() {
        for matrix in [Matrix::Bt601, Matrix::Bt709, Matrix::Bt2020] {
            for full_range in [false, true] {
                let colour = YuvColour { matrix, full_range };
                let img = Bgr::from_vec(4, 2, [30, 140, 220].repeat(8)).expect("valid size");
                let (mut y, mut u, mut v) = (vec![0; 8], vec![0; 2], vec![0; 2]);
                bgr_to_yuv420(&img, (&mut y, 4), (&mut u, 2), (&mut v, 2), colour).expect("valid planes");
                let back = yuv420_to_bgr(4, 2, (&y, 4), (&u, 2), (&v, 2), colour).expect("valid planes");
                let worst = back.as_bytes().iter().zip(img.as_bytes()).map(|(a, b)| a.abs_diff(*b)).max();
                assert!(worst <= Some(2), "{colour:?}: {worst:?}");
            }
        }
    }

    #[test]
    fn matrices_differ_on_saturated_colours() {
        let red = |matrix| {
            let colour = YuvColour { matrix, full_range: false };
            yuv420_to_bgr(2, 2, (&[81; 4], 2), (&[90], 1), (&[240], 1), colour)
                .expect("valid planes")
                .as_bytes()[2]
        };
        assert_ne!(red(Matrix::Bt601), red(Matrix::Bt709));
    }

    #[test]
    fn multi_band_round_trip_with_odd_sizes() {
        let (w, h) = (67_usize, 201_usize);
        let block =
            |x: usize, y: usize| u8::try_from((x / 2 * 7 + y / 2 * 13) % 200 + 20).expect("below 256");
        let data: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [block(x, y), 255 - block(x, y), block(y, x)]
            })
            .collect();
        let img = Bgr::from_vec(67, 201, data).expect("valid size");
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let (mut y, mut u, mut v) = (vec![0; w * h], vec![0; cw * ch], vec![0; cw * ch]);
        bgr_to_yuv420(&img, (&mut y, w), (&mut u, cw), (&mut v, cw), LIMITED_709).expect("valid planes");
        let back = yuv420_to_bgr(67, 201, (&y, w), (&u, cw), (&v, cw), LIMITED_709).expect("valid planes");
        let worst = back.as_bytes().iter().zip(img.as_bytes()).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(worst <= Some(3), "{worst:?}");
    }

    #[test]
    fn short_planes_are_rejected() {
        assert!(
            yuv420_to_bgr(4, 4, (&[0; 15], 4), (&[0; 4], 2), (&[0; 4], 2), YuvColour::default()).is_err()
        );
    }
}
