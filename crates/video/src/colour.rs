//! Colour handling between FFmpeg frames and BGR images.
//!
//! swscale converts with BT.601 unless told otherwise, which shifts the colours of BT.709 (HD)
//! footage on the way in and again on the way out. Here the matrix and range come from the
//! stream's tags, and encoded frames carry the source tags so players decode them the same way.

use std::path::Path;

use anon_imgproc::{Bgr, Matrix, YuvColour, bgr_to_yuv420};
use ffmpeg_next::software::scaling;
use ffmpeg_next::util::color;
use ffmpeg_next::util::format::Pixel;
use ffmpeg_next::{encoder, frame};

use crate::{VideoError, ff_error};

/// The colour tags of a video stream, copied from the source to the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Colour {
    space: color::Space,
    range: color::Range,
    primaries: color::Primaries,
    transfer: color::TransferCharacteristic,
}

impl Default for Colour {
    /// Untagged, which FFmpeg reads as BT.601 limited range.
    fn default() -> Self {
        Self {
            space: color::Space::Unspecified,
            range: color::Range::Unspecified,
            primaries: color::Primaries::Unspecified,
            transfer: color::TransferCharacteristic::Unspecified,
        }
    }
}

impl Colour {
    pub(crate) fn of_frame(f: &frame::Video) -> Self {
        Self {
            space: f.color_space(),
            range: f.color_range(),
            primaries: f.color_primaries(),
            transfer: f.color_transfer_characteristic(),
        }
    }

    pub(crate) fn of_decoder(d: &ffmpeg_next::decoder::Video) -> Self {
        Self {
            space: d.color_space(),
            range: d.color_range(),
            primaries: d.color_primaries(),
            transfer: d.color_transfer_characteristic(),
        }
    }

    /// Whether the stream says which matrix it uses.
    #[must_use]
    pub fn is_tagged(&self) -> bool {
        self.space != color::Space::Unspecified
    }

    /// The conversion these tags call for; a full-range pixel format overrides an untagged range.
    #[must_use]
    pub fn yuv(&self, format: Pixel) -> YuvColour {
        let matrix = match self.space {
            color::Space::BT709 => Matrix::Bt709,
            color::Space::BT2020NCL | color::Space::BT2020CL => Matrix::Bt2020,
            _ => Matrix::Bt601,
        };
        let full_range = self.range == color::Range::JPEG
            || (self.range == color::Range::Unspecified && format == Pixel::YUVJ420P);
        YuvColour { matrix, full_range }
    }

    /// Tags an encoder so the output stream declares the same colours as the source.
    pub(crate) fn tag_encoder(&self, ctx: &mut encoder::video::Video) {
        ctx.set_colorspace(self.space);
        ctx.set_color_range(self.range);
        ctx.set_color_primaries(self.primaries);
        ctx.set_color_transfer_characteristic(self.transfer);
    }

    fn tag_frame(&self, f: &mut frame::Video) {
        f.set_color_space(self.space);
        f.set_color_range(self.range);
        f.set_color_primaries(self.primaries);
        f.set_color_transfer_characteristic(self.transfer);
    }
}

/// Converts decoded frames to BGR with swscale, told the matrix and range of the stream.
///
/// swscale is kept for decoding (rather than [`anon_imgproc::yuv420_to_bgr`]) because its rounding is what
/// PyAV and OpenCV produce, so detections match theirs exactly.
#[derive(Default)]
pub(crate) struct ToBgr {
    scaler: Option<scaling::Context>,
}

impl ToBgr {
    pub(crate) fn convert(&mut self, decoded: &frame::Video, path: &Path) -> Result<Bgr, VideoError> {
        let scaler = match &mut self.scaler {
            Some(s) => s,
            empty => {
                let (w, h, format) = (decoded.width(), decoded.height(), decoded.format());
                let mut s = scaling::Context::get(format, w, h, Pixel::BGR24, w, h, scaling::Flags::BILINEAR)
                    .map_err(ff_error("cannot convert frames of", path))?;
                let yuv = Colour::of_frame(decoded).yuv(format);
                if yuv != YuvColour::default() && yuv != Colour::default().yuv(format) {
                    set_source_colour(&mut s, yuv).map_err(ff_error("cannot convert frames of", path))?;
                }
                empty.insert(s)
            }
        };
        let mut bgr = frame::Video::empty();
        scaler.run(decoded, &mut bgr).map_err(ff_error("cannot convert frames of", path))?;
        packed_bgr(&bgr)
    }
}

/// Points swscale at the source matrix and range, as PyAV's `reformat` does; output stays full-range RGB.
#[expect(unsafe_code, reason = "ffmpeg-next has no safe wrapper for sws_setColorspaceDetails")]
fn set_source_colour(ctx: &mut scaling::Context, yuv: YuvColour) -> Result<(), ffmpeg_next::Error> {
    use ffmpeg_next::ffi;
    let space = match yuv.matrix {
        Matrix::Bt601 => ffi::SWS_CS_ITU601,
        Matrix::Bt709 => ffi::SWS_CS_ITU709,
        Matrix::Bt2020 => ffi::SWS_CS_BT2020,
    };
    let (mut inv_table, mut table) = (std::ptr::null_mut(), std::ptr::null_mut());
    let (mut src_range, mut dst_range, mut brightness, mut contrast, mut saturation) = (0, 0, 0, 0, 0);
    // SAFETY: `ctx` owns a valid, initialised SwsContext for the duration of both calls; every
    // out-pointer refers to a live local; `sws_getCoefficients` returns a pointer to a static table
    // (falling back to the default one for unknown values), and swscale copies the tables it is given.
    let ret = unsafe {
        let raw = ctx.as_mut_ptr();
        let got = ffi::sws_getColorspaceDetails(
            raw,
            &raw mut inv_table,
            &raw mut src_range,
            &raw mut table,
            &raw mut dst_range,
            &raw mut brightness,
            &raw mut contrast,
            &raw mut saturation,
        );
        if got < 0 {
            got
        } else {
            ffi::sws_setColorspaceDetails(
                raw,
                ffi::sws_getCoefficients(space),
                i32::from(yuv.full_range),
                table,
                dst_range,
                brightness,
                contrast,
                saturation,
            )
        }
    };
    if ret < 0 { Err(ffmpeg_next::Error::from(ret)) } else { Ok(()) }
}

/// Copies a BGR24 frame into a packed buffer, dropping FFmpeg's row padding.
fn packed_bgr(bgr: &frame::Video) -> Result<Bgr, VideoError> {
    let (w, h) = (bgr.width() as usize, bgr.height() as usize);
    let (stride, plane) = (bgr.stride(0), bgr.data(0));
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        data.extend_from_slice(&plane[y * stride..y * stride + w * 3]);
    }
    Ok(Bgr::from_vec(bgr.width(), bgr.height(), data)?)
}

/// Converts a BGR image to a tagged `YUV420P` frame.
pub(crate) fn bgr_to_frame(image: &Bgr, colour: &Colour) -> Result<frame::Video, VideoError> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let (mut y, mut u, mut v) = (vec![0_u8; w * h], vec![0_u8; cw * ch], vec![0_u8; cw * ch]);
    bgr_to_yuv420(image, (&mut y, w), (&mut u, cw), (&mut v, cw), colour.yuv(Pixel::YUV420P))?;
    let mut f = frame::Video::new(Pixel::YUV420P, image.width(), image.height());
    for (i, (src, width)) in [(&y, w), (&u, cw), (&v, cw)].into_iter().enumerate() {
        let stride = f.stride(i);
        let dst = f.data_mut(i);
        for (row, line) in src.chunks_exact(width).enumerate() {
            dst[row * stride..row * stride + width].copy_from_slice(line);
        }
    }
    colour.tag_frame(&mut f);
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untagged_defaults_to_limited_bt601() {
        let yuv = Colour::default().yuv(Pixel::YUV420P);
        assert_eq!(yuv, YuvColour { matrix: Matrix::Bt601, full_range: false });
        assert!(Colour::default().yuv(Pixel::YUVJ420P).full_range);
    }

    #[test]
    fn tagged_frames_round_trip_through_bgr() {
        let colour = Colour {
            space: color::Space::BT709,
            range: color::Range::MPEG,
            primaries: color::Primaries::BT709,
            transfer: color::TransferCharacteristic::BT709,
        };
        let img = Bgr::from_vec(6, 4, [20, 120, 230].repeat(24)).expect("valid size");
        let f = bgr_to_frame(&img, &colour).expect("converts");
        assert_eq!(Colour::of_frame(&f), colour);
        let back = ToBgr::default().convert(&f, Path::new("test")).expect("converts");
        let worst = back.as_bytes().iter().zip(img.as_bytes()).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(worst <= Some(2), "{worst:?}");
    }
}
