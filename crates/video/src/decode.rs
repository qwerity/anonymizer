//! Decoding to packed BGR frames that keep their source presentation timestamps.

use std::path::{Path, PathBuf};

use anon_imgproc::Bgr;
use ffmpeg_next::{codec, decoder, format, frame, media};

use crate::colour::{Colour, ToBgr};
use crate::{Ratio, VideoError, ff_error, init};

/// One decoded frame.
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    /// Presentation timestamp in the stream time base.
    pub pts: i64,
    /// Pixels in BGR order.
    pub image: Bgr,
}

/// Iterates over the frames of the best video stream in presentation order.
pub struct Decoder {
    path: PathBuf,
    input: format::context::Input,
    decoder: decoder::Video,
    to_bgr: ToBgr,
    index: usize,
    time_base: Ratio,
    rate: Ratio,
    finished_input: bool,
    flushed: bool,
    /// Timestamp of the last frame returned, so [`Decoder::frame_at`] can decode forward instead of seeking.
    last_pts: Option<i64>,
}

impl Decoder {
    /// Opens `path` for decoding.
    ///
    /// # Errors
    /// [`VideoError::Ffmpeg`] if the file or its decoder cannot be opened, [`VideoError::NoVideo`]
    /// without a video stream.
    pub fn open(path: &Path) -> Result<Self, VideoError> {
        init();
        let input = format::input(path).map_err(ff_error("cannot open", path))?;
        let stream = input
            .streams()
            .best(media::Type::Video)
            .ok_or_else(|| VideoError::NoVideo { path: path.to_owned() })?;
        let (index, time_base, rate) =
            (stream.index(), stream.time_base().into(), stream.avg_frame_rate().into());
        let mut ctx = codec::context::Context::from_parameters(stream.parameters())
            .map_err(ff_error("cannot decode", path))?;
        ctx.set_threading(codec::threading::Config::kind(codec::threading::Type::Frame));
        let decoder = ctx.decoder().video().map_err(ff_error("cannot decode", path))?;
        Ok(Self {
            path: path.to_owned(),
            input,
            decoder,
            to_bgr: ToBgr::default(),
            index,
            time_base,
            rate,
            finished_input: false,
            flushed: false,
            last_pts: None,
        })
    }

    /// Frame size in pixels.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.decoder.width(), self.decoder.height())
    }

    /// Time base of the timestamps this decoder returns.
    #[must_use]
    pub fn time_base(&self) -> Ratio {
        self.time_base
    }

    /// Colour tags of the stream, to give the encoder of the output.
    #[must_use]
    pub fn colour(&self) -> Colour {
        Colour::of_decoder(&self.decoder)
    }

    /// Average frame rate of the stream.
    #[must_use]
    pub fn frame_rate(&self) -> Ratio {
        self.rate
    }

    fn convert(&mut self, (pts, decoded): (i64, frame::Video)) -> Result<DecodedFrame, VideoError> {
        Ok(DecodedFrame { pts, image: self.to_bgr.convert(&decoded, &self.path)? })
    }

    /// Decodes the next frame without converting it to BGR and returns its timestamp; `None` at the
    /// end. For frames that are passed over (sampling, seeking), where the conversion is most of
    /// the cost.
    pub fn skip_frame(&mut self) -> Option<Result<i64, VideoError>> {
        self.next_decoded().map(|r| r.map(|(pts, _)| pts))
    }

    /// Returns the first frame at or after `pts`. Close targets ahead of the last frame are reached by
    /// decoding forward; anything else seeks to the keyframe before `pts` first.
    ///
    /// # Errors
    /// [`VideoError::Ffmpeg`] if seeking or decoding fails.
    pub fn frame_at(&mut self, pts: i64) -> Result<Option<DecodedFrame>, VideoError> {
        let ticks_per_second =
            if self.time_base.num > 0 { i64::from(self.time_base.den / self.time_base.num) } else { 1 };
        let close = self.last_pts.is_some_and(|last| last < pts && pts - last <= 2 * ticks_per_second);
        if !close {
            self.seek_before(pts)?;
        }
        // Right after a seek the first frame should not be past the target; if the demuxer landed late,
        // start over from the beginning (once).
        let mut check_landing = !close;
        loop {
            let Some(frame) = self.next_decoded().transpose()? else { return Ok(None) };
            if std::mem::take(&mut check_landing) && frame.0 > pts {
                self.seek_before(i64::MIN)?;
                continue;
            }
            if frame.0 >= pts {
                return self.convert(frame).map(Some);
            }
        }
    }

    fn seek_before(&mut self, pts: i64) -> Result<(), VideoError> {
        let micros = if pts == i64::MIN {
            i64::MIN
        } else {
            let scaled = i128::from(pts) * i128::from(self.time_base.num) * 1_000_000
                / i128::from(self.time_base.den.max(1));
            i64::try_from(scaled).unwrap_or(i64::MAX)
        };
        self.input.seek(micros, ..micros).map_err(ff_error("cannot seek in", &self.path))?;
        self.decoder.flush();
        (self.finished_input, self.flushed, self.last_pts) = (false, false, None);
        Ok(())
    }

    fn receive(&mut self) -> Option<Result<(i64, frame::Video), VideoError>> {
        let mut decoded = frame::Video::empty();
        self.decoder.receive_frame(&mut decoded).ok()?;
        let pts = decoded.pts().or(decoded.timestamp());
        Some(pts.map(|pts| (pts, decoded)).ok_or_else(|| VideoError::NoTimestamp { path: self.path.clone() }))
    }

    /// The next decoded frame with its timestamp, before conversion.
    fn next_decoded(&mut self) -> Option<Result<(i64, frame::Video), VideoError>> {
        loop {
            if let Some(frame) = self.receive() {
                if let Ok((pts, _)) = &frame {
                    self.last_pts = Some(*pts);
                }
                return Some(frame);
            }
            if self.flushed {
                return None;
            }
            if self.finished_input {
                self.flushed = true;
                if let Err(error) = self.decoder.send_eof() {
                    return Some(Err(ff_error("cannot finish decoding", &self.path)(error)));
                }
                continue;
            }
            match self.input.packets().find(|(s, _)| s.index() == self.index) {
                Some((_, packet)) => {
                    if let Err(error) = self.decoder.send_packet(&packet) {
                        return Some(Err(ff_error("cannot decode", &self.path)(error)));
                    }
                }
                None => self.finished_input = true,
            }
        }
    }
}

impl Iterator for Decoder {
    type Item = Result<DecodedFrame, VideoError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_decoded().map(|frame| frame.and_then(|frame| self.convert(frame)))
    }
}
