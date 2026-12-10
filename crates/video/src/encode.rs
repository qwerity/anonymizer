//! H.264 encoding that writes every frame at its source timestamp (works for variable frame rate).

use std::path::{Path, PathBuf};

use anon_imgproc::Bgr;
use ffmpeg_next::util::format::Pixel;
use ffmpeg_next::{Dictionary, Packet, Rational, codec, encoder, format};

use crate::colour::{Colour, bgr_to_frame};
use crate::{Ratio, VideoError, ff_error, init};

/// Output settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderSettings {
    /// `libx264` (CPU), `h264_videotoolbox` (Apple) or `h264_nvenc` (NVIDIA).
    pub codec: String,
    /// libx264 quality; hardware encoders use a fixed 20 Mbit/s instead.
    pub crf: u32,
    /// Container tags to write; the caller chooses an allow-list.
    pub metadata: Vec<(String, String)>,
    /// Colour tags of the source ([`crate::Decoder::colour`]); frames are converted and tagged with them.
    pub colour: Colour,
}

/// Writes BGR frames to an `.mp4` (or any container FFmpeg infers from the extension).
pub struct Encoder {
    path: PathBuf,
    output: format::context::Output,
    encoder: encoder::Video,
    colour: Colour,
    time_base: Rational,
    stream_time_base: Rational,
    size: (u32, u32),
    /// Nominal frame duration in `time_base` units, given to packets that come without one so
    /// the MP4 edit list does not cut off the last frame.
    frame_ticks: i64,
}

impl Encoder {
    /// Creates `path` for frames of `width` x `height` whose timestamps are in `time_base`.
    ///
    /// # Errors
    /// [`VideoError::EncoderMissing`] if the codec is not built in, [`VideoError::Ffmpeg`] if the
    /// file or encoder cannot be set up.
    pub fn create(
        path: &Path,
        (width, height): (u32, u32),
        time_base: Ratio,
        frame_rate: Ratio,
        settings: &EncoderSettings,
    ) -> Result<Self, VideoError> {
        init();
        let err = |action| ff_error(action, path);
        let mut output = format::output(path).map_err(err("cannot create"))?;
        let codec = encoder::find_by_name(&settings.codec)
            .ok_or_else(|| VideoError::EncoderMissing(settings.codec.clone()))?;
        let global_header = output.format().flags().contains(format::Flags::GLOBAL_HEADER);
        let mut ctx = codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()
            .map_err(err("cannot set up encoder for"))?;
        ctx.set_width(width);
        ctx.set_height(height);
        ctx.set_format(Pixel::YUV420P);
        ctx.set_time_base(Rational::from(time_base));
        if frame_rate.num > 0 && frame_rate.den > 0 {
            ctx.set_frame_rate(Some(Rational::from(frame_rate)));
        }
        settings.colour.tag_encoder(&mut ctx);
        if global_header {
            ctx.set_flags(codec::Flags::GLOBAL_HEADER);
        }
        let mut options = Dictionary::new();
        if settings.codec == "libx264" {
            options.set("crf", &settings.crf.to_string());
            options.set("preset", "fast");
        } else {
            ctx.set_bit_rate(20_000_000);
        }
        let encoder = ctx.open_with(options).map_err(err("cannot open encoder for"))?;
        let mut stream = output.add_stream(codec).map_err(err("cannot add a stream to"))?;
        stream.set_parameters(&encoder);
        stream.set_time_base(Rational::from(time_base));
        let mut dict = Dictionary::new();
        for (k, v) in &settings.metadata {
            dict.set(k, v);
        }
        output.set_metadata(dict);
        output.write_header().map_err(err("cannot write the header of"))?;
        let stream_time_base = output.stream(0).map_or(Rational::from(time_base), |s| s.time_base());
        Ok(Self {
            path: path.to_owned(),
            output,
            encoder,
            colour: settings.colour,
            time_base: Rational::from(time_base),
            stream_time_base,
            size: (width, height),
            frame_ticks: nominal_ticks(time_base, frame_rate),
        })
    }

    /// Encodes one frame at timestamp `pts` (in the time base given to [`Encoder::create`]).
    ///
    /// # Errors
    /// [`VideoError::FrameSize`] for a frame of the wrong size, [`VideoError::Ffmpeg`] on encoder failure.
    pub fn write(&mut self, pts: i64, image: &Bgr) -> Result<(), VideoError> {
        let got = (image.width(), image.height());
        if got != self.size {
            return Err(VideoError::FrameSize { got, expected: self.size });
        }
        let mut yuv = bgr_to_frame(image, &self.colour)?;
        yuv.set_pts(Some(pts));
        self.encoder.send_frame(&yuv).map_err(ff_error("cannot encode a frame for", &self.path))?;
        self.drain()
    }

    fn drain(&mut self) -> Result<(), VideoError> {
        let mut packet = Packet::empty();
        while self.encoder.receive_packet(&mut packet).is_ok() {
            packet.set_stream(0);
            if packet.duration() <= 0 {
                packet.set_duration(self.frame_ticks);
            }
            packet.rescale_ts(self.time_base, self.stream_time_base);
            packet.write_interleaved(&mut self.output).map_err(ff_error("cannot write", &self.path))?;
        }
        Ok(())
    }

    /// Flushes the encoder and finalises the file.
    ///
    /// # Errors
    /// [`VideoError::Ffmpeg`] if flushing or writing the trailer fails.
    pub fn finish(mut self) -> Result<(), VideoError> {
        self.encoder.send_eof().map_err(ff_error("cannot flush the encoder for", &self.path))?;
        self.drain()?;
        self.output.write_trailer().map_err(ff_error("cannot finish", &self.path))
    }
}

/// One frame at `frame_rate` in `time_base` ticks, at least one tick.
fn nominal_ticks(time_base: Ratio, frame_rate: Ratio) -> i64 {
    let ticks_per_frame = (time_base.as_f64() * frame_rate.as_f64()).recip();
    #[expect(clippy::cast_possible_truncation, reason = "a frame lasts far fewer than 2^63 ticks")]
    let ticks = if ticks_per_frame.is_finite() { ticks_per_frame.round() as i64 } else { 1 };
    ticks.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nominal_ticks_handles_missing_rates() {
        assert_eq!(nominal_ticks(Ratio { num: 1, den: 1000 }, Ratio { num: 30, den: 1 }), 33);
        assert_eq!(nominal_ticks(Ratio { num: 1, den: 90000 }, Ratio { num: 0, den: 1 }), 1);
    }
}
