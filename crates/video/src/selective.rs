//! GOP-selective rendering: source GOPs without masks are stream-copied; only masked GOPs are
//! decoded and re-encoded.
//!
//! Copied packets are the source bytes, so the output keeps the source codec. Only VP9 is
//! supported: its keyframes carry their own headers and can be spliced next to freshly encoded
//! ones. H.264 and HEVC need matching parameter sets and are not implemented. Copied packets also
//! keep any in-stream metadata, which the container allow-list does not strip.

use std::path::Path;

use anon_imgproc::Bgr;
use ffmpeg_next::util::format::Pixel;
use ffmpeg_next::{Dictionary, Packet, Rational, codec, decoder, encoder, format, frame, media};
use serde::Serialize;

use crate::colour::{Colour, ToBgr, bgr_to_frame};
use crate::{VideoError, ff_error, init};

const VP9_OPTIONS: [(&str, &str); 5] =
    [("crf", "30"), ("b", "0"), ("deadline", "good"), ("cpu-used", "5"), ("row-mt", "1")];

/// Counters for one selective render.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct SelectiveStats {
    pub gops: usize,
    pub copied_gops: usize,
    pub copied_frames: usize,
    pub encoded_frames: usize,
    /// Fresh encoders started, one per run of consecutive masked GOPs.
    pub encoder_runs: usize,
}

/// Shared state of one render.
struct Render<'a> {
    path: &'a Path,
    output: format::context::Output,
    in_tb: Rational,
    out_tb: Rational,
    size: (u32, u32),
    colour: Colour,
}

/// A fresh VP9 encoder for one run of masked GOPs, so the run starts with a keyframe.
struct RunEncoder {
    encoder: encoder::Video,
}

impl Render<'_> {
    fn mux(&mut self, mut packet: Packet, from: Rational) -> Result<(), VideoError> {
        packet.set_stream(0);
        packet.set_position(-1);
        packet.rescale_ts(from, self.out_tb);
        packet.write_interleaved(&mut self.output).map_err(ff_error("cannot write", self.path))
    }

    fn start_run(&self) -> Result<RunEncoder, VideoError> {
        let name = "libvpx-vp9";
        let codec = encoder::find_by_name(name).ok_or_else(|| VideoError::EncoderMissing(name.to_owned()))?;
        let mut ctx = codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()
            .map_err(ff_error("cannot set up encoder for", self.path))?;
        let (w, h) = self.size;
        ctx.set_width(w);
        ctx.set_height(h);
        ctx.set_format(Pixel::YUV420P);
        ctx.set_time_base(self.in_tb);
        self.colour.tag_encoder(&mut ctx);
        let mut options = Dictionary::new();
        for (k, v) in VP9_OPTIONS {
            options.set(k, v);
        }
        let encoder = ctx.open_with(options).map_err(ff_error("cannot open encoder for", self.path))?;
        Ok(RunEncoder { encoder })
    }

    fn drain(&mut self, run: &mut RunEncoder) -> Result<(), VideoError> {
        let mut packet = Packet::empty();
        while run.encoder.receive_packet(&mut packet).is_ok() {
            self.mux(packet.clone(), self.in_tb)?;
        }
        Ok(())
    }

    fn end_run(&mut self, mut run: RunEncoder) -> Result<(), VideoError> {
        run.encoder.send_eof().map_err(ff_error("cannot flush the encoder for", self.path))?;
        self.drain(&mut run)
    }

    fn encode(&mut self, run: &mut RunEncoder, pts: i64, image: &Bgr) -> Result<(), VideoError> {
        let mut yuv = bgr_to_frame(image, &self.colour)?;
        yuv.set_pts(Some(pts));
        run.encoder.send_frame(&yuv).map_err(ff_error("cannot encode a frame for", self.path))?;
        self.drain(run)
    }
}

/// Decodes one GOP with a fresh decoder; it starts at a keyframe, so no earlier state is needed.
fn decode_gop(
    params: &codec::Parameters,
    packets: &[Packet],
    path: &Path,
) -> Result<Vec<(i64, Bgr)>, VideoError> {
    let mut dec: decoder::Video = codec::context::Context::from_parameters(params.clone())
        .and_then(|c| c.decoder().video())
        .map_err(ff_error("cannot decode", path))?;
    let mut to_bgr = ToBgr::default();
    let mut frames = Vec::with_capacity(packets.len());
    let mut receive = |dec: &mut decoder::Video, frames: &mut Vec<(i64, Bgr)>| -> Result<(), VideoError> {
        let mut decoded = frame::Video::empty();
        while dec.receive_frame(&mut decoded).is_ok() {
            let pts = decoded
                .pts()
                .or(decoded.timestamp())
                .ok_or_else(|| VideoError::NoTimestamp { path: path.to_owned() })?;
            frames.push((pts, to_bgr.convert(&decoded, path)?));
        }
        Ok(())
    };
    for packet in packets {
        dec.send_packet(packet).map_err(ff_error("cannot decode", path))?;
        receive(&mut dec, &mut frames)?;
    }
    dec.send_eof().map_err(ff_error("cannot finish decoding", path))?;
    receive(&mut dec, &mut frames)?;
    Ok(frames)
}

/// Renders `src` (VP9) into `out` (`.webm` or `.mkv`), re-encoding only the GOPs that need masks.
///
/// * `needs_mask(pts)` says whether the frame at `pts` has masks; it returns
///   [`VideoError::MissingMasks`] for a frame the mask log does not know.
/// * `apply(pts, image)` obscures one decoded frame of a masked GOP in place.
/// * `copy_unmasked = false` re-encodes every GOP (baseline for comparisons).
///
/// Only the video stream is written; audio is dropped. `metadata` lists the container tags to keep.
///
/// # Errors
/// [`VideoError::UnsupportedCopy`] for a non-VP9 source, errors from the callbacks, and
/// [`VideoError::Ffmpeg`] on I/O or codec failures.
pub fn render_selective(
    src: &Path,
    out: &Path,
    copy_unmasked: bool,
    metadata: &[(String, String)],
    mut needs_mask: impl FnMut(i64) -> Result<bool, VideoError>,
    mut apply: impl FnMut(i64, &mut Bgr) -> Result<(), VideoError>,
) -> Result<SelectiveStats, VideoError> {
    init();
    let mut input = format::input(src).map_err(ff_error("cannot open", src))?;
    let stream = input
        .streams()
        .best(media::Type::Video)
        .ok_or_else(|| VideoError::NoVideo { path: src.to_owned() })?;
    let (index, in_tb, params) = (stream.index(), stream.time_base(), stream.parameters());
    let probe = codec::context::Context::from_parameters(params.clone())
        .and_then(|c| c.decoder().video())
        .map_err(ff_error("cannot decode", src))?;
    let codec_name = probe.codec().map(|c| c.name().to_owned()).unwrap_or_default();
    if codec_name != "vp9" {
        return Err(VideoError::UnsupportedCopy { path: src.to_owned(), codec: codec_name });
    }
    let (size, colour) = ((probe.width(), probe.height()), Colour::of_decoder(&probe));
    drop(probe);
    let mut output = format::output(out).map_err(ff_error("cannot create", out))?;
    let mut ost =
        output.add_stream(None::<ffmpeg_next::Codec>).map_err(ff_error("cannot add a stream to", out))?;
    ost.set_parameters(params.clone());
    ost.set_time_base(in_tb);
    let mut dict = Dictionary::new();
    for (k, v) in metadata {
        dict.set(k, v);
    }
    output.set_metadata(dict);
    output.write_header().map_err(ff_error("cannot write the header of", out))?;
    let out_tb = output.stream(0).map_or(in_tb, |s| s.time_base());
    let mut render = Render { path: out, output, in_tb, out_tb, size, colour };
    let mut stats = SelectiveStats::default();
    let mut run: Option<RunEncoder> = None;
    let mut gop: Vec<Packet> = Vec::new();
    let mut packets =
        input.packets().filter(|(s, p)| s.index() == index && (p.pts().is_some() || p.dts().is_some()));
    loop {
        let next = packets.next().map(|(_, p)| p);
        let boundary = next.as_ref().is_none_or(Packet::is_key);
        if boundary && !gop.is_empty() {
            let group = std::mem::take(&mut gop);
            stats.gops += 1;
            let mut masked = false;
            for p in &group {
                masked |= needs_mask(p.pts().or(p.dts()).unwrap_or_default())?;
            }
            if copy_unmasked && !masked {
                if let Some(finished) = run.take() {
                    render.end_run(finished)?;
                }
                stats.copied_gops += 1;
                stats.copied_frames += group.len();
                for p in group {
                    render.mux(p, in_tb)?;
                }
            } else {
                let encoder = match &mut run {
                    Some(r) => r,
                    empty => {
                        stats.encoder_runs += 1;
                        empty.insert(render.start_run()?)
                    }
                };
                for (pts, mut image) in decode_gop(&params, &group, src)? {
                    apply(pts, &mut image)?;
                    render.encode(encoder, pts, &image)?;
                    stats.encoded_frames += 1;
                }
            }
        }
        match next {
            Some(p) => gop.push(p),
            None => break,
        }
    }
    if let Some(finished) = run.take() {
        render.end_run(finished)?;
    }
    render.output.write_trailer().map_err(ff_error("cannot finish", out))?;
    Ok(stats)
}
