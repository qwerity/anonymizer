//! Re-rendering from a (possibly reviewer-edited) mask log, without running detection.
//!
//! Frames are matched to log entries by presentation timestamp, so the output keeps source timing.

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::Path;

use anon_core::{MaskEntry, MaskLog};
use anon_video::{Decoder, Encoder, EncoderSettings, Ratio, SelectiveStats, VideoError, render_selective};

use crate::{PipelineError, io_error, obscure};

/// Reads `masks.json`.
///
/// # Errors
/// [`PipelineError::Io`] or [`PipelineError::MaskLog`].
pub fn read_mask_log(path: &Path) -> Result<MaskLog, PipelineError> {
    let text = std::fs::read(path).map_err(io_error("cannot read", path))?;
    serde_json::from_slice(&text).map_err(|source| PipelineError::MaskLog { path: path.to_owned(), source })
}

/// The metadata tag every anonymized output carries.
const ANONYMIZED_TAG: (&str, &str) = ("comment", "face-anonymized");

/// An encoder for `out` with the size, timing and colour tags of `decoder`'s stream (30 fps when it
/// gives no rate) and the anonymized tag.
pub(crate) fn encoder_like(
    decoder: &Decoder,
    out: &Path,
    codec: &str,
    crf: u32,
) -> Result<Encoder, PipelineError> {
    let rate = match decoder.frame_rate() {
        r if r.num > 0 && r.den > 0 => r,
        _ => Ratio { num: 30, den: 1 },
    };
    let settings = EncoderSettings {
        codec: codec.to_owned(),
        crf,
        metadata: vec![(ANONYMIZED_TAG.0.to_owned(), ANONYMIZED_TAG.1.to_owned())],
        colour: decoder.colour(),
    };
    Ok(Encoder::create(out, decoder.size(), decoder.time_base(), rate, &settings)?)
}

fn regions_by_pts(log: &MaskLog) -> HashMap<i64, Vec<[i32; 4]>> {
    log.frames.iter().map(|f| (f.pts, f.masks.iter().map(MaskEntry::region).collect())).collect()
}

/// Applies the masks in `log` to `src` and writes `out` (H.264); returns the frames written.
///
/// # Errors
/// [`PipelineError::MissingMasks`] if a source frame has no log entry (the log belongs to another
/// file), and video errors.
pub fn render(src: &Path, log: &MaskLog, out: &Path, encoder: &str, crf: u32) -> Result<u64, PipelineError> {
    render_with_progress(src, log, out, encoder, crf, &|_| ControlFlow::Continue(()))
}

/// [`render`], calling `progress` with the number of frames written so far after each frame; when it
/// returns [`ControlFlow::Break`], the render stops (the output is left incomplete).
///
/// # Errors
/// As [`render`], or [`PipelineError::Cancelled`].
pub fn render_with_progress(
    src: &Path,
    log: &MaskLog,
    out: &Path,
    encoder: &str,
    crf: u32,
    progress: &dyn Fn(u64) -> ControlFlow<()>,
) -> Result<u64, PipelineError> {
    let regions = regions_by_pts(log);
    let decoder = Decoder::open(src)?;
    let mut enc = encoder_like(&decoder, out, encoder, crf)?;
    let mut written = 0;
    for frame in decoder {
        let mut frame = frame?;
        let masks = regions.get(&frame.pts).ok_or(PipelineError::MissingMasks { pts: frame.pts })?;
        obscure(&mut frame.image, masks)?;
        enc.write(frame.pts, &frame.image)?;
        written += 1;
        if progress(written).is_break() {
            return Err(PipelineError::Cancelled);
        }
    }
    enc.finish()?;
    Ok(written)
}

/// Like [`render`], but stream-copies GOPs without masks and keeps the source codec (VP9 only);
/// `copy_unmasked = false` re-encodes every GOP as a baseline.
///
/// # Errors
/// As [`render`], plus [`VideoError::UnsupportedCopy`] for non-VP9 sources.
pub fn render_copy(
    src: &Path,
    log: &MaskLog,
    out: &Path,
    copy_unmasked: bool,
) -> Result<SelectiveStats, PipelineError> {
    let regions = regions_by_pts(log);
    let lookup = |pts: i64| regions.get(&pts).ok_or(VideoError::MissingMasks { pts });
    let metadata = [(ANONYMIZED_TAG.0.to_owned(), ANONYMIZED_TAG.1.to_owned())];
    Ok(render_selective(
        src,
        out,
        copy_unmasked,
        &metadata,
        |pts| Ok(!lookup(pts)?.is_empty()),
        |pts, image| obscure(image, lookup(pts)?).map_err(VideoError::from),
    )?)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use anon_core::FrameLog;
    use anon_imgproc::Bgr;
    use anon_video::Colour;

    use super::*;

    const FRAMES: i64 = 6;

    fn source(dir: &Path) -> (std::path::PathBuf, MaskLog) {
        let path = dir.join("src.mp4");
        let settings = EncoderSettings {
            codec: "libx264".to_owned(),
            crf: 18,
            metadata: vec![],
            colour: Colour::default(),
        };
        let rate = Ratio { num: 30, den: 1 };
        let mut enc = Encoder::create(&path, (64, 48), Ratio { num: 1, den: 30 }, rate, &settings)
            .expect("encoder opens");
        let image = Bgr::zeros(64, 48).expect("64x48 image");
        for pts in 0..FRAMES {
            enc.write(pts, &image).expect("frame encodes");
        }
        enc.finish().expect("file finalises");
        let pts: Vec<i64> = Decoder::open(&path).expect("decodes").map(|f| f.expect("frame").pts).collect();
        let frames = (0_u64..)
            .zip(pts)
            .map(|(i, pts)| FrameLog {
                i,
                pts,
                masks: vec![],
                flags: vec![],
                weak: vec![],
                motion: 0.0,
                sharpness: 0.0,
            })
            .collect();
        (path, MaskLog { time_base: 1.0 / 30.0, frames })
    }

    #[test]
    fn progress_counts_every_written_frame() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (src, log) = source(dir.path());
        let seen = RefCell::new(Vec::new());
        let written = render_with_progress(&src, &log, &dir.path().join("out.mp4"), "libx264", 23, &|n| {
            seen.borrow_mut().push(n);
            ControlFlow::Continue(())
        })
        .expect("renders");
        assert_eq!(written, log.frames.len() as u64);
        assert_eq!(seen.into_inner(), (1..=written).collect::<Vec<_>>());
    }

    #[test]
    fn a_break_stops_the_render() {
        let dir = tempfile::tempdir().expect("temp dir");
        let (src, log) = source(dir.path());
        let result = render_with_progress(&src, &log, &dir.path().join("out.mp4"), "libx264", 23, &|n| {
            if n >= 2 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        });
        assert!(matches!(result, Err(PipelineError::Cancelled)));
    }
}
