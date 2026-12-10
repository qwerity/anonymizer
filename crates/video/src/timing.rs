//! Timestamp extraction and the exact-timing check between a source and its anonymized output.

use std::path::Path;

use ffmpeg_next::{format, media};
use serde::Serialize;

use crate::{Ratio, VideoError, ff_error, init};

/// Demuxes (without decoding) the best video stream and returns its packet timestamps in
/// presentation order, plus the stream time base. Empty packets are skipped.
///
/// # Errors
/// [`VideoError::Ffmpeg`] if the file cannot be opened, [`VideoError::NoVideo`] without a video stream.
pub fn frame_timestamps(path: &Path) -> Result<(Vec<i64>, Ratio), VideoError> {
    init();
    let mut ctx = format::input(path).map_err(ff_error("cannot open", path))?;
    let stream = ctx
        .streams()
        .best(media::Type::Video)
        .ok_or_else(|| VideoError::NoVideo { path: path.to_owned() })?;
    let (index, time_base) = (stream.index(), Ratio::from(stream.time_base()));
    let mut pts: Vec<i64> = ctx
        .packets()
        .filter(|(s, p)| s.index() == index && p.size() > 0)
        .filter_map(|(_, p)| p.pts())
        .collect();
    pts.sort_unstable();
    Ok((pts, time_base))
}

/// Outcome of comparing per-frame timestamps of two files.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TimingCheck {
    pub frames_in: usize,
    pub frames_out: usize,
    pub frame_count_match: bool,
    /// Every timestamp equal, in seconds rounded to the microsecond.
    pub pts_exact_match: bool,
    /// Largest difference over the common frames, in milliseconds.
    pub max_abs_error_ms: Option<f64>,
}

/// Compares every frame timestamp of `src` and `out`, converted to seconds and rounded to the
/// microsecond, since the two files may use different time bases.
///
/// # Errors
/// As [`frame_timestamps`].
pub fn timing_check(src: &Path, out: &Path) -> Result<TimingCheck, VideoError> {
    let (a, ta) = frame_timestamps(src)?;
    let (b, tb) = frame_timestamps(out)?;
    Ok(compare(&seconds(&a, ta), &seconds(&b, tb)))
}

fn seconds(pts: &[i64], tb: Ratio) -> Vec<i64> {
    // Exact rational arithmetic, rounded to whole microseconds.
    pts.iter()
        .map(|&p| {
            let num = i128::from(p) * i128::from(tb.num) * 1_000_000;
            let den = i128::from(tb.den).max(1);
            #[expect(clippy::cast_possible_truncation, reason = "microsecond times fit in i64")]
            let us = ((2 * num + den) / (2 * den)) as i64;
            us
        })
        .collect()
}

fn compare(a: &[i64], b: &[i64]) -> TimingCheck {
    let n = a.len().min(b.len());
    #[expect(clippy::cast_precision_loss, reason = "microsecond differences are far below 2^52")]
    let max_abs_error_ms =
        (n > 0).then(|| a.iter().zip(b).map(|(x, y)| (x - y).unsigned_abs()).max().unwrap_or(0) as f64 / 1e3);
    TimingCheck {
        frames_in: a.len(),
        frames_out: b.len(),
        frame_count_match: a.len() == b.len(),
        pts_exact_match: a == b,
        max_abs_error_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn different_time_bases_compare_in_seconds() {
        let a = seconds(&[0, 42, 83], Ratio { num: 1, den: 1000 });
        let b = seconds(&[0, 672, 1328], Ratio { num: 1, den: 16000 });
        let check = compare(&a, &b);
        assert!(check.pts_exact_match);
        assert_eq!(check.max_abs_error_ms, Some(0.0));
    }

    #[test]
    fn a_missing_frame_fails_the_check() {
        let check = compare(&[0, 1000, 2000], &[0, 1000]);
        assert!(!check.frame_count_match && !check.pts_exact_match);
    }
}
