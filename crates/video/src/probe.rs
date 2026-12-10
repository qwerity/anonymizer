//! Stage 0: deterministic ingest QC from container and packet metadata. No pixels are analysed.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ffmpeg_next::{format, media};
use serde::Serialize;

use crate::{Ratio, VideoError, ff_error, frame_timestamps, init};

/// Tag names that commonly carry identity or location.
const SENSITIVE_TAG_HINTS: [&str; 9] =
    ["location", "gps", "serial", "owner", "author", "artist", "comment", "make", "model"];

/// Facts about a video file, all read without decoding.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VideoInfo {
    /// The probed file.
    pub path: PathBuf,
    /// Video codec name, such as `vp9` or `h264`.
    pub codec: String,
    pub width: u32,
    pub height: u32,
    /// Average frame rate.
    pub avg_frame_rate: Ratio,
    /// Time base of the video stream's timestamps.
    pub time_base: Ratio,
    /// Container duration in seconds.
    pub duration_s: f64,
    /// Number of video packets with data (one per frame).
    pub frames: usize,
    /// Smallest and largest gap between consecutive frames, in milliseconds.
    pub frame_interval_ms: (f64, f64),
    pub has_audio: bool,
    /// Container metadata tags.
    pub tags: BTreeMap<String, String>,
}

/// Result of the ingest checks.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QcReport {
    /// False when a fatal issue makes the file unusable.
    pub ok: bool,
    /// Everything noticed, fatal or not, in plain English.
    pub issues: Vec<String>,
    /// Probe results; `None` if the file could not be read at all.
    pub info: Option<VideoInfo>,
}

/// Reads stream facts and every video packet timestamp.
///
/// # Errors
/// [`VideoError::Ffmpeg`] if the file cannot be opened, [`VideoError::NoVideo`] without a video stream.
pub fn probe(path: &Path) -> Result<VideoInfo, VideoError> {
    init();
    let ctx = format::input(path).map_err(ff_error("cannot open", path))?;
    let stream = ctx
        .streams()
        .best(media::Type::Video)
        .ok_or_else(|| VideoError::NoVideo { path: path.to_owned() })?;
    let params = stream.parameters();
    let decoder = ffmpeg_next::codec::context::Context::from_parameters(params)
        .and_then(|c| c.decoder().video())
        .map_err(ff_error("cannot read the video stream of", path))?;
    let codec = decoder.codec().map(|c| c.name().to_owned()).unwrap_or_else(|| "unknown".to_owned());
    let (avg_frame_rate, time_base) = (Ratio::from(stream.avg_frame_rate()), Ratio::from(stream.time_base()));
    let has_audio = ctx.streams().best(media::Type::Audio).is_some();
    let tags = ctx.metadata().iter().map(|(k, v)| (k.to_owned(), v.to_owned())).collect();
    #[expect(clippy::cast_precision_loss, reason = "durations in microseconds are far below 2^52")]
    let duration_s = ctx.duration().max(0) as f64 / f64::from(ffmpeg_next::ffi::AV_TIME_BASE);
    let (width, height) = (decoder.width(), decoder.height());
    drop(ctx);
    let (pts, _) = frame_timestamps(path)?;
    let tb = time_base.as_f64();
    #[expect(clippy::cast_precision_loss, reason = "timestamp gaps are far below 2^52")]
    let gaps: Vec<f64> = pts.windows(2).map(|w| (w[1] - w[0]) as f64 * tb * 1e3).collect();
    let frame_interval_ms = if gaps.is_empty() {
        (0.0, 0.0)
    } else {
        (gaps.iter().copied().fold(f64::INFINITY, f64::min), gaps.iter().copied().fold(0.0, f64::max))
    };
    Ok(VideoInfo {
        path: path.to_owned(),
        codec,
        width,
        height,
        avg_frame_rate,
        time_base,
        duration_s,
        frames: pts.len(),
        frame_interval_ms,
        has_audio,
        tags,
    })
}

/// Runs the ingest checks: readable container, a video stream, at least two frames, frame count
/// against duration x frame rate, unique timestamps, variable frame rate, audio (voices are
/// personal data) and identity or location tags.
///
/// Missing video, fewer than two frames and duplicate timestamps are fatal.
#[must_use]
pub fn qc_report(path: &Path) -> QcReport {
    let info = match probe(path) {
        Ok(info) => info,
        Err(error) => return QcReport { ok: false, issues: vec![error.to_string()], info: None },
    };
    let (pts, _) = match frame_timestamps(path) {
        Ok(found) => found,
        Err(error) => return QcReport { ok: false, issues: vec![error.to_string()], info: Some(info) },
    };
    let mut issues = Vec::new();
    let mut fatal = false;
    if pts.len() < 2 {
        issues.push("fewer than two frames".to_owned());
        fatal = true;
    }
    let rate = info.avg_frame_rate.as_f64();
    if info.duration_s > 0.0 && rate > 0.0 {
        let expected = info.duration_s * rate;
        #[expect(clippy::cast_precision_loss, reason = "frame counts are far below 2^52")]
        let got = pts.len() as f64;
        if (expected - got).abs() > (0.01 * expected).max(2.0) {
            issues.push(format!(
                "frame count {} disagrees with duration x frame rate ({expected:.0})",
                pts.len()
            ));
        }
    }
    if pts.windows(2).any(|w| w[0] == w[1]) {
        issues.push("duplicate timestamps".to_owned());
        fatal = true;
    }
    if let Some(gap) = vfr_gap(&pts, info.time_base.as_f64()) {
        issues.push(format!("variable frame rate or dropped frames (max gap {gap:.1} ms)"));
    }
    if info.has_audio {
        issues.push("audio present: dropped by default (voices are personal data)".to_owned());
    }
    let flagged: Vec<&str> = info
        .tags
        .keys()
        .filter(|k| SENSITIVE_TAG_HINTS.iter().any(|h| k.to_lowercase().contains(h)))
        .map(String::as_str)
        .collect();
    if !flagged.is_empty() {
        issues.push(format!("identity/location metadata tags will be stripped: {flagged:?}"));
    }
    QcReport { ok: !fatal, issues, info: Some(info) }
}

/// The largest frame gap in milliseconds, if it exceeds 1.5 times the median gap.
fn vfr_gap(sorted_pts: &[i64], time_base: f64) -> Option<f64> {
    let mut gaps: Vec<i64> = sorted_pts.windows(2).map(|w| w[1] - w[0]).collect();
    if gaps.is_empty() {
        return None;
    }
    gaps.sort_unstable();
    let n = gaps.len();
    #[expect(clippy::cast_precision_loss, reason = "timestamp gaps are far below 2^52")]
    let median = if n % 2 == 1 { gaps[n / 2] as f64 } else { (gaps[n / 2 - 1] + gaps[n / 2]) as f64 / 2.0 };
    #[expect(clippy::cast_precision_loss, reason = "timestamp gaps are far below 2^52")]
    let max = gaps[n - 1] as f64;
    (max > 1.5 * median).then_some(max * time_base * 1e3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vfr_gap_reports_only_large_gaps() {
        assert_eq!(vfr_gap(&[0, 33, 67, 100, 133], 0.001), None);
        let gap = vfr_gap(&[0, 33, 67, 200, 233], 0.001).expect("gap of 133 ms is reported");
        assert!((gap - 133.0).abs() < 1e-9);
    }

    #[test]
    fn unreadable_files_fail_qc_without_panicking() {
        let report = qc_report(Path::new("/nonexistent/clip.mp4"));
        assert!(!report.ok);
        assert!(report.info.is_none());
    }
}
