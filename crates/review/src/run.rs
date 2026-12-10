//! A finished job directory: the files `anonymizer anonymize` wrote, plus the reviewer's edits.

use std::path::{Path, PathBuf};

use anon_core::MaskLog;
use anon_pipeline::{Leak, Segment, read_mask_log};
use serde::Deserialize;
use serde_json::Value;

/// Reviewer edits are saved here; `masks.json` is never overwritten.
pub const EDITED_MASKS: &str = "masks.edited.json";
/// The video `anonymize` delivered.
pub const DELIVERED_VIDEO: &str = anon_pipeline::VIDEO_FILE;
/// Re-rendered video from the edited masks.
pub const EDITED_VIDEO: &str = "anonymized.edited.mp4";

/// Problems with the run directory.
#[derive(Debug, thiserror::Error)]
pub enum RunError {
    #[error("cannot read {path}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path} is not valid JSON")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("{0}")]
    Pipeline(#[from] anon_pipeline::PipelineError),
    #[error("{path} lacks {field}")]
    Missing { path: PathBuf, field: &'static str },
    #[error("source video {0} not found; pass its current path with --source")]
    SourceMissing(PathBuf),
    #[error("{path} does not match masks.json (frame {index} differs)")]
    Mismatch { path: PathBuf, index: usize },
    #[error("{0} has no frames")]
    NoFrames(PathBuf),
}

/// `review_queue.json`: what `anonymize` asks a person to look at.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct ReviewQueue {
    #[serde(default)]
    pub segments: Vec<Segment>,
    #[serde(default)]
    pub leak_candidates: Vec<Leak>,
}

/// Everything the review window needs that does not change while it runs.
#[derive(Debug, Clone)]
pub struct Run {
    pub dir: PathBuf,
    pub source: PathBuf,
    pub size: (u32, u32),
    /// Frame rate as written in the metadata, e.g. `24000/1001`.
    pub frame_rate: String,
    pub encoder: String,
    pub crf: u32,
    pub original: MaskLog,
    /// Reviewer edits saved by an earlier session, if any.
    pub edited: Option<MaskLog>,
    pub review_queue: ReviewQueue,
    pub summary: Value,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, RunError> {
    let text = std::fs::read(path).map_err(|source| RunError::Io { path: path.to_owned(), source })?;
    serde_json::from_slice(&text).map_err(|source| RunError::Json { path: path.to_owned(), source })
}

fn field<'a>(
    value: &'a Value,
    pointer: &str,
    path: &Path,
    name: &'static str,
) -> Result<&'a Value, RunError> {
    value.pointer(pointer).ok_or_else(|| RunError::Missing { path: path.to_owned(), field: name })
}

/// Checks that `edited` covers exactly the frames of `original`.
fn check_same_frames(original: &MaskLog, edited: &MaskLog, path: &Path) -> Result<(), RunError> {
    let mismatch = |index| RunError::Mismatch { path: path.to_owned(), index };
    if original.frames.len() != edited.frames.len() {
        return Err(mismatch(original.frames.len().min(edited.frames.len())));
    }
    match original.frames.iter().zip(&edited.frames).position(|(a, b)| a.pts != b.pts || a.i != b.i) {
        Some(index) => Err(mismatch(index)),
        None => Ok(()),
    }
}

impl Run {
    /// Loads `dir`; `source` overrides the input path recorded in `report.json`.
    ///
    /// # Errors
    /// [`RunError`] if a file is missing or malformed, or saved edits belong to another log.
    pub fn open(dir: &Path, source: Option<&Path>) -> Result<Self, RunError> {
        let report_path = dir.join(anon_pipeline::REPORT_FILE);
        let report: Value = read_json(&report_path)?;
        let metadata_path = dir.join(anon_pipeline::METADATA_FILE);
        let metadata: Value = read_json(&metadata_path)?;
        let source = match source {
            Some(s) => s.to_owned(),
            None => PathBuf::from(
                field(&report, "/input", &report_path, "input")?
                    .as_str()
                    .ok_or(RunError::Missing { path: report_path.clone(), field: "input" })?,
            ),
        };
        if !source.is_file() {
            return Err(RunError::SourceMissing(source));
        }
        let dimension = |name: &'static str| -> Result<u32, RunError> {
            field(&metadata, &format!("/video/{name}"), &metadata_path, name)?
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or(RunError::Missing { path: metadata_path.clone(), field: name })
        };
        let size = (dimension("width")?, dimension("height")?);
        let frame_rate =
            metadata.pointer("/video/avg_frame_rate").and_then(Value::as_str).unwrap_or("30/1").to_owned();
        let encoder =
            report.pointer("/params/encoder").and_then(Value::as_str).unwrap_or("libx264").to_owned();
        let crf = report.pointer("/params/crf").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok());
        let masks_path = dir.join(anon_pipeline::MASKS_FILE);
        let original = read_mask_log(&masks_path)?;
        if original.frames.is_empty() {
            return Err(RunError::NoFrames(masks_path));
        }
        let edited_path = dir.join(EDITED_MASKS);
        let edited = if edited_path.exists() {
            let log = read_mask_log(&edited_path)?;
            check_same_frames(&original, &log, &edited_path)?;
            Some(log)
        } else {
            None
        };
        Ok(Self {
            dir: dir.to_owned(),
            source,
            size,
            frame_rate,
            encoder,
            crf: crf.unwrap_or(18),
            original,
            edited,
            review_queue: read_json(&dir.join(anon_pipeline::REVIEW_QUEUE_FILE))?,
            summary: report.get("summary").cloned().unwrap_or(Value::Null),
        })
    }
}

/// Writes `log` to `masks.edited.json` through a temporary file, so a crash never leaves half a file.
///
/// # Errors
/// [`RunError::Io`] if writing or renaming fails.
pub fn save_edits(dir: &Path, log: &MaskLog) -> Result<(), RunError> {
    let path = dir.join(EDITED_MASKS);
    let tmp = dir.join(format!("{EDITED_MASKS}.tmp"));
    let io = |path: &Path| {
        let path = path.to_owned();
        move |source| RunError::Io { path, source }
    };
    let text = serde_json::to_vec(log).map_err(|source| RunError::Json { path: path.clone(), source })?;
    std::fs::write(&tmp, text).map_err(io(&tmp))?;
    std::fs::rename(&tmp, &path).map_err(io(&path))
}

/// Deletes saved edits; a missing file is not an error.
///
/// # Errors
/// [`RunError::Io`] if the file exists but cannot be removed.
pub fn discard_edits(dir: &Path) -> Result<(), RunError> {
    let path = dir.join(EDITED_MASKS);
    match std::fs::remove_file(&path) {
        Err(source) if source.kind() != std::io::ErrorKind::NotFound => Err(RunError::Io { path, source }),
        _ => Ok(()),
    }
}

/// Writes a minimal run directory (3 frames, 64x48, empty review queue) whose report names `input`.
#[cfg(test)]
pub(crate) fn write_fixture(dir: &Path, input: &Path) {
    let report = serde_json::json!({ "input": input });
    let metadata = serde_json::json!({ "video": { "width": 64, "height": 48 } });
    std::fs::write(dir.join("report.json"), report.to_string()).expect("writes report");
    std::fs::write(dir.join("metadata.json"), metadata.to_string()).expect("writes metadata");
    std::fs::write(dir.join("review_queue.json"), "{}").expect("writes review queue");
    let masks = serde_json::to_vec(&tests::log(3)).expect("serialises");
    std::fs::write(dir.join("masks.json"), masks).expect("writes masks");
}

#[cfg(test)]
mod tests {
    use anon_core::FrameLog;

    use super::*;

    pub(crate) fn log(n: i64) -> MaskLog {
        let frame = |i: i64| FrameLog {
            i: u64::try_from(i).expect("non-negative"),
            pts: i * 40,
            masks: vec![],
            flags: vec![],
            weak: vec![],
            motion: 0.0,
            sharpness: 0.0,
        };
        MaskLog { time_base: 0.001, frames: (0..n).map(frame).collect() }
    }

    #[test]
    fn edits_must_cover_the_same_frames() {
        let p = Path::new("x");
        assert!(check_same_frames(&log(3), &log(3), p).is_ok());
        assert!(matches!(check_same_frames(&log(3), &log(2), p), Err(RunError::Mismatch { index: 2, .. })));
        let mut shifted = log(3);
        shifted.frames[1].pts += 1;
        assert!(matches!(check_same_frames(&log(3), &shifted, p), Err(RunError::Mismatch { index: 1, .. })));
    }

    #[test]
    fn missing_source_names_the_override() {
        let dir = tempfile::tempdir().expect("temp dir");
        let gone = dir.path().join("gone.webm");
        write_fixture(dir.path(), &gone);
        assert!(matches!(Run::open(dir.path(), None), Err(RunError::SourceMissing(p)) if p == gone));
        let video = dir.path().join("video.webm");
        std::fs::write(&video, b"").expect("writes source");
        assert_eq!(Run::open(dir.path(), Some(&video)).expect("opens").source, video);
    }

    #[test]
    fn empty_logs_are_refused() {
        let dir = tempfile::tempdir().expect("temp dir");
        let video = dir.path().join("video.webm");
        std::fs::write(&video, b"").expect("writes source");
        write_fixture(dir.path(), &video);
        std::fs::write(dir.path().join("masks.json"), serde_json::to_vec(&log(0)).expect("serialises"))
            .expect("writes masks");
        assert!(matches!(Run::open(dir.path(), None), Err(RunError::NoFrames(_))));
    }

    #[test]
    fn save_and_discard_round_trip() {
        let dir = tempfile::tempdir().expect("temp dir");
        save_edits(dir.path(), &log(2)).expect("saves");
        assert_eq!(read_mask_log(&dir.path().join(EDITED_MASKS)).expect("reads"), log(2));
        assert!(!dir.path().join(format!("{EDITED_MASKS}.tmp")).exists());
        discard_edits(dir.path()).expect("discards");
        discard_edits(dir.path()).expect("missing file is fine");
        assert!(!dir.path().join(EDITED_MASKS).exists());
    }
}
