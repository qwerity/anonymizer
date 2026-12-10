//! The per-frame mask log (`masks.json`), shared by rendering, verification, review and the UI.
//!
//! The JSON layout matches the original Python prototype's, so its runs still open.

use serde::{Deserialize, Serialize};

use crate::{Reason, Tier};

/// Per-frame review flags raised by the pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flag {
    /// The box was carried backwards from a later detection.
    Backfilled,
    /// A track survived a keyframe without re-detection.
    CoastingTrack,
    /// A probable face is masked.
    ProbableFace,
    /// Optical flow lost the box on this frame.
    TrackingUnreliable,
    /// A weak (unmasked) face candidate was seen.
    WeakFace,
}

/// One applied mask: `[x0, y0, x1, y1, tier, track_id]` in source pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskEntry(pub i32, pub i32, pub i32, pub i32, pub Tier, pub u64);

impl MaskEntry {
    /// The region `[x0, y0, x1, y1]`.
    #[must_use]
    pub fn region(&self) -> [i32; 4] {
        [self.0, self.1, self.2, self.3]
    }
}

/// An unmasked weak candidate, written flat as `[x, y, w, h, score, reason...]` in source pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Vec<serde_json::Value>", into = "Vec<serde_json::Value>")]
pub struct WeakEntry {
    /// Box `[x, y, w, h]`.
    pub rect: [f32; 4],
    /// Detector score.
    pub score: f32,
    /// Evidence behind the weak tier.
    pub reasons: Vec<Reason>,
}

impl From<WeakEntry> for Vec<serde_json::Value> {
    fn from(entry: WeakEntry) -> Self {
        let numbers = entry.rect.into_iter().chain([entry.score]).map(|v| serde_json::json!(round3(v)));
        let reasons = entry.reasons.into_iter().filter_map(|r| serde_json::to_value(r).ok());
        numbers.chain(reasons).collect()
    }
}

impl TryFrom<Vec<serde_json::Value>> for WeakEntry {
    type Error = String;

    fn try_from(values: Vec<serde_json::Value>) -> Result<Self, Self::Error> {
        let number = |i: usize| {
            values
                .get(i)
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| format!("weak entry item {i} is not a number"))
        };
        #[expect(clippy::cast_possible_truncation, reason = "pixel values and scores fit in f32")]
        let rect = [number(0)? as f32, number(1)? as f32, number(2)? as f32, number(3)? as f32];
        #[expect(clippy::cast_possible_truncation, reason = "scores fit in f32")]
        let score = number(4)? as f32;
        let reasons = values
            .get(5..)
            .unwrap_or(&[])
            .iter()
            .map(|v| serde_json::from_value(v.clone()).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        Ok(Self { rect, score, reasons })
    }
}

fn round3(v: f32) -> f64 {
    (f64::from(v) * 1000.0).round() / 1000.0
}

/// Everything recorded about one output frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameLog {
    /// Frame index in presentation order.
    pub i: u64,
    /// Presentation timestamp in the source stream's time base.
    pub pts: i64,
    /// Masks applied to this frame.
    pub masks: Vec<MaskEntry>,
    /// Review flags, sorted.
    pub flags: Vec<Flag>,
    /// Weak candidates seen at this frame (keyframes only).
    pub weak: Vec<WeakEntry>,
    /// Mean absolute thumbnail difference to the previous frame.
    pub motion: f32,
    /// Laplacian variance of the thumbnail (low means blurred).
    pub sharpness: f32,
}

/// The whole log: `{"time_base": seconds per pts unit, "frames": [...]}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskLog {
    /// Seconds per timestamp unit of the source video stream.
    pub time_base: f64,
    /// One entry per frame, in presentation order.
    pub frames: Vec<FrameLog>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_python_layout() {
        let json = r#"{"time_base": 0.001, "frames": [{"i": 0, "pts": 0,
            "masks": [[1, 2, 30, 40, "confirmed", 7]], "flags": ["probable_face"],
            "weak": [[1.0, 2.0, 3.0, 4.0, 0.6, "edge", "no_verifier"]], "motion": 0.0, "sharpness": 12.5}]}"#;
        let log: MaskLog = serde_json::from_str(json).expect("Python layout parses");
        let frame = &log.frames[0];
        assert_eq!(frame.masks, vec![MaskEntry(1, 2, 30, 40, Tier::Confirmed, 7)]);
        assert_eq!(frame.flags, vec![Flag::ProbableFace]);
        assert_eq!(frame.weak[0].reasons, vec![Reason::Edge, Reason::NoVerifier]);
    }

    #[test]
    fn round_trips() {
        let log = MaskLog {
            time_base: 0.001,
            frames: vec![FrameLog {
                i: 3,
                pts: 125,
                masks: vec![MaskEntry(0, 0, 10, 10, Tier::Probable, 1)],
                flags: vec![Flag::Backfilled],
                weak: vec![WeakEntry { rect: [1.0, 1.0, 2.0, 2.0], score: 0.5, reasons: vec![Reason::Edge] }],
                motion: 1.5,
                sharpness: 20.0,
            }],
        };
        let text = serde_json::to_string(&log).expect("log serializes");
        assert!(text.contains(r#"[1.0,1.0,2.0,2.0,0.5,"edge"]"#), "weak entries are flat: {text}");
        assert_eq!(serde_json::from_str::<MaskLog>(&text).expect("log parses"), log);
    }
}
