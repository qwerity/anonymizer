//! Turns per-frame flags and leak candidates into a human review queue of time segments.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use anon_core::{Flag, FrameLog};
use serde::{Deserialize, Serialize};

use crate::{Leak, round};

/// Frames below this sharpness are too blurred for the detector to be trusted.
const BLUR_FLOOR: f32 = 15.0;
/// Flagged frames closer than this many seconds join one segment.
const GAP_S: f64 = 1.0;

/// Why a frame needs a human look.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewReason {
    ProbableFace,
    WeakFace,
    CoastingTrack,
    TrackingUnreliable,
    LeakCandidate,
    LowQuality,
}

impl ReviewReason {
    /// The review reason behind a pipeline flag, if the flag warrants review.
    fn from_flag(flag: Flag) -> Option<Self> {
        match flag {
            Flag::ProbableFace => Some(Self::ProbableFace),
            Flag::WeakFace => Some(Self::WeakFace),
            Flag::CoastingTrack => Some(Self::CoastingTrack),
            Flag::TrackingUnreliable => Some(Self::TrackingUnreliable),
            Flag::Backfilled => None,
        }
    }
}

/// A stretch of video for review.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start_s: f64,
    pub end_s: f64,
    /// Flagged frames inside.
    pub frames: usize,
    /// Count of frames per reason.
    pub reasons: BTreeMap<ReviewReason, usize>,
    pub first_frame: u64,
}

/// Merges flagged frames into segments separated by more than a second.
///
/// A frame is flagged by a review flag, a leak candidate, or sharpness below the blur floor.
/// `time_base` converts pts to seconds; `fps` sets the length of the last frame of a segment.
#[must_use]
pub fn build_queue(log: &[FrameLog], leaks: &[Leak], time_base: f64, fps: f64) -> Vec<Segment> {
    let leak_frames: HashSet<u64> = leaks.iter().map(|l| l.i).collect();
    let mut segments: Vec<Segment> = Vec::new();
    for e in log {
        let mut reasons: BTreeSet<ReviewReason> =
            e.flags.iter().filter_map(|f| ReviewReason::from_flag(*f)).collect();
        if leak_frames.contains(&e.i) {
            reasons.insert(ReviewReason::LeakCandidate);
        }
        if e.sharpness < BLUR_FLOOR {
            reasons.insert(ReviewReason::LowQuality);
        }
        if reasons.is_empty() {
            continue;
        }
        #[expect(clippy::cast_precision_loss, reason = "timestamps are far below 2^52")]
        let t = e.pts as f64 * time_base;
        let seg = match segments.last_mut() {
            Some(s) if t - s.end_s <= GAP_S => {
                s.end_s = t;
                s.frames += 1;
                s
            }
            _ => {
                segments.push(Segment {
                    start_s: t,
                    end_s: t,
                    frames: 1,
                    reasons: BTreeMap::new(),
                    first_frame: e.i,
                });
                let Some(s) = segments.last_mut() else { continue };
                s
            }
        };
        for r in reasons {
            *seg.reasons.entry(r).or_default() += 1;
        }
    }
    let frame_s = if fps > 0.0 { 1.0 / fps } else { 0.0 };
    for s in &mut segments {
        s.start_s = round(s.start_s, 3);
        s.end_s = round(s.end_s + frame_s, 3);
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(i: u64, flags: Vec<Flag>, sharpness: f32) -> FrameLog {
        FrameLog {
            i,
            pts: i64::try_from(i).expect("small") * 100,
            masks: vec![],
            flags,
            weak: vec![],
            motion: 0.0,
            sharpness,
        }
    }

    #[test]
    fn nearby_flags_merge_and_distant_ones_split() {
        let log = vec![
            frame(0, vec![Flag::ProbableFace], 50.0),
            frame(1, vec![Flag::Backfilled], 50.0),
            frame(5, vec![Flag::WeakFace], 50.0),
            frame(40, vec![], 3.0),
        ];
        // Frame i is at i / 10 s.
        let q = build_queue(&log, &[], 0.001, 10.0);
        assert_eq!(q.len(), 2);
        assert_eq!((q[0].start_s, q[0].end_s, q[0].frames), (0.0, 0.6, 2));
        assert_eq!(q[1].reasons.get(&ReviewReason::LowQuality), Some(&1));
        assert_eq!(q[1].first_frame, 40);
    }

    #[test]
    fn leaks_flag_their_frame() {
        let leak = Leak { i: 1, pts: 100, rect: [0.0; 4], score: 0.9, detector: "retinaface".to_owned() };
        let q = build_queue(&[frame(0, vec![], 50.0), frame(1, vec![], 50.0)], &[leak], 0.01, 10.0);
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].reasons.get(&ReviewReason::LeakCandidate), Some(&1));
    }
}
