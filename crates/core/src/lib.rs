//! Shared types for the anonymization pipeline: boxes, detections, privacy tiers, parameters and
//! the per-frame mask log written to `masks.json`.

mod geometry;
mod log;
mod params;

pub use geometry::{Landmarks, Rect, landmarks_plausible};
pub use log::{Flag, FrameLog, MaskEntry, MaskLog, WeakEntry};
pub use params::{EdgeHeads, Params};

use serde::{Deserialize, Serialize};

/// Which model produced a detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// YuNet, the primary detector (gives landmarks).
    Yunet,
    /// RetinaFace ResNet50, the independently trained verifier (gives landmarks).
    RetinaFace,
}

/// Privacy tier assigned by the deterministic fusion rules.
///
/// Ordered by confidence: `Weak < Probable < Confirmed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    /// Face-like but uncorroborated: sent to review, never masked on its own.
    Weak,
    /// One strong signal without corroboration: masked and sent to review.
    Probable,
    /// Both detectors agree and the landmarks are face-shaped: masked.
    Confirmed,
}

impl Tier {
    /// Whether detections of this tier are masked in the output.
    #[must_use]
    pub fn is_masked(self) -> bool {
        match self {
            Self::Weak => false,
            Self::Probable | Self::Confirmed => true,
        }
    }
}

/// Why a detection got its tier; recorded so reviewers see the evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    /// The verifier found no overlapping face.
    NoVerifier,
    /// The landmarks are not arranged like a face.
    BadGeometry,
    /// The box touches the frame border.
    Edge,
    /// A large box at the top edge treated as a head cut off by the frame.
    EdgePartial,
    /// Only the verifier fired.
    VerifierOnly,
    /// Inside the head region of a detected person.
    PersonHead,
}

/// One face candidate in the coordinates of the image it was detected in.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// Face box.
    pub rect: Rect,
    /// Detector confidence in `[0, 1]`.
    pub score: f32,
    /// Five landmarks (right eye, left eye, nose tip, right and left mouth corner); YuNet and
    /// RetinaFace.
    pub landmarks: Option<Landmarks>,
    /// Model that produced it.
    pub source: Source,
    /// Tier from fusion; `None` before fusion.
    pub tier: Option<Tier>,
    /// Evidence behind the tier.
    pub reasons: Vec<Reason>,
}

impl Detection {
    /// A detection with no tier yet.
    #[must_use]
    pub fn new(rect: Rect, score: f32, landmarks: Option<Landmarks>, source: Source) -> Self {
        Self { rect, score, landmarks, source, tier: None, reasons: Vec::new() }
    }

    /// The same detection with box and landmarks scaled by `(sx, sy)`.
    #[must_use]
    pub fn scaled(&self, sx: f32, sy: f32) -> Self {
        let landmarks = self.landmarks.map(|points| points.map(|[x, y]| [x * sx, y * sy]));
        Self { rect: self.rect.scaled(sx, sy), landmarks, ..self.clone() }
    }
}
