//! Pipeline parameters. Every threshold lives here so a run is reproducible from its report.

use serde::{Deserialize, Serialize};

/// What happens to large boxes at the top edge that look like a head cut off by the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EdgeHeads {
    /// Ignore them.
    Off,
    /// Send them to review with a box, no mask (default: masking them covered hands in tests).
    #[default]
    Review,
    /// Mask them as probable.
    Mask,
}

/// Tunable knobs; the defaults are the values measured on the prototype clips.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Params {
    /// Width of the downscaled frame used for gating, detection and tracking.
    pub analysis_width: u32,
    /// Keyframe spacing in frames while the scene is busy.
    pub interval_min: u32,
    /// Keyframe spacing in frames while the scene is calm.
    pub interval_max: u32,
    /// Detect on every frame (baseline for comparisons).
    pub dense: bool,
    /// Mean absolute thumbnail difference above which the scene counts as busy.
    pub motion_busy: f32,
    /// Histogram correlation below which a frame starts a new shot.
    pub scene_cut: f32,
    /// Mean absolute thumbnail difference above which a frame starts a new shot.
    pub cut_motion: f32,
    /// Also run the primary detector at 2x resolution on every Nth keyframe; 0 disables.
    pub hires_every: u32,
    /// YuNet score that masks on its own (as probable) when landmarks are face-shaped.
    pub confirm_score: f32,
    /// YuNet score that is confirmed when the verifier agrees and landmarks are face-shaped.
    pub probable_score: f32,
    /// Lowest YuNet score sent to review.
    pub weak_score: f32,
    /// Score at which a face inside a detected person's head region is masked (as probable) on
    /// either detector alone; used only with a person model.
    #[serde(default = "default_head_face_score")]
    pub head_face_score: f32,
    /// Verifier score that masks (as probable) with no primary detection.
    pub verifier_alone_score: f32,
    /// IoU at which a verifier box counts as agreeing with a primary box.
    pub verifier_agree_iou: f32,
    /// Handling of partial heads at the top edge.
    pub edge_heads: EdgeHeads,
    /// Top-edge zone, as a fraction of the frame height.
    pub edge_zone: f32,
    /// Minimum width of an edge head box, as a fraction of the frame width.
    pub edge_min_width: f32,
    /// YuNet score at which an edge box counts as a partial head.
    pub edge_primary_score: f32,
    /// Verifier score at which an edge box counts as a partial head.
    pub edge_verifier_score: f32,
    /// Keyframes a track survives without re-detection.
    pub coast_keyframes: u32,
    /// Fractional padding around every mask.
    pub pad: f32,
    /// Padding around edge-head masks (the box already covers the head).
    pub edge_pad: f32,
    /// Extra padding per frame since the last detection.
    pub uncertainty_growth: f32,
    /// Keep the audio track (voices are personal data, so it is dropped by default).
    pub keep_audio: bool,
    /// Output encoder: `libx264`, `h264_videotoolbox` or `h264_nvenc`.
    pub encoder: String,
    /// libx264 quality (lower is better).
    pub crf: u32,
}

fn default_head_face_score() -> f32 {
    0.5
}

impl Default for Params {
    fn default() -> Self {
        Self {
            analysis_width: 640,
            interval_min: 4,
            interval_max: 12,
            dense: false,
            motion_busy: 6.0,
            scene_cut: 0.6,
            cut_motion: 25.0,
            hires_every: 3,
            confirm_score: 0.8,
            probable_score: 0.5,
            weak_score: 0.5,
            head_face_score: default_head_face_score(),
            verifier_alone_score: 0.85,
            verifier_agree_iou: 0.3,
            edge_heads: EdgeHeads::Review,
            edge_zone: 0.1,
            edge_min_width: 0.15,
            edge_primary_score: 0.35,
            edge_verifier_score: 0.5,
            coast_keyframes: 2,
            pad: 0.25,
            edge_pad: 0.05,
            uncertainty_growth: 0.02,
            keep_audio: false,
            encoder: "libx264".to_owned(),
            crf: 18,
        }
    }
}
