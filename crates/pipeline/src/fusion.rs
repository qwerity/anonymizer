//! Deterministic fusion of primary and verifier detections into privacy tiers.
//!
//! * confirmed: both detectors agree and the landmarks are face-shaped. Masked.
//! * probable: one strong signal without corroboration (a high primary score with face-shaped
//!   landmarks, or a very confident verifier alone), or both detectors agreeing on a box whose
//!   landmarks are not face-shaped. The landmark check expects a frontal face; faces in profile or
//!   seen from above, the usual view from a head camera, fail it. Masked and sent to review.
//! * edge heads (see [`EdgeHeads`]): a large box at the top edge with a moderate score; probable in
//!   `mask` mode, weak in `review` mode.
//! * person heads: with a person model, a face inside a person's head region (small ones only, see
//!   [`crate::heads`]) scoring at least
//!   `head_face_score` on either detector is probable. Faces of people far from the camera are too
//!   small for the verifier or the landmark check to corroborate, and the person box already does.
//! * weak: anything else above `weak_score`. Not masked, sent to review.

use anon_core::{Detection, EdgeHeads, Params, Reason, Rect, Tier, landmarks_plausible};
use anon_detect::nms;

/// Suppresses duplicates across detection passes (analysis and 2x resolution).
#[must_use]
pub fn cross_nms(dets: &[Detection], iou: f32) -> Vec<Detection> {
    let boxes: Vec<_> = dets.iter().map(|d| d.rect).collect();
    let scores: Vec<_> = dets.iter().map(|d| d.score).collect();
    nms(&boxes, &scores, 0.0, iou, 0).into_iter().map(|i| dets[i].clone()).collect()
}

fn top_edge_head(d: &Detection, (w, h): (f32, f32), p: &Params) -> bool {
    p.edge_heads != EdgeHeads::Off && d.rect.y <= p.edge_zone * h && d.rect.w >= p.edge_min_width * w
}

fn in_head(d: &Detection, heads: &[Rect], p: &Params) -> bool {
    let (cx, cy) = d.rect.center();
    d.score >= p.head_face_score
        && heads.iter().any(|h| h.x <= cx && cx <= h.x + h.w && h.y <= cy && cy <= h.y + h.h)
}

/// Assigns a tier and reasons to every detection worth keeping.
///
/// `primary` are YuNet detections after [`cross_nms`], `verifier` the RetinaFace ones and `heads`
/// the head regions of detected people (empty without a person model), all in the coordinates of
/// the `size` (width, height) analysis frame. Primary detections come first in the result, then
/// verifier-only ones.
#[must_use]
pub fn classify(
    primary: &[Detection],
    verifier: &[Detection],
    heads: &[Rect],
    size: (f32, f32),
    p: &Params,
) -> Vec<Detection> {
    let edge_tier = match p.edge_heads {
        EdgeHeads::Mask => Tier::Probable,
        EdgeHeads::Off | EdgeHeads::Review => Tier::Weak,
    };
    let mut used = vec![false; verifier.len()];
    let mut out = Vec::new();
    for d in primary {
        let matched: Vec<usize> =
            (0..verifier.len()).filter(|&j| d.rect.iou(verifier[j].rect) >= p.verifier_agree_iou).collect();
        let agree = !matched.is_empty();
        let geometry = landmarks_plausible(d.rect, d.landmarks.as_ref());
        let (mut edge_head, mut person_head) = (false, false);
        let tier = if d.score >= p.probable_score && geometry && agree {
            Tier::Confirmed
        } else if (d.score >= p.confirm_score && geometry) || (d.score >= p.probable_score && agree) {
            Tier::Probable
        } else if in_head(d, heads, p) {
            person_head = true;
            Tier::Probable
        } else if d.score >= p.edge_primary_score && top_edge_head(d, size, p) {
            edge_head = true;
            edge_tier
        } else if d.score >= p.weak_score {
            Tier::Weak
        } else {
            continue;
        };
        // A dropped primary must not claim the verifier's box, or a confident verifier-only face
        // under a faint primary would vanish.
        for j in matched {
            used[j] = true;
        }
        let reasons = [
            (Reason::NoVerifier, !agree),
            (Reason::BadGeometry, !geometry),
            (Reason::Edge, d.rect.touches_edge(size.0, size.1, 0.01)),
            (Reason::EdgePartial, edge_head),
            (Reason::PersonHead, person_head),
        ]
        .into_iter()
        .filter_map(|(r, on)| on.then_some(r))
        .collect();
        out.push(Detection { tier: Some(tier), reasons, ..d.clone() });
    }
    for (v, _) in verifier.iter().zip(&used).filter(|(_, used)| !**used) {
        let (tier, reasons) = if v.score >= p.verifier_alone_score {
            (Tier::Probable, vec![Reason::VerifierOnly])
        } else if in_head(v, heads, p) {
            (Tier::Probable, vec![Reason::VerifierOnly, Reason::PersonHead])
        } else if v.score >= p.edge_verifier_score && top_edge_head(v, size, p) {
            (edge_tier, vec![Reason::VerifierOnly, Reason::EdgePartial])
        } else {
            continue;
        };
        out.push(Detection { tier: Some(tier), reasons, ..v.clone() });
    }
    out
}

#[cfg(test)]
mod tests {
    use anon_core::{Landmarks, Rect, Source};

    use super::*;

    const SIZE: (f32, f32) = (640.0, 360.0);

    fn face(x: f32, y: f32, score: f32) -> Detection {
        let lm: Landmarks = [[13.0, 20.0], [27.0, 20.0], [20.0, 28.0], [15.0, 35.0], [25.0, 35.0]];
        let landmarks = lm.map(|[a, b]| [a + x, b + y]);
        Detection::new(Rect::new(x, y, 40.0, 48.0), score, Some(landmarks), Source::Yunet)
    }

    fn verifier(x: f32, y: f32, w: f32, score: f32) -> Detection {
        Detection::new(Rect::new(x, y, w, w * 1.2), score, None, Source::RetinaFace)
    }

    #[test]
    fn agreement_confirms_and_strong_primary_alone_is_probable() {
        let p = Params::default();
        let out = classify(
            &[face(100.0, 100.0, 0.6), face(300.0, 100.0, 0.9)],
            &[verifier(100.0, 100.0, 40.0, 0.8)],
            &[],
            SIZE,
            &p,
        );
        assert_eq!(out[0].tier, Some(Tier::Confirmed));
        assert!(out[0].reasons.is_empty());
        assert_eq!(out[1].tier, Some(Tier::Probable));
        assert_eq!(out[1].reasons, vec![Reason::NoVerifier]);
    }

    #[test]
    fn a_dropped_primary_does_not_hide_a_confident_verifier() {
        let out = classify(
            &[face(100.0, 100.0, 0.3)],
            &[verifier(100.0, 100.0, 40.0, 0.97)],
            &[],
            SIZE,
            &Params::default(),
        );
        assert_eq!(out.len(), 1);
        assert_eq!(
            (out[0].tier, out[0].reasons.as_slice()),
            (Some(Tier::Probable), &[Reason::VerifierOnly][..])
        );
    }

    #[test]
    fn agreement_without_face_shaped_landmarks_is_probable() {
        let p = Params::default();
        let mut profile = face(100.0, 100.0, 0.6);
        profile.landmarks = None;
        let mut alone = face(300.0, 100.0, 0.6);
        alone.landmarks = None;
        let out = classify(&[profile, alone], &[verifier(100.0, 100.0, 40.0, 0.8)], &[], SIZE, &p);
        assert_eq!((out[0].tier, out[0].reasons.clone()), (Some(Tier::Probable), vec![Reason::BadGeometry]));
        assert_eq!(out[1].tier, Some(Tier::Weak), "without the verifier it stays weak");
    }

    #[test]
    fn verifier_alone_needs_a_very_high_score() {
        let p = Params::default();
        let out = classify(
            &[],
            &[verifier(10.0, 100.0, 40.0, 0.97), verifier(300.0, 100.0, 40.0, 0.8)],
            &[],
            SIZE,
            &p,
        );
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].tier, out[0].reasons.clone()), (Some(Tier::Probable), vec![Reason::VerifierOnly]));
    }

    #[test]
    fn edge_heads_follow_the_mode() {
        let mut head = face(200.0, 0.0, 0.4);
        head.rect.w = 120.0;
        head.landmarks = None;
        for (mode, expected) in [
            (EdgeHeads::Off, None),
            (EdgeHeads::Review, Some(Tier::Weak)),
            (EdgeHeads::Mask, Some(Tier::Probable)),
        ] {
            let p = Params { edge_heads: mode, ..Params::default() };
            let out = classify(std::slice::from_ref(&head), &[], &[], SIZE, &p);
            assert_eq!(out.first().and_then(|d| d.tier), expected, "{mode:?}");
        }
        let p = Params { edge_heads: EdgeHeads::Mask, ..Params::default() };
        let reasons = classify(&[head], &[], &[], SIZE, &p).remove(0).reasons;
        assert_eq!(reasons, vec![Reason::NoVerifier, Reason::BadGeometry, Reason::Edge, Reason::EdgePartial]);
    }

    #[test]
    fn faces_in_a_person_head_are_masked_on_either_detector_alone() {
        let p = Params::default();
        let heads = [Rect::new(90.0, 90.0, 80.0, 80.0)];
        let mut tiny = face(100.0, 100.0, 0.55);
        tiny.landmarks = None;
        let mut elsewhere = face(400.0, 100.0, 0.55);
        elsewhere.landmarks = None;
        let faint = face(110.0, 110.0, p.head_face_score - 0.1);
        let out = classify(&[tiny, elsewhere, faint], &[verifier(300.0, 10.0, 20.0, 0.6)], &heads, SIZE, &p);
        assert_eq!(out.len(), 2, "the faint face is dropped and the verifier outside heads ignored");
        assert_eq!(out[0].tier, Some(Tier::Probable));
        assert!(out[0].reasons.contains(&Reason::PersonHead));
        assert_eq!(out[1].tier, Some(Tier::Weak), "outside every head it stays weak");
        let out = classify(&[], &[verifier(100.0, 100.0, 20.0, 0.6)], &heads, SIZE, &p);
        assert_eq!(
            (out[0].tier, out[0].reasons.as_slice()),
            (Some(Tier::Probable), &[Reason::VerifierOnly, Reason::PersonHead][..])
        );
    }

    #[test]
    fn cross_pass_nms_keeps_the_stronger_duplicate() {
        let kept = cross_nms(&[face(100.0, 100.0, 0.6), face(102.0, 101.0, 0.9)], 0.4);
        assert_eq!(kept.len(), 1);
        assert!((kept[0].score - 0.9).abs() < 1e-6);
    }
}
