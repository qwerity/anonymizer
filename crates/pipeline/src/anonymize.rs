//! Single-decode anonymization pass.
//!
//! Frames are buffered between keyframes (at most `interval_max` of them). At each keyframe the
//! detectors run once; existing tracks are carried forward through the buffer with optical flow,
//! and faces first seen at the new keyframe are tracked backwards through it, so a face is never
//! exposed in the frames before its first detection.

use std::collections::BTreeSet;
use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

use anon_core::{Detection, Flag, FrameLog, MaskEntry, Params, Reason, Rect, Tier, WeakEntry};
use anon_detect::{Persons, RetinaFace, YuNet};
use anon_imgproc::{Bgr, resize_area};
use anon_track::{Pyramid, propagate};
use anon_video::{Decoder, Encoder};
use serde::Serialize;

use crate::heads::search;
use crate::render::encoder_like;
use crate::{Gate, Models, PipelineError, Signals, StageTimer, classify, cross_nms, obscure, round};

/// IoU at which a detection continues an existing track.
const MATCH_IOU: f32 = 0.2;
/// IoU above which detections from the two resolutions are duplicates.
const CROSS_PASS_IOU: f32 = 0.4;
/// Detector score floor; fusion decides what is a face.
const YUNET_THRESHOLD: f32 = 0.3;
const VERIFIER_THRESHOLD: f32 = 0.5;
/// Person score floor; low because a missed person can hide a face, and an extra head region only
/// costs one small detection.
const PERSON_THRESHOLD: f32 = 0.25;

/// Counters and the per-frame log of one pass.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AnonymizeResult {
    /// One entry per frame.
    #[serde(skip)]
    pub log: Vec<FrameLog>,
    /// Frames the detectors ran on.
    pub keyframes: u64,
    pub frames: u64,
    pub wall_s: f64,
    /// Analysis frame size (width, height).
    pub analysis_size: (u32, u32),
    /// Where the detectors ran, e.g. `CoreML` or `CPU`.
    pub backend: &'static str,
    /// Head regions searched for faces; zero without a person model.
    pub head_regions: u64,
}

/// One buffered frame with its analysis data and the masks assigned to it.
struct Item {
    index: u64,
    pts: i64,
    full: Bgr,
    small: Bgr,
    pyramid: Pyramid,
    signals: Signals,
    masks: Vec<Assigned>,
    flags: BTreeSet<Flag>,
    weak: Vec<WeakEntry>,
}

/// A mask in source pixels, before padding.
struct Assigned {
    rect: Rect,
    pad: f32,
    tier: Tier,
    id: u64,
}

/// A face hypothesis carried across frames, in analysis coordinates.
#[derive(Debug, Clone)]
struct Track {
    rect: Rect,
    tier: Tier,
    reasons: Vec<Reason>,
    id: u64,
    since_det: u32,
    missed_keyframes: u32,
}

/// Padding rules for masks, copied out of [`Params`] so they can be applied while tracks are borrowed.
#[derive(Debug, Clone, Copy)]
struct Padding {
    pad: f32,
    edge_pad: f32,
    growth: f32,
    scale: f32,
}

impl Padding {
    /// Adds the mask of track `t` at `rect` (analysis coordinates) to `item`; uncertainty grows
    /// with the frames `since` the last detection.
    fn assign(self, item: &mut Item, t: &Track, rect: Rect, since: u32) {
        let edge = t.tier == Tier::Probable && t.reasons.contains(&Reason::EdgePartial);
        #[expect(clippy::cast_precision_loss, reason = "frame counts within a window are small")]
        let pad = if edge { self.edge_pad } else { self.pad } + self.growth * since as f32;
        item.masks.push(Assigned { rect: rect.scaled(self.scale, self.scale), pad, tier: t.tier, id: t.id });
        if t.tier == Tier::Probable {
            item.flags.insert(Flag::ProbableFace);
        }
    }
}

fn tier_of(d: &Detection) -> Tier {
    d.tier.unwrap_or(Tier::Weak)
}

/// Index of the still-unmatched track that overlaps `rect` most, if the overlap is enough to match.
fn best_track(tracks: &[Track], unmatched: &[bool], rect: Rect) -> Option<usize> {
    tracks
        .iter()
        .enumerate()
        .filter(|(j, _)| unmatched[*j])
        .map(|(j, t)| (rect.iou(t.rect), j))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|(iou, _)| *iou >= MATCH_IOU)
        .map(|(_, j)| j)
}

/// Matches a keyframe's detections to `tracks` and returns the masked-tier detections that start
/// new tracks. Tracks nobody matched coast, and are dropped after `coast_keyframes` misses.
///
/// A weak detection keeps an existing track alive when it scores at least `weak_score` and is weak
/// because of the face's pose or the frame edge: its landmarks are not frontal (profile, looking
/// down) or it is cut off. This is hysteresis: a face must be masked-tier to start a track, but
/// the same face turning away keeps it going. Weak detections never start a track or raise its
/// tier, and weak hits with frontal landmarks but no verifier (the usual shape of pareidolia on
/// round machine parts) do not count.
fn match_detections(
    tracks: &mut Vec<Track>,
    mut masked: Vec<Detection>,
    weak: &[Detection],
    p: &Params,
) -> Vec<Detection> {
    let mut unmatched = vec![true; tracks.len()];
    masked.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut new = Vec::new();
    for d in masked {
        match best_track(tracks, &unmatched, d.rect) {
            Some(j) => {
                let t = &mut tracks[j];
                (t.rect, t.since_det, t.missed_keyframes) = (d.rect, 0, 0);
                if tier_of(&d) >= t.tier {
                    (t.tier, t.reasons) = (tier_of(&d), d.reasons.clone());
                }
                unmatched[j] = false;
            }
            None => new.push(d),
        }
    }
    let pose =
        |d: &&Detection| d.reasons.iter().any(|r| matches!(r, Reason::BadGeometry | Reason::EdgePartial));
    let mut weak: Vec<&Detection> = weak.iter().filter(|d| d.score >= p.weak_score).filter(pose).collect();
    weak.sort_by(|a, b| b.score.total_cmp(&a.score));
    for d in weak {
        if let Some(j) = best_track(tracks, &unmatched, d.rect) {
            let t = &mut tracks[j];
            (t.rect, t.since_det, t.missed_keyframes) = (d.rect, 0, 0);
            unmatched[j] = false;
        }
    }
    for (t, missed) in tracks.iter_mut().zip(&unmatched) {
        if *missed {
            t.missed_keyframes += 1;
        }
    }
    tracks.retain(|t| t.missed_keyframes <= p.coast_keyframes);
    new
}

struct Anonymizer<'a> {
    p: &'a Params,
    full: (u32, u32),
    analysis: (u32, u32),
    padding: Padding,
    yunet: YuNet,
    retinaface: RetinaFace,
    persons: Option<Persons>,
    head_regions: u64,
    tracks: Vec<Track>,
    next_id: u64,
    keyframes: u64,
    recent_weak: bool,
    timer: &'a mut StageTimer,
}

impl Anonymizer<'_> {
    /// Primary detector (plus the periodic 2x pass) and verifier, then fusion.
    fn detect(&mut self, item: &Item) -> Result<Vec<Detection>, PipelineError> {
        let mut dets = self.timer.time("detect_primary", || self.yunet.detect(&item.small))?;
        if self.p.hires_every > 0 && self.keyframes.is_multiple_of(u64::from(self.p.hires_every)) {
            let (aw, ah) = self.analysis;
            let hi = self.timer.time("detect_hires", || -> Result<_, PipelineError> {
                let big = resize_area(&item.full, aw * 2, ah * 2)?;
                Ok(self.yunet.detect(&big)?)
            })?;
            dets.extend(hi.iter().map(|d| d.scaled(0.5, 0.5)));
        }
        let mut verifier = self.timer.time("detect_verifier", || self.retinaface.detect(&item.small))?;
        let heads = if let Some(persons) = &mut self.persons {
            let people = self.timer.time("detect_persons", || persons.detect(&item.full))?;
            let (yunet, retinaface) = (&mut self.yunet, &mut self.retinaface);
            let found = self.timer.time("detect_heads", || search(&item.full, &people, yunet, retinaface))?;
            let k = 1.0 / self.padding.scale;
            dets.extend(found.primary.iter().map(|d| d.scaled(k, k)));
            verifier.extend(found.verifier.iter().map(|d| d.scaled(k, k)));
            self.head_regions += found.regions.len() as u64;
            found.regions.iter().map(|r| r.scaled(k, k)).collect()
        } else {
            Vec::new()
        };
        #[expect(clippy::cast_precision_loss, reason = "frame sizes are far below 2^24")]
        let size = (self.analysis.0 as f32, self.analysis.1 as f32);
        let out = self
            .timer
            .time("fusion", || classify(&cross_nms(&dets, CROSS_PASS_IOU), &verifier, &heads, size, self.p));
        self.keyframes += 1;
        Ok(out)
    }

    /// Moves every track through the window, assigning masks to `buf[1..]`.
    fn carry_forward(&mut self, buf: &mut [Item], next: Option<&Item>, cut: bool) {
        let results: Vec<(Vec<Rect>, usize)> = {
            let mut seq: Vec<&Pyramid> = buf.iter().map(|it| &it.pyramid).collect();
            if let Some(n) = next.filter(|_| !cut) {
                seq.push(&n.pyramid);
            }
            self.tracks.iter().map(|t| propagate(&seq, t.rect)).collect()
        };
        let padding = self.padding;
        for (t, (boxes, lost)) in self.tracks.iter_mut().zip(results) {
            for (k, rect) in boxes.iter().take(buf.len().saturating_sub(1)).enumerate() {
                t.since_det += 1;
                let since = t.since_det;
                padding.assign(&mut buf[k + 1], t, *rect, since);
                if lost > 0 {
                    buf[k + 1].flags.insert(Flag::TrackingUnreliable);
                }
            }
            if let Some(last) = boxes.last() {
                t.rect = *last;
                if boxes.len() == buf.len() {
                    t.since_det += 1;
                }
            }
        }
    }

    /// Matches detections to tracks; returns the masked-tier ones that start new tracks.
    fn match_tracks(&mut self, masked: Vec<Detection>, weak: &[Detection]) -> Vec<Detection> {
        match_detections(&mut self.tracks, masked, weak, self.p)
    }

    /// Starts a track for a new detection and carries it backwards through the window.
    fn backfill(&mut self, buf: &mut [Item], next: &Item, d: &Detection, cut: bool) -> Track {
        let t = Track {
            rect: d.rect,
            tier: tier_of(d),
            reasons: d.reasons.clone(),
            id: self.next_id,
            since_det: 0,
            missed_keyframes: 0,
        };
        self.next_id += 1;
        if !buf.is_empty() && !cut {
            let boxes = {
                let seq: Vec<&Pyramid> =
                    std::iter::once(&next.pyramid).chain(buf.iter().rev().map(|it| &it.pyramid)).collect();
                propagate(&seq, d.rect).0
            };
            for (k, (item, rect)) in buf.iter_mut().rev().zip(boxes).enumerate() {
                self.padding.assign(item, &t, rect, u32::try_from(k + 1).unwrap_or(u32::MAX));
                item.flags.insert(Flag::Backfilled);
            }
        }
        t
    }

    /// Finishes the frames in `buf` using keyframe `next` (`None` at the end of the stream).
    fn close_window(&mut self, buf: &mut [Item], next: Option<&mut Item>) -> Result<(), PipelineError> {
        let cut = next.as_ref().is_some_and(|n| n.signals.scene_cut);
        let started = Instant::now();
        self.carry_forward(buf, next.as_deref(), cut);
        let mut track_time = started.elapsed();
        let Some(next) = next else {
            self.timer.add("track", track_time);
            return Ok(());
        };
        if cut {
            self.tracks.clear();
        }
        let dets = self.detect(next)?;
        let (weak, masked): (Vec<Detection>, Vec<Detection>) =
            dets.into_iter().partition(|d| !tier_of(d).is_masked());
        let started = Instant::now();
        let new = self.match_tracks(masked, &weak);
        for d in &new {
            let t = self.backfill(buf, next, d, cut);
            self.tracks.push(t);
        }
        track_time += started.elapsed();
        self.timer.add("track", track_time);
        for t in &self.tracks {
            self.padding.assign(next, t, t.rect, t.since_det);
            if t.missed_keyframes > 0 {
                next.flags.insert(Flag::CoastingTrack);
            }
        }
        let scale = self.padding.scale;
        next.weak = weak
            .iter()
            .map(|d| {
                let r = d.rect.scaled(scale, scale);
                #[expect(clippy::cast_possible_truncation, reason = "rounding pixel values for the log")]
                let round1 = |v: f32| round(f64::from(v), 1) as f32;
                WeakEntry {
                    rect: [r.x, r.y, r.w, r.h].map(round1),
                    score: d.score,
                    reasons: d.reasons.clone(),
                }
            })
            .collect();
        if !weak.is_empty() {
            next.flags.insert(Flag::WeakFace);
        }
        self.recent_weak = !weak.is_empty();
        Ok(())
    }

    /// Adaptive keyframe spacing: short while faces, motion or uncertainty are present.
    fn interval(&self, signals: &Signals) -> u64 {
        if self.p.dense {
            return 1;
        }
        let busy = signals.motion > self.p.motion_busy || !self.tracks.is_empty() || self.recent_weak;
        u64::from(if busy { self.p.interval_min } else { self.p.interval_max })
    }

    /// Masks, encodes and logs finished frames.
    fn emit(
        &mut self,
        buf: Vec<Item>,
        encoder: &mut Encoder,
        log: &mut Vec<FrameLog>,
    ) -> Result<(), PipelineError> {
        let (w, h) = self.full;
        for mut item in buf {
            let regions: Vec<[i32; 4]> = item.masks.iter().map(|m| m.rect.padded(m.pad, w, h)).collect();
            self.timer.time("render", || obscure(&mut item.full, &regions))?;
            self.timer.time("encode", || encoder.write(item.pts, &item.full))?;
            log.push(FrameLog {
                i: item.index,
                pts: item.pts,
                masks: regions
                    .iter()
                    .zip(&item.masks)
                    .map(|(r, m)| MaskEntry(r[0], r[1], r[2], r[3], m.tier, m.id))
                    .collect(),
                flags: item.flags.into_iter().collect(),
                weak: item.weak,
                #[expect(clippy::cast_possible_truncation, reason = "rounding for the log")]
                motion: round(f64::from(item.signals.motion), 2) as f32,
                #[expect(clippy::cast_possible_truncation, reason = "rounding for the log")]
                sharpness: round(f64::from(item.signals.sharpness), 1) as f32,
            });
        }
        Ok(())
    }
}

/// Analysis height for `analysis_width`, kept even and in proportion to the source.
fn analysis_height(full: (u32, u32), analysis_width: u32) -> u32 {
    let h = f64::from(full.1) * f64::from(analysis_width) / f64::from(full.0) / 2.0;
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a small positive size")]
    let even = (h.round_ties_even() as u32 * 2).max(2);
    even
}

/// Anonymizes `src` into `out_video` and returns the per-frame mask log and counters, calling
/// `progress` with the number of frames decoded so far after each frame.
/// When it returns [`ControlFlow::Break`], the run stops and `out_video` is left incomplete.
///
/// # Errors
/// Video, detector or image errors, or [`PipelineError::Cancelled`].
pub fn anonymize_with_progress(
    src: &Path,
    out_video: &Path,
    p: &Params,
    models: &Models,
    timer: &mut StageTimer,
    progress: &dyn Fn(u64) -> ControlFlow<()>,
) -> Result<AnonymizeResult, PipelineError> {
    let started = Instant::now();
    let mut decoder = Decoder::open(src)?;
    let full = decoder.size();
    let mut encoder = encoder_like(&decoder, out_video, &p.encoder, p.crf)?;
    let analysis = (p.analysis_width, analysis_height(full, p.analysis_width));
    #[expect(clippy::cast_precision_loss, reason = "frame sizes are far below 2^24")]
    let scale = full.0 as f32 / analysis.0 as f32;
    let mut an = Anonymizer {
        p,
        full,
        analysis,
        padding: Padding { pad: p.pad, edge_pad: p.edge_pad, growth: p.uncertainty_growth, scale },
        yunet: YuNet::load(&models.yunet, models.backend, YUNET_THRESHOLD)?,
        retinaface: RetinaFace::load(&models.retinaface, models.backend, VERIFIER_THRESHOLD)?,
        persons: models
            .persons
            .as_deref()
            .map(|model| Persons::load(model, models.backend, PERSON_THRESHOLD))
            .transpose()?,
        head_regions: 0,
        tracks: Vec::new(),
        next_id: 0,
        keyframes: 0,
        recent_weak: false,
        timer,
    };
    let mut gate = Gate::new(p.scene_cut, p.cut_motion);
    let mut log = Vec::new();
    let mut buf: Vec<Item> = Vec::new();
    let (mut index, mut last_key) = (0_u64, 0_u64);
    while let Some(frame) = an.timer.time("decode", || decoder.next()) {
        let frame = frame?;
        let mut item = an.timer.time("gate", || -> Result<Item, PipelineError> {
            let small = resize_area(&frame.image, analysis.0, analysis.1)?;
            let gray = small.to_gray();
            let signals = gate.measure(&gray)?;
            Ok(Item {
                index,
                pts: frame.pts,
                full: frame.image,
                small,
                pyramid: Pyramid::new(&gray),
                signals,
                masks: Vec::new(),
                flags: BTreeSet::new(),
                weak: Vec::new(),
            })
        })?;
        index += 1;
        if progress(index).is_break() {
            return Err(PipelineError::Cancelled);
        }
        if buf.is_empty() {
            an.close_window(&mut [], Some(&mut item))?;
            buf.push(item);
        } else if item.signals.scene_cut || item.index - last_key >= an.interval(&item.signals) {
            an.close_window(&mut buf, Some(&mut item))?;
            last_key = item.index;
            let done = std::mem::replace(&mut buf, vec![item]);
            an.emit(done, &mut encoder, &mut log)?;
        } else {
            buf.push(item);
        }
    }
    an.close_window(&mut buf, None)?;
    let (keyframes, head_regions) = (an.keyframes, an.head_regions);
    let backend = an.yunet.backend().name();
    an.emit(buf, &mut encoder, &mut log)?;
    an.timer.time("encode", || encoder.finish())?;
    let frames = log.len() as u64;
    Ok(AnonymizeResult {
        log,
        keyframes,
        frames,
        wall_s: round(started.elapsed().as_secs_f64(), 2),
        analysis_size: analysis,
        backend,
        head_regions,
    })
}

#[cfg(test)]
mod tests {
    use anon_core::Source;

    use super::*;

    #[test]
    fn analysis_height_is_even_and_proportional() {
        assert_eq!(analysis_height((1920, 1080), 640), 360);
        assert_eq!(analysis_height((1280, 720), 640), 360);
        assert_eq!(analysis_height((1440, 1080), 640), 480);
        assert_eq!(analysis_height((1000, 3), 640), 2);
    }

    fn track(x: f32, tier: Tier) -> Track {
        let rect = Rect::new(x, 50.0, 60.0, 60.0);
        Track { rect, tier, reasons: Vec::new(), id: 1, since_det: 3, missed_keyframes: 1 }
    }

    fn detection(x: f32, score: f32, tier: Option<Tier>) -> Detection {
        let mut d = Detection::new(Rect::new(x, 52.0, 60.0, 60.0), score, None, Source::Yunet);
        d.tier = tier;
        d.reasons = vec![Reason::NoVerifier, Reason::BadGeometry];
        d
    }

    #[test]
    fn a_weak_detection_keeps_its_track_alive_without_raising_it() {
        let p = Params::default();
        let mut tracks = vec![track(100.0, Tier::Probable)];
        let new = match_detections(&mut tracks, Vec::new(), &[detection(104.0, 0.7, None)], &p);
        assert!(new.is_empty());
        assert_eq!(tracks.len(), 1);
        let t = &tracks[0];
        assert_eq!((t.missed_keyframes, t.since_det, t.tier), (0, 0, Tier::Probable));
        assert!((t.rect.x - 104.0).abs() < 1e-6);
    }

    #[test]
    fn weak_detections_never_start_tracks_and_low_scores_do_not_count() {
        let p = Params::default();
        let mut tracks = vec![track(100.0, Tier::Probable)];
        let weak = [detection(104.0, p.weak_score - 0.1, None), detection(400.0, 0.9, None)];
        let new = match_detections(&mut tracks, Vec::new(), &weak, &p);
        assert!(new.is_empty());
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].missed_keyframes, 2, "the low-scoring overlap does not refresh it");
    }

    #[test]
    fn a_weak_frontal_detection_without_verifier_does_not_keep_a_track() {
        let p = Params::default();
        let mut tracks = vec![track(100.0, Tier::Probable)];
        let mut frontal = detection(104.0, 0.75, None);
        frontal.reasons = vec![Reason::NoVerifier];
        match_detections(&mut tracks, Vec::new(), &[frontal], &p);
        assert_eq!(tracks[0].missed_keyframes, 2);
    }

    #[test]
    fn masked_detections_claim_tracks_before_weak_ones() {
        let p = Params::default();
        let mut tracks = vec![track(100.0, Tier::Probable)];
        let masked = vec![detection(102.0, 0.9, Some(Tier::Confirmed))];
        let new = match_detections(&mut tracks, masked, &[detection(106.0, 0.95, None)], &p);
        assert!(new.is_empty());
        assert_eq!(tracks[0].tier, Tier::Confirmed);
        assert!((tracks[0].rect.x - 102.0).abs() < 1e-6);
    }
}
