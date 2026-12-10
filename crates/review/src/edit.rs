//! Reviewer edits to a mask log, applied over a range of frames.

use anon_core::{MaskEntry, MaskLog, Tier};

/// One reviewer action over the frames `from..=to` (log indices, in either order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Edit {
    /// Adds a box `[x0, y0, x1, y1]` (full-resolution corners, as in the mask log) as one new track.
    Add { from: usize, to: usize, rect: [i32; 4] },
    /// Removes every mask of `track` (a false positive, or a box to redraw).
    Remove { from: usize, to: usize, track: u64 },
    /// Removes every mask.
    Clear { from: usize, to: usize },
}

/// Why an edit was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EditError {
    #[error("frame {index} is outside the log ({len} frames)")]
    OutOfRange { index: usize, len: usize },
    #[error("box {rect:?} is empty or outside the {width}x{height} frame")]
    BadRect { rect: [i32; 4], width: u32, height: u32 },
}

/// Applies `edit` to `log` for a `width` x `height` video; returns the log indices that changed.
///
/// Added boxes are clipped to the frame, marked [`Tier::Confirmed`] and get a track id above every
/// id in the log, so they can be removed again as one track.
///
/// # Errors
/// [`EditError`] for a range outside the log or a box that does not overlap the frame.
pub fn apply(log: &mut MaskLog, edit: &Edit, (width, height): (u32, u32)) -> Result<Vec<usize>, EditError> {
    let (from, to) = match *edit {
        Edit::Add { from, to, .. } | Edit::Remove { from, to, .. } | Edit::Clear { from, to } => {
            (from.min(to), from.max(to))
        }
    };
    let len = log.frames.len();
    if let Some(&index) = [from, to].iter().find(|&&i| i >= len) {
        return Err(EditError::OutOfRange { index, len });
    }
    let mut changed = Vec::new();
    match *edit {
        Edit::Add { rect, .. } => {
            let clipped = clip(rect, width, height).ok_or(EditError::BadRect { rect, width, height })?;
            let track = next_track(log_tracks(&log.frames));
            for (offset, frame) in log.frames[from..=to].iter_mut().enumerate() {
                frame.masks.push(MaskEntry(
                    clipped[0],
                    clipped[1],
                    clipped[2],
                    clipped[3],
                    Tier::Confirmed,
                    track,
                ));
                changed.push(from + offset);
            }
        }
        Edit::Remove { track, .. } => {
            for (offset, frame) in log.frames[from..=to].iter_mut().enumerate() {
                let before = frame.masks.len();
                frame.masks.retain(|m| m.5 != track);
                if frame.masks.len() != before {
                    changed.push(from + offset);
                }
            }
        }
        Edit::Clear { .. } => {
            for (offset, frame) in log.frames[from..=to].iter_mut().enumerate() {
                if !frame.masks.is_empty() {
                    frame.masks.clear();
                    changed.push(from + offset);
                }
            }
        }
    }
    Ok(changed)
}

fn log_tracks(frames: &[anon_core::FrameLog]) -> impl Iterator<Item = u64> + '_ {
    frames.iter().flat_map(|f| f.masks.iter().map(|m| m.5))
}

fn next_track(ids: impl Iterator<Item = u64>) -> u64 {
    ids.max().map_or(1, |m| m.saturating_add(1))
}

/// Orders and clips corners `[x0, y0, x1, y1]` to the frame; `None` if nothing is left.
fn clip([ax, ay, bx, by]: [i32; 4], width: u32, height: u32) -> Option<[i32; 4]> {
    let (fw, fh) = (i32::try_from(width).ok()?, i32::try_from(height).ok()?);
    let (x0, y0) = (ax.min(bx).max(0), ay.min(by).max(0));
    let (x1, y1) = (ax.max(bx).min(fw), ay.max(by).min(fh));
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1, y1])
}

#[cfg(test)]
mod tests {
    use anon_core::FrameLog;

    use super::*;

    fn log(frames: usize) -> MaskLog {
        let frame = |i: usize| FrameLog {
            i: i as u64,
            pts: i as i64 * 40,
            masks: vec![MaskEntry(10, 10, 30, 30, Tier::Probable, 4)],
            flags: vec![],
            weak: vec![],
            motion: 0.0,
            sharpness: 0.0,
        };
        MaskLog { time_base: 0.001, frames: (0..frames).map(frame).collect() }
    }

    #[test]
    fn add_clips_and_uses_a_fresh_track() {
        let mut l = log(5);
        let changed =
            apply(&mut l, &Edit::Add { from: 3, to: 1, rect: [15, 140, -5, 90] }, (100, 100)).expect("valid");
        assert_eq!(changed, vec![1, 2, 3]);
        assert_eq!(l.frames[2].masks[1], MaskEntry(0, 90, 15, 100, Tier::Confirmed, 5));
        assert_eq!(l.frames[0].masks.len(), 1);
        assert_eq!(l.frames[4].masks.len(), 1);
    }

    #[test]
    fn remove_drops_one_track_in_range() {
        let mut l = log(4);
        apply(&mut l, &Edit::Add { from: 0, to: 3, rect: [50, 50, 60, 60] }, (100, 100)).expect("valid");
        let changed = apply(&mut l, &Edit::Remove { from: 1, to: 2, track: 4 }, (100, 100)).expect("valid");
        assert_eq!(changed, vec![1, 2]);
        assert_eq!(l.frames[1].masks.iter().map(|m| m.5).collect::<Vec<_>>(), vec![5]);
        assert_eq!(l.frames[0].masks.len(), 2);
    }

    #[test]
    fn clear_reports_only_frames_that_had_masks() {
        let mut l = log(3);
        l.frames[1].masks.clear();
        assert_eq!(apply(&mut l, &Edit::Clear { from: 0, to: 2 }, (100, 100)), Ok(vec![0, 2]));
        assert!(l.frames.iter().all(|f| f.masks.is_empty()));
    }

    #[test]
    fn bad_edits_are_refused_without_changes() {
        let mut l = log(3);
        let before = l.clone();
        assert_eq!(
            apply(&mut l, &Edit::Clear { from: 0, to: 3 }, (100, 100)),
            Err(EditError::OutOfRange { index: 3, len: 3 })
        );
        assert!(matches!(
            apply(&mut l, &Edit::Add { from: 0, to: 0, rect: [200, 0, 210, 10] }, (100, 100)),
            Err(EditError::BadRect { .. })
        ));
        assert_eq!(l, before);
    }
}
