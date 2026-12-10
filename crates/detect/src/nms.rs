//! Greedy non-maximum suppression, as OpenCV's `cv::dnn::NMSBoxes`.

use anon_core::Rect;

/// Returns the indices of the boxes kept, highest score first.
///
/// Boxes scoring at or below `score_threshold` are dropped; a box is suppressed when its IoU with
/// an already kept box exceeds `iou_threshold`. At most `top_k` candidates are considered
/// (0 means all). Ties keep their input order, as OpenCV's stable sort does.
#[must_use]
pub fn nms(
    boxes: &[Rect],
    scores: &[f32],
    score_threshold: f32,
    iou_threshold: f32,
    top_k: usize,
) -> Vec<usize> {
    let mut order: Vec<usize> =
        (0..boxes.len().min(scores.len())).filter(|&i| scores[i] > score_threshold).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    if top_k > 0 {
        order.truncate(top_k);
    }
    let mut kept: Vec<usize> = Vec::new();
    for i in order {
        if kept.iter().all(|&k| boxes[i].iou(boxes[k]) <= iou_threshold) {
            kept.push(i);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_overlaps_and_low_scores() {
        let boxes = [
            Rect::new(0.0, 0.0, 10.0, 10.0),
            Rect::new(1.0, 1.0, 10.0, 10.0),
            Rect::new(50.0, 50.0, 10.0, 10.0),
            Rect::new(80.0, 80.0, 10.0, 10.0),
        ];
        let scores = [0.8, 0.9, 0.7, 0.2];
        assert_eq!(nms(&boxes, &scores, 0.3, 0.3, 0), vec![1, 2]);
        assert_eq!(nms(&boxes, &scores, 0.3, 0.3, 1), vec![1]);
    }
}
