"""Experiment A — Traditional OpenCV baseline (class-agnostic defect localization).

Pipeline:
    Aligned Test & Ref -> |Test - Ref| -> Threshold -> Morphological Open (suppress
    1-2 px edge halos from JPEG/sub-pixel shift) -> Dilate (merge split fragments)
    -> Connected Components -> Filter tiny/huge blobs -> Candidate bounding boxes.

Honest limitation: This baseline ONLY localizes regions that differ from the reference;
it does NOT classify defects into the 6 DeepPCB classes (open, short, mousebite, spur,
copper, pin-hole). We evaluate it using class-agnostic Precision, Recall, and F1 at IoU>=0.5.
"""

from __future__ import annotations

import cv2
import numpy as np


def detect_diff_candidates(
    ref_gray: np.ndarray,
    aligned_gray: np.ndarray,
    diff_threshold: int = 80,
    open_kernel: int = 5,
    dilate_kernel: int = 5,
    min_area: int = 30,
    pad_px: int = 4,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Return candidate (x1, y1, x2, y2) boxes and the cleaned binary defect mask."""
    h, w = ref_gray.shape
    diff = cv2.absdiff(aligned_gray, ref_gray)

    # 1. Binary threshold removes minor JPEG compression artifacts.
    _, mask = cv2.threshold(diff, diff_threshold, 255, cv2.THRESH_BINARY)

    # 2. Morphological opening (erode -> dilate) removes thin 1-2 px edge halos.
    if open_kernel >= 3:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    # 3. Light dilation reconnects broken defect fragments belonging to one defect.
    if dilate_kernel >= 3:
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_kernel, dilate_kernel))
        mask = cv2.dilate(mask, k_dilate, iterations=1)

    # 4. Connected components -> bounding boxes.
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes: list[tuple[int, int, int, int]] = []
    for label_id in range(1, num_labels):  # skip background (0)
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        x1 = max(0, x - pad_px)
        y1 = max(0, y - pad_px)
        x2 = min(w, x + bw + pad_px)
        y2 = min(h, y + bh + pad_px)
        boxes.append((x1, y1, x2, y2))

    return boxes, mask


def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union (IoU) between two (x1, y1, x2, y2) boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def match_boxes_greedy(
    pred_boxes: list[tuple[int, int, int, int]],
    gt_boxes: list[tuple[int, int, int, int]],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int]:
    """Greedy 1-to-1 matching between predicted and ground-truth boxes.

    Returns (true_positives, false_positives, false_negatives).
    """
    matched_gt: set[int] = set()
    tp = 0
    for pb in pred_boxes:
        best_iou = 0.0
        best_gt_idx = -1
        for gi, gb in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = compute_iou(pb, gb)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gi
        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            tp += 1
            matched_gt.add(best_gt_idx)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn
