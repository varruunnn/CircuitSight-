"""Unit tests for OpenCV preprocessing, registration, and baseline logic."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ml.opencv_baseline import compute_iou, detect_diff_candidates, match_boxes_greedy
from ml.preprocessing import (
    align_test_to_ref,
    build_reference_aware_image,
    compute_ncc_score,
    validate_pair,
)


def _synthetic_pcb() -> np.ndarray:
    """Create a 256x256 synthetic PCB-like image (black traces on white background)."""
    img = np.full((256, 256), 255, dtype=np.uint8)
    cv2.rectangle(img, (20, 40), (230, 58), 0, -1)
    cv2.rectangle(img, (40, 90), (60, 220), 0, -1)
    cv2.rectangle(img, (110, 90), (220, 110), 0, -1)
    cv2.circle(img, (180, 180), 22, 0, -1)
    return img


def test_validate_pair_dimension_mismatch():
    a = _synthetic_pcb()
    b = cv2.resize(a, (128, 128))
    with pytest.raises(ValueError, match="dimension mismatch"):
        validate_pair(a, b)


def test_validate_pair_rejects_blank_image():
    a = _synthetic_pcb()
    blank = np.full((256, 256), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="blank"):
        validate_pair(a, blank)


def test_align_recovers_small_shift():
    ref = _synthetic_pcb()
    shift_m = np.float32([[1, 0, 6], [0, 1, -5]])
    shifted = cv2.warpAffine(ref, shift_m, (256, 256), borderMode=cv2.BORDER_REPLICATE)

    before = compute_ncc_score(ref, shifted)
    res = align_test_to_ref(ref, shifted)
    assert res.score > before
    assert res.is_reliable is True
    assert res.score > 0.90


def test_alignment_gate_rejects_unrelated_board():
    ref = _synthetic_pcb()
    other = np.full((256, 256), 255, dtype=np.uint8)
    cv2.circle(other, (80, 80), 60, 0, -1)
    res = align_test_to_ref(ref, other, min_score=0.70)
    assert res.is_reliable is False


def test_build_reference_aware_image_channels():
    ref = _synthetic_pcb()
    test = ref.copy()
    # Add extra copper blob (ref=255, test=0, diff=255)
    cv2.rectangle(test, (100, 140), (118, 158), 0, -1)
    comp = build_reference_aware_image(ref, test)
    assert comp.shape == (256, 256, 3)
    assert comp.dtype == np.uint8
    assert tuple(comp[148, 108]) == (255, 0, 255)


def test_opencv_baseline_detects_added_copper():
    ref = _synthetic_pcb()
    test = ref.copy()
    cv2.rectangle(test, (100, 140), (120, 160), 0, -1)
    boxes, _mask = detect_diff_candidates(ref, test, pad_px=0)
    assert len(boxes) == 1
    assert compute_iou(boxes[0], (100, 140, 120, 160)) >= 0.5


def test_match_boxes_greedy():
    tp, fp, fn = match_boxes_greedy([(0, 0, 20, 20), (100, 100, 120, 120)], [(0, 0, 20, 20)])
    assert (tp, fp, fn) == (1, 1, 0)
