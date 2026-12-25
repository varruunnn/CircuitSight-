"""Reusable OpenCV preprocessing, registration, and composite-image builder.

CRITICAL: The exact same `build_reference_aware_image()` function MUST be used
during both model training (Colab) and live inference (FastAPI) to avoid
training-serving skew.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class AlignmentResult:
    """Result of aligning a tested PCB image onto its golden reference."""

    aligned_gray: np.ndarray
    method: str
    score: float  # Higher is better: normalized cross-correlation in [-1, 1]
    is_reliable: bool
    message: str


def ensure_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA or grayscale uint8 image to 2D uint8 grayscale."""
    if img is None or img.size == 0:
        raise ValueError("Input image is empty.")
    if img.ndim == 2:
        return img.astype(np.uint8, copy=False)
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {img.shape}")


def validate_pair(ref_img: np.ndarray, test_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate that reference and tested images are usable and match dimensions."""
    ref_gray = ensure_grayscale(ref_img)
    test_gray = ensure_grayscale(test_img)

    if ref_gray.shape != test_gray.shape:
        raise ValueError(
            f"Image dimension mismatch: reference={ref_gray.shape[::-1]}, "
            f"test={test_gray.shape[::-1]}. Upload images of the same resolution."
        )
    h, w = ref_gray.shape
    if h < 128 or w < 128:
        raise ValueError(f"Image too small ({w}x{h}). Minimum supported size is 128x128.")
    if float(np.std(ref_gray)) < 5.0 or float(np.std(test_gray)) < 5.0:
        raise ValueError("One of the images appears nearly blank (very low contrast).")

    return ref_gray, test_gray


def compute_ncc_score(ref_gray: np.ndarray, test_gray: np.ndarray) -> float:
    """Compute zero-mean normalized cross-correlation (NCC) in [-1, 1]."""
    r = ref_gray.astype(np.float32) - float(ref_gray.mean())
    t = test_gray.astype(np.float32) - float(test_gray.mean())
    denom = float(np.linalg.norm(r) * np.linalg.norm(t))
    if denom < 1e-6:
        return 0.0
    return float(np.sum(r * t) / denom)


def _align_with_ecc(ref_gray: np.ndarray, test_gray: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Fine alignment using ECC (translation + rotation = Euclidean motion)."""
    ref_f = ref_gray.astype(np.float32) / 255.0
    test_f = test_gray.astype(np.float32) / 255.0
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
    try:
        cc, warp = cv2.findTransformECC(
            ref_f, test_f, warp, cv2.MOTION_EUCLIDEAN, criteria, None, 5
        )
    except cv2.error:
        return None

    h, w = ref_gray.shape
    aligned = cv2.warpAffine(
        test_gray,
        warp,
        (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned, float(cc)


def _align_with_orb(ref_gray: np.ndarray, test_gray: np.ndarray) -> np.ndarray | None:
    """Coarse alignment using ORB keypoints + RANSAC affine transform (handles larger shifts)."""
    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(ref_gray, None)
    kp2, des2 = orb.detectAndCompute(test_gray, None)
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)[:80]
    if len(matches) < 8:
        return None

    ref_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    test_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    matrix, inliers = cv2.estimateAffinePartial2D(test_pts, ref_pts, method=cv2.RANSAC)
    if matrix is None or inliers is None or int(inliers.sum()) < 6:
        return None

    h, w = ref_gray.shape
    return cv2.warpAffine(test_gray, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def align_test_to_ref(
    ref_gray: np.ndarray,
    test_gray: np.ndarray,
    min_score: float = 0.70,
    already_aligned_threshold: float = 0.96,
) -> AlignmentResult:
    """Align `test_gray` onto `ref_gray` and run an alignment quality gate.

    Strategy (simple & effective for PCB scans):
    1. Measure raw NCC score. If already very well aligned, still run light ECC
       only if it actually improves NCC (prevents warping clean images worse).
    2. Otherwise try ORB coarse alignment (for larger shifts/rotations), then ECC.
    3. Keep whichever candidate achieves the highest NCC score.
    4. Flag/reject if final NCC < `min_score` (likely wrong reference or severe shift).
    """
    best_img = test_gray
    best_score = compute_ncc_score(ref_gray, test_gray)
    best_method = "none"

    # Candidate 1: direct ECC fine alignment
    ecc_out = _align_with_ecc(ref_gray, test_gray)
    if ecc_out is not None:
        ecc_img, _ = ecc_out
        ecc_score = compute_ncc_score(ref_gray, ecc_img)
        if ecc_score > best_score + 0.002:
            best_img, best_score, best_method = ecc_img, ecc_score, "ecc"

    # Candidate 2: ORB coarse -> ECC fine (if not already nearly exact)
    if best_score < already_aligned_threshold:
        orb_img = _align_with_orb(ref_gray, test_gray)
        if orb_img is not None:
            orb_score = compute_ncc_score(ref_gray, orb_img)
            if orb_score > best_score + 0.002:
                best_img, best_score, best_method = orb_img, orb_score, "orb"
            ecc_after_orb = _align_with_ecc(ref_gray, orb_img)
            if ecc_after_orb is not None:
                refined_img, _ = ecc_after_orb
                refined_score = compute_ncc_score(ref_gray, refined_img)
                if refined_score > best_score + 0.002:
                    best_img, best_score, best_method = refined_img, refined_score, "orb+ecc"

    is_reliable = best_score >= min_score
    if is_reliable:
        message = f"Aligned using '{best_method}' (NCC={best_score:.4f})."
    else:
        message = (
            f"Alignment quality too low (NCC={best_score:.4f} < {min_score:.2f}). "
            "Check that you selected the correct product/revision golden reference."
        )

    return AlignmentResult(
        aligned_gray=best_img,
        method=best_method,
        score=best_score,
        is_reliable=is_reliable,
        message=message,
    )


def compute_abs_diff(ref_gray: np.ndarray, aligned_gray: np.ndarray) -> np.ndarray:
    """Compute pixel-wise absolute difference map |Test - Ref| (uint8 grayscale)."""
    return cv2.absdiff(aligned_gray, ref_gray)


def build_reference_aware_image(ref_gray: np.ndarray, aligned_gray: np.ndarray) -> np.ndarray:
    """Build 3-channel uint8 composite input for the reference-aware detector.

    Channel layout (BGR order when saved with cv2.imwrite / loaded with cv2.imread):
      - Channel 0: Golden Reference (grayscale)
      - Channel 1: Aligned Tested image (grayscale)
      - Channel 2: Absolute Difference |Aligned Test - Reference|

    Why this works: A standard 3-channel detector backbone can process all three
    signals in one tensor without changing the architecture. Note: since these
    channels are NOT natural RGB colors, we train directly on this representation
    and validate performance experimentally against the single-image baseline.
    """
    diff = compute_abs_diff(ref_gray, aligned_gray)
    return cv2.merge([ref_gray, aligned_gray, diff])
