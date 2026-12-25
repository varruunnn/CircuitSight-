"""Shared inference pipeline used by the FastAPI backend.

Reuses the EXACT SAME preprocessing functions from `ml/preprocessing.py` as
training (Colab) so there is zero training-serving skew.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ml.constants import YOLO_CLASS_NAMES
from ml.preprocessing import (
    align_test_to_ref,
    build_reference_aware_image,
    compute_abs_diff,
    validate_pair,
)

# BGR colors for drawing detected defect boxes cleanly on OpenCV images
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "open": (68, 68, 239),       # red
    "short": (22, 115, 249),     # orange
    "mousebite": (8, 179, 234),  # amber
    "spur": (94, 197, 34),       # green
    "copper": (246, 130, 59),    # blue
    "pin-hole": (247, 85, 168),  # purple
}


@dataclass(frozen=True)
class DefectPrediction:
    """Single detected defect bounding box."""

    defect_class: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class InspectionInferenceOutput:
    """Complete result produced for one (reference, test) PCB pair."""

    status: str  # "completed" or "alignment_failed"
    alignment_method: str
    alignment_score: float
    alignment_message: str
    inference_ms: float
    aligned_gray: np.ndarray
    diff_gray: np.ndarray
    annotated_bgr: np.ndarray
    defects: list[DefectPrediction] = field(default_factory=list)


def draw_predictions(base_gray: np.ndarray, defects: list[DefectPrediction]) -> np.ndarray:
    """Render clean bounding boxes and confidence labels onto a BGR copy of the board."""
    vis = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)
    for d in defects:
        color = CLASS_COLORS_BGR.get(d.defect_class, (0, 0, 255))
        x1, y1, x2, y2 = int(round(d.x1)), int(round(d.y1)), int(round(d.x2)), int(round(d.y2))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{d.defect_class} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 2, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


class ReferenceAwareDetector:
    """Wraps a trained reference-aware YOLO11n model loaded ONCE into memory."""

    def __init__(self, weights_path: Path, device: str = "cpu") -> None:
        from ultralytics import YOLO

        if not weights_path.exists():
            raise FileNotFoundError(f"Model weights not found at: {weights_path}")
        self.weights_path = weights_path
        self.device = device
        self.model = YOLO(str(weights_path))

    def inspect_pair(
        self,
        ref_img: np.ndarray,
        test_img: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        min_alignment_ncc: float = 0.70,
    ) -> InspectionInferenceOutput:
        """Run validation, alignment, quality gate, composite build, and detection."""
        ref_gray, test_gray = validate_pair(ref_img, test_img)

        t0 = time.perf_counter()
        align_res = align_test_to_ref(ref_gray, test_gray, min_score=min_alignment_ncc)
        diff_gray = compute_abs_diff(ref_gray, align_res.aligned_gray)

        # Alignment quality gate: reject unreliable pairs instead of hallucinating defects.
        if not align_res.is_reliable:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            annotated = cv2.cvtColor(align_res.aligned_gray, cv2.COLOR_GRAY2BGR)
            return InspectionInferenceOutput(
                status="alignment_failed",
                alignment_method=align_res.method,
                alignment_score=round(align_res.score, 4),
                alignment_message=align_res.message,
                inference_ms=round(elapsed_ms, 2),
                aligned_gray=align_res.aligned_gray,
                diff_gray=diff_gray,
                annotated_bgr=annotated,
                defects=[],
            )

        composite_bgr = build_reference_aware_image(ref_gray, align_res.aligned_gray)
        results = self.model.predict(
            source=composite_bgr,
            imgsz=640,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        defects: list[DefectPrediction] = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
                cls_name = (
                    YOLO_CLASS_NAMES[cls_id]
                    if 0 <= cls_id < len(YOLO_CLASS_NAMES)
                    else str(cls_id)
                )
                defects.append(
                    DefectPrediction(
                        defect_class=cls_name,
                        confidence=round(float(conf), 4),
                        x1=round(float(x1), 2),
                        y1=round(float(y1), 2),
                        x2=round(float(x2), 2),
                        y2=round(float(y2), 2),
                    )
                )

        # Sort highest confidence first for clean display and reporting.
        defects.sort(key=lambda d: d.confidence, reverse=True)
        annotated = draw_predictions(align_res.aligned_gray, defects)

        return InspectionInferenceOutput(
            status="completed",
            alignment_method=align_res.method,
            alignment_score=round(align_res.score, 4),
            alignment_message=align_res.message,
            inference_ms=round(elapsed_ms, 2),
            aligned_gray=align_res.aligned_gray,
            diff_gray=diff_gray,
            annotated_bgr=annotated,
            defects=defects,
        )
