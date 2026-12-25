"""Secure local image & PDF storage helpers.

Security properties:
- Validates actual image bytes via OpenCV (never trusts file extensions alone).
- Enforces upload byte-size limit.
- Generates random UUID filenames (never uses user-supplied filenames on disk).
- Blocks path traversal via resolved-path prefix check.
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import cv2
import numpy as np

from backend.config import settings


def _ensure_within_root(root: Path, candidate: Path) -> Path:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    try:
        resolved_candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError("Invalid storage path (path traversal blocked).") from exc
    return resolved_candidate


def decode_and_validate_image(raw_bytes: bytes, max_bytes: int | None = None) -> np.ndarray:
    """Validate byte size and decode image contents into a BGR/grayscale ndarray."""
    limit = max_bytes if max_bytes is not None else settings.max_upload_bytes
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > limit:
        raise ValueError(f"Uploaded file exceeds size limit of {limit // (1024 * 1024)} MB.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise ValueError("Uploaded file is not a valid readable image.")
    return img


def save_image_array(img: np.ndarray, subdir: str, root: Path | None = None) -> tuple[str, str, int, int]:
    """Encode ndarray as PNG, save with UUID filename, return (rel_key, sha256, width, height)."""
    base = (root or settings.storage_dir).resolve()
    target_dir = _ensure_within_root(base, base / subdir)
    target_dir.mkdir(parents=True, exist_ok=True)

    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    data = encoded.tobytes()
    digest = hashlib.sha256(data).hexdigest()

    filename = f"{uuid.uuid4().hex}.png"
    full_path = _ensure_within_root(base, target_dir / filename)
    full_path.write_bytes(data)

    h, w = img.shape[:2]
    rel_key = f"{subdir}/{filename}".replace("\\", "/")
    return rel_key, digest, int(w), int(h)


def resolve_storage_path(rel_key: str, root: Path | None = None) -> Path:
    """Safely resolve a stored relative key back to an absolute path inside storage."""
    if not rel_key or rel_key.startswith(("/", "\\")) or ".." in Path(rel_key).parts:
        raise ValueError("Invalid storage key.")
    base = (root or settings.storage_dir).resolve()
    path = _ensure_within_root(base, base / rel_key)
    if not path.is_file():
        raise FileNotFoundError(f"Stored file not found: {rel_key}")
    return path


def load_image_from_storage(rel_key: str, root: Path | None = None) -> np.ndarray:
    """Safely load a stored image file into an OpenCV ndarray."""
    path = resolve_storage_path(rel_key, root=root)
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Could not decode stored image: {rel_key}")
    return img


def save_pdf_bytes(pdf_bytes: bytes, root: Path | None = None) -> str:
    """Save generated PDF report bytes and return its relative storage key."""
    base = (root or settings.storage_dir).resolve()
    target_dir = _ensure_within_root(base, base / "reports")
    target_dir.mkdir(parents=True, exist_ok=True)

    filename = f"report_{uuid.uuid4().hex}.pdf"
    full_path = _ensure_within_root(base, target_dir / filename)
    full_path.write_bytes(pdf_bytes)
    return f"reports/{filename}"
