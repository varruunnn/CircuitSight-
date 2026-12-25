"""Shared dataset constants used identically in Colab training and local inference."""

from __future__ import annotations

# DeepPCB raw annotation IDs (1..6) verified visually on sample_pairs.png
RAW_CLASS_NAMES: dict[int, str] = {
    1: "open",
    2: "short",
    3: "mousebite",
    4: "spur",
    5: "copper",
    6: "pin-hole",
}

# Zero-indexed YOLO class IDs (0..5)
YOLO_CLASS_NAMES: list[str] = [
    "open",       # 0 (raw 1)
    "short",      # 1 (raw 2)
    "mousebite",  # 2 (raw 3)
    "spur",       # 3 (raw 4)
    "copper",     # 4 (raw 5)
    "pin-hole",   # 5 (raw 6)
]

# Groups appearing in both trainval.txt and test.txt (168 test pairs)
SEEN_TEST_GROUPS: frozenset[str] = frozenset(
    {
        "group00041",
        "group13000",
        "group20085",
        "group44000",
        "group50600",
        "group77000",
        "group92000",
    }
)

# Groups appearing ONLY in test.txt (332 test pairs — unseen board layouts)
UNSEEN_TEST_GROUPS: frozenset[str] = frozenset(
    {
        "group12000",
        "group12100",
        "group12300",
        "group90100",
    }
)

EXPECTED_IMAGE_SIZE = (640, 640)  # (width, height)
