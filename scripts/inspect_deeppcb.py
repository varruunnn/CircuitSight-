"""Inspect and validate the official DeepPCB dataset.

Usage (local or Google Colab):
    python scripts/inspect_deeppcb.py --data-root data/DeepPCB/PCBData --out-dir data/eda

What it checks:
1. Reads trainval.txt and test.txt (prints raw sample lines so nothing is assumed).
2. Resolves template (*_temp.jpg), test (*_test.jpg), and annotation (*.txt) paths.
3. Validates image readability, resolution, channels, and pixel intensity values.
4. Parses bounding boxes (x1 y1 x2 y2 class_id) and flags malformed/out-of-bounds boxes.
5. Computes class distribution, bounding box sizes, and group overlap (leakage check).
6. Saves summary JSON plus EDA figures (class distribution, bbox sizes, sample overlay grid).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

# NOTE: Always verify IDs 5 and 6 against the cloned DeepPCB README.md!
DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "background",
    1: "open",
    2: "short",
    3: "mousebite",
    4: "spur",
    5: "copper",  # spurious copper (verify vs pin-hole in README.md)
    6: "pin-hole",
}


def resolve_pair_paths(data_root: Path, img_rel: str, ann_rel: str) -> tuple[Path, Path, Path]:
    """Resolve template, test, and annotation paths from a DeepPCB split line."""
    img_path = data_root / img_rel
    ann_path = data_root / ann_rel

    # DeepPCB split files typically list ".../00041000.jpg" without _temp/_test suffix.
    stem = img_path.stem
    if stem.endswith("_test"):
        base = stem[: -len("_test")]
    elif stem.endswith("_temp"):
        base = stem[: -len("_temp")]
    else:
        base = stem

    temp_path = img_path.with_name(f"{base}_temp{img_path.suffix}")
    test_path = img_path.with_name(f"{base}_test{img_path.suffix}")
    return temp_path, test_path, ann_path


def extract_group_name(img_rel: str) -> str:
    """Extract top-level board group folder (e.g., 'group00041')."""
    parts = Path(img_rel).parts
    return parts[0] if parts else "unknown"


def inspect_split(
    data_root: Path,
    split_file: Path,
    split_name: str,
) -> dict[str, Any]:
    """Inspect all pairs and annotations referenced by one split file."""
    lines = [
        line.strip()
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"\n=== Split: {split_name} ({len(lines)} lines) ===")
    for sample_line in lines[:3]:
        print(f"  sample line: {sample_line}")

    class_counts: Counter[int] = Counter()
    resolutions: Counter[tuple[int, int]] = Counter()
    group_counts: Counter[str] = Counter()
    bboxes_wh: list[tuple[int, int, int]] = []  # (width, height, class_id)
    valid_records: list[dict[str, Any]] = []
    issues: list[str] = []
    unique_pixel_samples: list[int] = []
    objects_per_image: list[int] = []
    ann_file_count = 0

    for idx, line in enumerate(lines):
        tokens = line.split()
        if len(tokens) != 2:
            issues.append(f"{split_name}[{idx}]: expected 2 tokens, got {tokens}")
            continue

        img_rel, ann_rel = tokens
        temp_path, test_path, ann_path = resolve_pair_paths(data_root, img_rel, ann_rel)

        missing = [str(p) for p in (temp_path, test_path, ann_path) if not p.exists()]
        if missing:
            issues.append(f"{split_name}[{idx}]: missing files -> {missing}")
            continue

        temp_img = cv2.imread(str(temp_path), cv2.IMREAD_UNCHANGED)
        test_img = cv2.imread(str(test_path), cv2.IMREAD_UNCHANGED)
        if temp_img is None or test_img is None:
            issues.append(f"{split_name}[{idx}]: unreadable image {temp_path} or {test_path}")
            continue

        th, tw = temp_img.shape[:2]
        eh, ew = test_img.shape[:2]
        resolutions[(tw, th)] += 1
        if (tw, th) != (ew, eh):
            issues.append(f"{split_name}[{idx}]: shape mismatch temp={(tw, th)} test={(ew, eh)}")

        if idx < 20:
            gray = test_img if test_img.ndim == 2 else cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
            unique_pixel_samples.append(int(np.unique(gray).size))

        boxes: list[tuple[int, int, int, int, int]] = []
        ann_lines = [
            row.strip()
            for row in ann_path.read_text(encoding="utf-8").splitlines()
            if row.strip()
        ]
        ann_file_count += 1
        for line_no, row in enumerate(ann_lines, start=1):
            parts = row.split()
            if len(parts) != 5:
                issues.append(f"{ann_path.name}:{line_no}: expected 5 values, got '{row}'")
                continue
            try:
                x1, y1, x2, y2, cls_id = map(int, parts)
            except ValueError:
                issues.append(f"{ann_path.name}:{line_no}: non-integer value '{row}'")
                continue

            if x2 <= x1 or y2 <= y1:
                issues.append(f"{ann_path.name}:{line_no}: invalid box ({x1},{y1},{x2},{y2})")
                continue
            if x1 < 0 or y1 < 0 or x2 > ew or y2 > eh:
                issues.append(
                    f"{ann_path.name}:{line_no}: out-of-bounds ({x1},{y1},{x2},{y2}) for ({ew},{eh})"
                )
                continue

            class_counts[cls_id] += 1
            bboxes_wh.append((x2 - x1, y2 - y1, cls_id))
            boxes.append((x1, y1, x2, y2, cls_id))

        objects_per_image.append(len(boxes))
        group = extract_group_name(img_rel)
        group_counts[group] += 1

        valid_records.append(
            {
                "group": group,
                "temp_path": str(temp_path),
                "test_path": str(test_path),
                "ann_path": str(ann_path),
                "boxes": boxes,
                "shape": (eh, ew),
            }
        )

    return {
        "split_name": split_name,
        "listed_pairs": len(lines),
        "valid_pairs": len(valid_records),
        "annotation_files": ann_file_count,
        "total_objects": int(sum(class_counts.values())),
        "objects_per_image": {
            "min": int(min(objects_per_image)) if objects_per_image else 0,
            "max": int(max(objects_per_image)) if objects_per_image else 0,
            "mean": round(float(np.mean(objects_per_image)), 2) if objects_per_image else 0.0,
        },
        "class_counts": {str(k): int(v) for k, v in sorted(class_counts.items())},
        "resolutions": {f"{w}x{h}": int(v) for (w, h), v in resolutions.items()},
        "groups": dict(sorted(group_counts.items())),
        "avg_unique_gray_levels_sample20": (
            round(float(np.mean(unique_pixel_samples)), 1) if unique_pixel_samples else 0.0
        ),
        "issues_count": len(issues),
        "issues_preview": issues[:15],
        "bboxes_wh": bboxes_wh,
        "valid_records": valid_records,
    }


def save_class_distribution_plot(
    train_counts: dict[str, int],
    test_counts: dict[str, int],
    class_names: dict[int, str],
    out_path: Path,
) -> None:
    """Save grouped bar chart of defect counts across trainval and test."""
    all_ids = sorted({int(k) for k in train_counts} | {int(k) for k in test_counts})
    labels = [f"{i}: {class_names.get(i, 'unknown')}" for i in all_ids]
    train_vals = [train_counts.get(str(i), 0) for i in all_ids]
    test_vals = [test_counts.get(str(i), 0) for i in all_ids]

    x = np.arange(len(all_ids))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width / 2, train_vals, width, label="trainval", color="#2563eb")
    b2 = ax.bar(x + width / 2, test_vals, width, label="test", color="#ea580c")
    ax.set_title("DeepPCB Defect Class Distribution")
    ax.set_xlabel("Class ID & Name (verify IDs 5-6 vs README.md)")
    ax.set_ylabel("Annotated Objects")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_bbox_size_plot(bboxes_wh: list[tuple[int, int, int]], out_path: Path) -> None:
    """Save scatter + histogram of bounding box width/height in pixels."""
    if not bboxes_wh:
        return

    widths = np.array([b[0] for b in bboxes_wh])
    heights = np.array([b[1] for b in bboxes_wh])
    areas = widths * heights

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(widths, heights, alpha=0.2, s=10, color="#0f766e")
    axes[0].set_title("Bounding Box Width vs Height (px)")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Height (px)")
    axes[0].grid(alpha=0.25)

    axes[1].hist(areas, bins=40, color="#7c3aed", alpha=0.8)
    axes[1].set_title("Bounding Box Area Distribution (px^2)")
    axes[1].set_xlabel("Area (px^2)")
    axes[1].set_ylabel("Count")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_sample_pairs_grid(
    records: list[dict[str, Any]],
    class_names: dict[int, str],
    out_path: Path,
    num_samples: int = 4,
    seed: int = 42,
) -> None:
    """Plot template, test with boxes, and |test - template| diff for sample pairs."""
    if not records:
        return

    rng = random.Random(seed)
    chosen = rng.sample(records, k=min(num_samples, len(records)))

    fig, axes = plt.subplots(len(chosen), 3, figsize=(12, 3.8 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    palette = {
        1: (239, 68, 68),
        2: (249, 115, 22),
        3: (234, 179, 8),
        4: (34, 197, 94),
        5: (59, 130, 246),
        6: (168, 85, 247),
    }

    for row_idx, rec in enumerate(chosen):
        temp_gray = cv2.imread(rec["temp_path"], cv2.IMREAD_GRAYSCALE)
        test_gray = cv2.imread(rec["test_path"], cv2.IMREAD_GRAYSCALE)
        diff = cv2.absdiff(test_gray, temp_gray)

        test_vis = cv2.cvtColor(test_gray, cv2.COLOR_GRAY2RGB)
        for x1, y1, x2, y2, cls_id in rec["boxes"]:
            color = palette.get(cls_id, (255, 0, 0))
            cv2.rectangle(test_vis, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_id}:{class_names.get(cls_id, '?')}"
            cv2.putText(
                test_vis,
                label,
                (x1, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        stem = Path(rec["test_path"]).stem
        axes[row_idx, 0].imshow(temp_gray, cmap="gray")
        axes[row_idx, 0].set_title(f"{rec['group']} / {stem} (Template)")
        axes[row_idx, 1].imshow(test_vis)
        axes[row_idx, 1].set_title(f"Test + GT Boxes ({len(rec['boxes'])} defects)")
        axes[row_idx, 2].imshow(diff, cmap="inferno")
        axes[row_idx, 2].set_title("|Test - Template| (Abs Diff)")

        for col in range(3):
            axes[row_idx, col].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect official DeepPCB dataset.")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to PCBData folder")
    parser.add_argument("--out-dir", type=Path, default=Path("data/eda"), help="Output folder")
    parser.add_argument("--samples", type=int, default=4, help="Number of visual samples")
    args = parser.parse_args()

    data_root: Path = args.data_root
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_split = data_root / "trainval.txt"
    test_split = data_root / "test.txt"
    if not train_split.exists() or not test_split.exists():
        raise FileNotFoundError(
            f"Expected trainval.txt and test.txt inside {data_root}. Found: "
            f"{[p.name for p in data_root.glob('*')][:15]}"
        )

    train_info = inspect_split(data_root, train_split, "trainval")
    test_info = inspect_split(data_root, test_split, "test")

    # Data leakage check: do the same board groups appear in both trainval and test?
    train_groups = set(train_info["groups"].keys())
    test_groups = set(test_info["groups"].keys())
    overlap_groups = sorted(train_groups & test_groups)

    all_bboxes = train_info["bboxes_wh"] + test_info["bboxes_wh"]
    widths = [b[0] for b in all_bboxes]
    heights = [b[1] for b in all_bboxes]
    areas = [b[0] * b[1] for b in all_bboxes]

    summary = {
        "data_root": str(data_root),
        "total_valid_pairs": train_info["valid_pairs"] + test_info["valid_pairs"],
        "total_objects": train_info["total_objects"] + test_info["total_objects"],
        "trainval": {
            k: v for k, v in train_info.items() if k not in ("bboxes_wh", "valid_records")
        },
        "test": {
            k: v for k, v in test_info.items() if k not in ("bboxes_wh", "valid_records")
        },
        "group_leakage_check": {
            "trainval_groups": sorted(train_groups),
            "test_groups": sorted(test_groups),
            "overlapping_groups": overlap_groups,
            "num_overlapping_groups": len(overlap_groups),
        },
        "bbox_stats_px": {
            "width_min_median_max": [
                int(min(widths)),
                round(float(np.median(widths)), 1),
                int(max(widths)),
            ]
            if widths
            else [],
            "height_min_median_max": [
                int(min(heights)),
                round(float(np.median(heights)), 1),
                int(max(heights)),
            ]
            if heights
            else [],
            "area_min_median_max": [
                int(min(areas)),
                round(float(np.median(areas)), 1),
                int(max(areas)),
            ]
            if areas
            else [],
        },
        "class_names_assumption": {str(k): v for k, v in DEFAULT_CLASS_NAMES.items()},
    }

    report_path = out_dir / "eda_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_class_distribution_plot(
        train_info["class_counts"],
        test_info["class_counts"],
        DEFAULT_CLASS_NAMES,
        out_dir / "class_distribution.png",
    )
    save_bbox_size_plot(all_bboxes, out_dir / "bbox_sizes.png")
    save_sample_pairs_grid(
        train_info["valid_records"],
        DEFAULT_CLASS_NAMES,
        out_dir / "sample_pairs.png",
        num_samples=args.samples,
    )

    print("\n=== SUMMARY ===")
    print(f"Total valid pairs : {summary['total_valid_pairs']}")
    print(f"Total objects     : {summary['total_objects']}")
    print(f"Trainval groups   : {len(train_groups)} -> {sorted(train_groups)}")
    print(f"Test groups       : {len(test_groups)} -> {sorted(test_groups)}")
    print(f"Overlapping groups: {len(overlap_groups)} -> {overlap_groups}")
    print(f"Trainval issues   : {train_info['issues_count']}")
    print(f"Test issues       : {test_info['issues_count']}")
    print(f"BBox W (min/med/max): {summary['bbox_stats_px']['width_min_median_max']}")
    print(f"BBox H (min/med/max): {summary['bbox_stats_px']['height_min_median_max']}")
    print(f"\nSaved report & plots to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
