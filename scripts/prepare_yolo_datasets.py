"""Prepare apples-to-apples YOLO datasets for Exp B (single-image) and Exp C (ref-aware).

Usage (Colab or local):
    python scripts/prepare_yolo_datasets.py --data-root /content/DeepPCB/PCBData --out-root /content/datasets

Creates two datasets with identical train/val/test splits (seed=42):
    - single/     : raw *_test.jpg images only (Exp B)
    - ref_aware/  : 3-channel [Ref, Aligned Test, |Diff|] PNGs (Exp C)
                    built using the EXACT SAME ml/preprocessing.py functions
                    used during FastAPI inference (zero training-serving skew).

Official test.txt (500 pairs) is strictly held out and divided into 3 YAML configs:
    - data_all.yaml    (500 test pairs)
    - data_seen.yaml   (168 test pairs from groups shared with trainval)
    - data_unseen.yaml (332 test pairs from strictly unseen board groups)
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Allow importing `ml.*` when executed from repo root or Colab /content
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if "/content" not in sys.path and Path("/content/ml").exists():
    sys.path.insert(0, "/content")

from ml.constants import SEEN_TEST_GROUPS, UNSEEN_TEST_GROUPS, YOLO_CLASS_NAMES  # noqa: E402
from ml.preprocessing import align_test_to_ref, build_reference_aware_image  # noqa: E402


def parse_split_file(data_root: Path, split_file: Path) -> list[dict]:
    """Read a DeepPCB split file into structured sample dicts."""
    items: list[dict] = []
    for line in split_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        img_rel, ann_rel = line.split()
        img_path = data_root / img_rel
        stem = img_path.stem
        temp_path = img_path.with_name(f"{stem}_temp{img_path.suffix}")
        test_path = img_path.with_name(f"{stem}_test{img_path.suffix}")
        ann_path = data_root / ann_rel
        group = Path(img_rel).parts[0]
        items.append(
            {
                "id": f"{group}_{stem}",
                "group": group,
                "temp_path": temp_path,
                "test_path": test_path,
                "ann_path": ann_path,
            }
        )
    return items


def stratified_train_val_split(
    items: list[dict],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Split trainval into train and val while keeping group proportions balanced."""
    rng = random.Random(seed)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_group[item["group"]].append(item)

    train_items: list[dict] = []
    val_items: list[dict] = []
    for group in sorted(by_group.keys()):
        group_items = list(by_group[group])
        rng.shuffle(group_items)
        n_val = max(1, int(round(len(group_items) * val_ratio)))
        val_items.extend(group_items[:n_val])
        train_items.extend(group_items[n_val:])

    return train_items, val_items


def convert_deeppcb_ann_to_yolo(ann_path: Path, img_w: int, img_h: int) -> list[str]:
    """Convert `x1 y1 x2 y2 class_id(1..6)` lines to YOLO normalized format."""
    yolo_lines: list[str] = []
    for row in ann_path.read_text(encoding="utf-8").splitlines():
        row = row.strip()
        if not row:
            continue
        x1, y1, x2, y2, raw_cls = map(int, row.split())
        if raw_cls < 1 or raw_cls > 6:
            raise ValueError(f"Unexpected class ID {raw_cls} in {ann_path}")
        x_center = ((x1 + x2) / 2.0) / img_w
        y_center = ((y1 + y2) / 2.0) / img_h
        width = (x2 - x1) / img_w
        height = (y2 - y1) / img_h
        # Clamp safely into [0, 1]
        x_center = min(max(x_center, 0.0), 1.0)
        y_center = min(max(y_center, 0.0), 1.0)
        width = min(max(width, 0.0), 1.0)
        height = min(max(height, 0.0), 1.0)
        yolo_lines.append(f"{raw_cls - 1} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    return yolo_lines


def write_yaml(yaml_path: Path, dataset_root: Path, test_subdir: str) -> None:
    """Write a minimal Ultralytics dataset YAML config."""
    lines = [
        f"path: {dataset_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"test: images/{test_subdir}",
        f"nc: {len(YOLO_CLASS_NAMES)}",
        "names:",
    ]
    for idx, name in enumerate(YOLO_CLASS_NAMES):
        lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_label_verification_plot(
    img_dir: Path,
    lbl_dir: Path,
    out_path: Path,
    title_prefix: str,
    num_samples: int = 3,
    seed: int = 42,
) -> None:
    """Draw converted YOLO labels back onto images to visually verify conversion."""
    imgs = sorted(img_dir.glob("*"))
    if not imgs:
        return
    chosen = random.Random(seed).sample(imgs, k=min(num_samples, len(imgs)))
    palette = [
        (239, 68, 68),
        (249, 115, 22),
        (234, 179, 8),
        (34, 197, 94),
        (59, 130, 246),
        (168, 85, 247),
    ]

    fig, axes = plt.subplots(1, len(chosen), figsize=(5 * len(chosen), 5))
    if len(chosen) == 1:
        axes = [axes]

    for ax, img_path in zip(axes, chosen):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        count = 0
        if lbl_path.exists():
            for row in lbl_path.read_text(encoding="utf-8").splitlines():
                if not row.strip():
                    continue
                cls_id_s, xc_s, yc_s, bw_s, bh_s = row.split()
                cls_id = int(cls_id_s)
                xc, yc, bw, bh = map(float, (xc_s, yc_s, bw_s, bh_s))
                x1 = int(round((xc - bw / 2.0) * w))
                y1 = int(round((yc - bh / 2.0) * h))
                x2 = int(round((xc + bw / 2.0) * w))
                y2 = int(round((yc + bh / 2.0) * h))
                color = palette[cls_id % len(palette)]
                cv2.rectangle(rgb, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    rgb,
                    YOLO_CLASS_NAMES[cls_id],
                    (x1, max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                count += 1
        ax.imshow(rgb)
        ax.set_title(f"{title_prefix}: {img_path.stem}\n({count} boxes)")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DeepPCB YOLO datasets (Exp B & C).")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to PCBData")
    parser.add_argument("--out-root", type=Path, default=Path("datasets"), help="Output root")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Fraction of trainval for val")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    trainval_items = parse_split_file(args.data_root, args.data_root / "trainval.txt")
    test_items = parse_split_file(args.data_root, args.data_root / "test.txt")
    train_items, val_items = stratified_train_val_split(
        trainval_items, val_ratio=args.val_ratio, seed=args.seed
    )

    test_seen_items = [it for it in test_items if it["group"] in SEEN_TEST_GROUPS]
    test_unseen_items = [it for it in test_items if it["group"] in UNSEEN_TEST_GROUPS]

    print(
        f"Splits -> train: {len(train_items)}, val: {len(val_items)}, "
        f"test_all: {len(test_items)} (seen: {len(test_seen_items)}, unseen: {len(test_unseen_items)})"
    )

    splits = {
        "train": train_items,
        "val": val_items,
        "test_all": test_items,
        "test_seen": test_seen_items,
        "test_unseen": test_unseen_items,
    }

    single_root = args.out_root / "single"
    ref_root = args.out_root / "ref_aware"
    for root in (single_root, ref_root):
        if root.exists():
            shutil.rmtree(root)
        for split_name in splits:
            (root / "images" / split_name).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    # Cache generated images/labels for test_all so test_seen / test_unseen reuse them directly
    alignment_scores: list[float] = []
    unreliable_count = 0

    for split_name in ("train", "val", "test_all"):
        items = splits[split_name]
        print(f"Processing {split_name} ({len(items)} pairs)...")
        for item in items:
            ref_gray = cv2.imread(str(item["temp_path"]), cv2.IMREAD_GRAYSCALE)
            test_gray = cv2.imread(str(item["test_path"]), cv2.IMREAD_GRAYSCALE)
            if ref_gray is None or test_gray is None:
                raise RuntimeError(f"Failed to read {item['id']}")

            h, w = test_gray.shape[:2]
            yolo_lines = convert_deeppcb_ann_to_yolo(item["ann_path"], w, h)
            yolo_text = "\n".join(yolo_lines) + ("\n" if yolo_lines else "")

            # Save Exp B (single-image test only, PNG to avoid extra JPEG loss)
            cv2.imwrite(str(single_root / "images" / split_name / f"{item['id']}.png"), test_gray)
            (single_root / "labels" / split_name / f"{item['id']}.txt").write_text(
                yolo_text, encoding="utf-8"
            )

            # Save Exp C (reference-aware 3-channel composite [Ref, Aligned Test, |Diff|])
            aligned_res = align_test_to_ref(ref_gray, test_gray)
            alignment_scores.append(aligned_res.score)
            if not aligned_res.is_reliable:
                unreliable_count += 1
            composite = build_reference_aware_image(ref_gray, aligned_res.aligned_gray)
            cv2.imwrite(str(ref_root / "images" / split_name / f"{item['id']}.png"), composite)
            (ref_root / "labels" / split_name / f"{item['id']}.txt").write_text(
                yolo_text, encoding="utf-8"
            )

    # Copy test_all entries into test_seen and test_unseen subsets
    for subset_name in ("test_seen", "test_unseen"):
        for item in splits[subset_name]:
            for root in (single_root, ref_root):
                shutil.copy2(
                    root / "images" / "test_all" / f"{item['id']}.png",
                    root / "images" / subset_name / f"{item['id']}.png",
                )
                shutil.copy2(
                    root / "labels" / "test_all" / f"{item['id']}.txt",
                    root / "labels" / subset_name / f"{item['id']}.txt",
                )

    for root in (single_root, ref_root):
        write_yaml(root / "data_all.yaml", root, "test_all")
        write_yaml(root / "data_seen.yaml", root, "test_seen")
        write_yaml(root / "data_unseen.yaml", root, "test_unseen")

    save_label_verification_plot(
        single_root / "images" / "train",
        single_root / "labels" / "train",
        args.out_root / "label_check_single.png",
        "Single",
    )
    save_label_verification_plot(
        ref_root / "images" / "train",
        ref_root / "labels" / "train",
        args.out_root / "label_check_ref_aware.png",
        "Ref-Aware",
    )

    stats = {
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "counts": {k: len(v) for k, v in splits.items()},
        "alignment_unreliable_count": unreliable_count,
        "alignment_ncc_min_median_max": [
            round(float(np.min(alignment_scores)), 4),
            round(float(np.median(alignment_scores)), 4),
            round(float(np.max(alignment_scores)), 4),
        ],
    }
    (args.out_root / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\nDataset preparation complete!")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
