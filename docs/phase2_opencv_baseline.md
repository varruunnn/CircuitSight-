# Phase 2 — Alignment & OpenCV Baseline (Exp A) Results (Verified)

Source: `phase2_out/opencv_baseline_metrics.json`, evaluated on official DeepPCB `test.txt` (500 pairs).

## Alignment Verification

- Synthetic perturbation (`+12 px`, `-8 px`, `2.5°` rotation): NCC recovered from **0.208 → 0.951** via `orb+ecc`.
- Across all 500 official test pairs: NCC **min = 0.7937**, **median = 0.9697**, **max = 0.9950** (100% passed the `0.70` alignment quality gate).
- Average runtime (alignment + baseline): **90.71 ms / image** on Colab CPU.

## Experiment A Metrics (Class-Agnostic, IoU ≥ 0.5)

Parameters: `diff_threshold=80`, `open_kernel=5`, `dilate_kernel=5`, `min_area=30`, `pad_px=4`.

| Subset | Images | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 500 | 1,468 | 1,854 | 1,672 | 0.4419 | 0.4675 | 0.4543 |
| **Seen groups** | 168 | 481 | 527 | 564 | 0.4772 | 0.4603 | 0.4686 |
| **Unseen groups** | 332 | 987 | 1,327 | 1,108 | 0.4265 | 0.4711 | 0.4477 |

## Why F1 Is 0.4543 Despite High Visual Recall

1. **Box tightness mismatch:** OpenCV boxes tightly hug changed pixels, while DeepPCB ground-truth boxes include context padding (median `35×33 px`), causing many true hits to fall below `IoU=0.5` (counted as both FP and FN).
2. **Border/edge false positives:** Minor alignment shifts along frame borders trigger extra candidate blobs (visible in `group50600`).
3. **No classification:** Traditional `absdiff` cannot classify the 6 defect types.
