# Phase 3 — Model Training & Evaluation Results (Verified)

Source: `phase3_out/comparison_metrics.json`, `phase3_out/env_versions.json`, `phase3_out/plots/dataset_stats.json`, `exp_b_results.csv`, `exp_c_results.csv`.

## Training Environment & Configuration

- **Hardware:** Google Colab `Tesla T4` GPU (`torch 2.14.1+cu130`, `ultralytics 8.4.251`, `opencv 4.14.0`, `numpy 2.4.6`)
- **Base model:** `yolo11n.pt` (exported weights: **5.25 MB** each)
- **Dataset split (`seed=42`):** `848 train` / `152 val` / `500 held-out test` (`168 seen groups`, `332 unseen groups`)
- **Shared hyperparameters:** `epochs=40`, `imgsz=640`, `batch=16`, `fliplr=0.5`, `flipud=0.5`, `hsv_h=0.0`, `hsv_s=0.0`, `hsv_v=0.0`, `mixup=0.0`, `copy_paste=0.0`, `mosaic=0.5`, `close_mosaic=10`
- **Training wall time:** Exp B = `441 s` (~7.4 min), Exp C = `502 s` (~8.4 min)

## Full Comparison: Exp A vs Exp B vs Exp C

| Experiment | Subset | Images | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|
| **A: OpenCV baseline** *(class-agnostic)* | `test_all` | 500 | 0.4419 | 0.4675 | 0.4543 | — | — |
| **B: Single-image YOLO11n** | `test_all` | 500 | 0.9529 | 0.9386 | 0.9457 | 0.9668 | **0.7125** |
| **C: Reference-aware YOLO11n** | `test_all` | 500 | **0.9777** | **0.9791** | **0.9784** | **0.9829** | 0.7042 |
| **B: Single-image YOLO11n** | `test_seen` | 168 | 0.9541 | 0.9253 | 0.9395 | 0.9650 | 0.7219 |
| **C: Reference-aware YOLO11n** | `test_seen` | 168 | **0.9684** | **0.9726** | **0.9705** | **0.9839** | **0.7269** |
| **B: Single-image YOLO11n** | `test_unseen` | 332 | 0.9531 | 0.9475 | 0.9503 | 0.9709 | **0.7115** |
| **C: Reference-aware YOLO11n** | `test_unseen` | 332 | **0.9814** | **0.9849** | **0.9831** | **0.9873** | 0.6974 |

## Per-Class AP@0.5 (Why Reference-Aware Wins)

| Class | Exp B `test_all` | Exp C `test_all` | Delta | Exp B `test_unseen` | Exp C `test_unseen` | Delta |
|---|---:|---:|---:|---:|---:|---:|
| `open` | 0.9724 | **0.9829** | +0.0105 | 0.9715 | **0.9884** | +0.0169 |
| `short` | 0.9100 | **0.9699** | **+0.0599** | 0.8933 | **0.9641** | **+0.0708** |
| `mousebite` | 0.9814 | **0.9825** | +0.0011 | **0.9894** | 0.9885 | -0.0009 |
| `spur` | 0.9674 | **0.9862** | +0.0188 | 0.9841 | **0.9967** | +0.0126 |
| `copper` | 0.9829 | **0.9891** | +0.0062 | 0.9930 | **0.9988** | +0.0058 |
| `pin-hole` | 0.9864 | **0.9867** | +0.0003 | **0.9939** | 0.9872 | -0.0067 |

## Key Findings & Honest Limitations

1. **Biggest win (`short` circuits):** Without a reference, a `short` looks very similar to a normal copper bridge. Adding the golden reference lifted `short` AP@0.5 by **+6.0 pts overall** and **+7.1 pts on strictly unseen boards**.
2. **Faster convergence:** After epoch 1, Exp C already reached `val mAP@0.5 = 0.582` vs Exp B's `0.335`.
3. **Model size & GPU speed:** Both models are **5.25 MB** and run at **~3.8 ms inference** (~7.4 ms pre+inf+post) on a Tesla T4.
4. **Honest trade-off (`mAP@0.5:0.95`):** Exp C beat Exp B strongly on P/R/F1/`mAP@0.5`, while scoring slightly lower on strict `mAP@0.5:0.95` (`0.7042` vs `0.7125` on `test_all`, driven by `copper`/`pin-hole` tight-box IoU thresholds; `short` improved on both). Linear warping during alignment can soften 1 px edges slightly.
5. **Data edge case caught:** `dataset_stats.json` reported **4 `trainval` tiles** with `NCC < 0.70` (min `0.0`), while all 500 `test` tiles passed (`min 0.7937`). Likely sparse/low-variance tiles where zero-mean NCC loses signal.
