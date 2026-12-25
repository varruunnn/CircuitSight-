# DeepPCB Dataset Analysis Summary (Verified)

Source: official `tangsanli5201/DeepPCB` repository, inspected with `scripts/inspect_deeppcb.py` (`eda_report.json`).

## Key Counts

| Metric | `trainval` | `test` | Total |
|---|---:|---:|---:|
| Valid image pairs | 1,000 | 500 | **1,500** |
| Annotation files | 1,000 | 500 | **1,500** |
| Annotated defects | 6,873 | 3,140 | **10,013** |
| Defects per image (min / mean / max) | 1 / 6.87 / 15 | 2 / 6.28 / 13 | — |
| Resolution | 640×640 (all) | 640×640 (all) | 640×640 |
| Parsing/box issues | 0 | 0 | **0** |

## Verified Class Mapping & Counts

Visually verified against `sample_pairs.png` (note: **copper = dark/black**, **substrate = white**):

| Raw ID | YOLO ID | Class Name | Visual Meaning | `trainval` | `test` |
|---:|---:|---|---|---:|---:|
| 1 | 0 | `open` | White break cutting a copper trace | 1,283 | 659 |
| 2 | 1 | `short` | Black bridge connecting two traces | 1,028 | 478 |
| 3 | 2 | `mousebite` | White notch missing from trace edge | 1,379 | 586 |
| 4 | 3 | `spur` | Black protrusion sticking off trace edge | 1,142 | 483 |
| 5 | 4 | `copper` | Isolated spurious copper blob on white background | 1,010 | 464 |
| 6 | 5 | `pin-hole` | Small white hole inside a solid copper region | 1,031 | 470 |

Class balance is healthy (max:min ratio is ~1.37:1 in `trainval`, ~1.42:1 in `test`).

## Bounding Box Sizes (All 10,013 Objects)

- **Width (px):** min `18`, median `35.0`, max `173`
- **Height (px):** min `19`, median `33.0`, max `152`
- **Area (px²):** min `400`, median `1,184.0` (~0.29% of a 640×640 image), max `16,750`

**Implication:** Defects are small—training must preserve full **640×640** resolution.

## Critical Engineering Findings

1. **Images are JPEG-compressed near-binary, not strictly `{0, 255}`:** Sampled mean unique grayscale levels are **97.6** (`trainval`) and **80.0** (`test`).
2. **Sub-pixel/1–2 px alignment edge halos exist even in pre-aligned pairs:** `|Test - Template|` highlights thin outlines along normal copper traces. Raw pixel differencing creates false alarms without morphological filtering / learned classification.
3. **Board-group overlap (`trainval` vs `test`) — useful generalization split:**
   - **7 overlapping groups (seen during training):** `group00041`, `group13000`, `group20085`, `group44000`, `group50600`, `group77000`, `group92000` (168 of 500 test pairs = **33.6%**)
   - **4 strictly unseen groups in `test.txt`:** `group12000`, `group12100`, `group12300`, `group90100` (332 of 500 test pairs = **66.4%**)
   - In Phase 3 evaluation, we will report **Overall**, **Seen Groups (168)**, and **Unseen Groups (332)** separately to honestly measure layout generalization.
