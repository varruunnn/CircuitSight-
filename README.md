# CircuitSight

Reference-aware PCB defect detection and inspection platform built **100% in Python** (**Streamlit + FastAPI + OpenCV + PyTorch/YOLO11n + SQLAlchemy + ReportLab**).

> **Disclaimer:** CircuitSight is a research and engineering portfolio project intended for decision support and learning. It does **not** certify any PCB as safe, defect-free, or manufacturing-ready.

## Why Reference-Aware?

Different PCB products have completely different layouts. Rather than memorizing one board, CircuitSight stores a **versioned golden reference** for each `(Product, Revision)` and compares every tested board against it:

1. Validate upload size, image bytes, dimensions, and contrast.
2. Align the tested board onto the golden reference using **ORB + RANSAC** (coarse) and **ECC** (fine).
3. Enforce an **alignment quality gate** (`NCC ≥ 0.70`) so mismatched boards are flagged instead of hallucinating defects.
4. Pack **`[Reference, Aligned Test, |Aligned Test - Reference|]`** into a 3-channel composite image (where **Magenta** highlights extra copper and **Yellow** highlights missing copper).
5. Run our trained **`YOLO11n`** detector (`5.25 MB`) to localize & classify 6 defects: `open`, `short`, `mousebite`, `spur`, `copper`, and `pin-hole`.

## Architecture

```mermaid
flowchart LR
    UI["Streamlit Dashboard\n(4 Views + Plotly)"] -->|"HTTP / Multipart"| API["FastAPI Backend\n(Pydantic + Secure Storage)"]
    API --> DB[("SQLite / PostgreSQL\n(SQLAlchemy ORM)")]
    API --> FS["Local Storage\n(Ref, Test, Diff, Annotated, PDFs)"]
    API --> ML["Shared ml/ Pipeline\n(ORB/ECC -> NCC Gate -> YOLO11n)"]
    ML --> PDF["ReportLab PDF Report"]
```

## Verified Results (Official DeepPCB Test Split)

All metrics are reproducible from `notebooks/03_train_and_evaluate_yolo.ipynb` and stored in `models/comparison_metrics.json`. Training ran on Google Colab **Tesla T4 GPU** (`848 train / 152 val / 500 held-out test`).

| Experiment | Subset | Images | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|
| **A: OpenCV baseline** *(class-agnostic)* | `test_all` | 500 | 0.4419 | 0.4675 | 0.4543 | — | — |
| **B: Single-image YOLO11n** | `test_all` | 500 | 0.9529 | 0.9386 | 0.9457 | 0.9668 | **0.7125** |
| **C: Reference-aware YOLO11n** | `test_all` | 500 | **0.9777** | **0.9791** | **0.9784** | **0.9829** | 0.7042 |
| **B: Single-image YOLO11n** | `test_unseen` | 332 | 0.9531 | 0.9475 | 0.9503 | 0.9709 | **0.7115** |
| **C: Reference-aware YOLO11n** | `test_unseen` | 332 | **0.9814** | **0.9849** | **0.9831** | **0.9873** | 0.6974 |

**Headline finding (`short` circuit AP@0.5):**
- `test_all`: `0.9100` (single-image) → **`0.9699`** (reference-aware, **+6.0 pts**)
- `test_unseen` (4 strictly held-out board groups): `0.8933` → **`0.9641`** (**+7.1 pts**)

See full reports: [docs/deeppcb_eda.md](docs/deeppcb_eda.md), [docs/phase2_opencv_baseline.md](docs/phase2_opencv_baseline.md), and [docs/phase3_model_results.md](docs/phase3_model_results.md).

## Quickstart (Windows PowerShell)

```powershell
# 1. Activate Python 3.12 virtual environment & install dependencies
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Place trained weights in models/ref_aware_best.pt and models/comparison_metrics.json

# 3. Terminal 1 — Start FastAPI backend (http://127.0.0.1:8000/docs)
uvicorn backend.main:app --reload

# 4. Terminal 2 — Start Streamlit frontend (http://127.0.0.1:8501)
.\.venv\Scripts\Activate.ps1
streamlit run frontend/app.py
```

## Quickstart (Docker Compose)

```powershell
docker compose up --build
```

- Backend API docs: `http://127.0.0.1:8000/docs`
- Streamlit Dashboard: `http://127.0.0.1:8501`

## Run Automated Tests

```powershell
pytest -v
```

## Known Limitations & Licensing

- **Domain gap:** Trained on binarized linear-scan CCD bare PCB images from DeepPCB — not validated on RGB camera photos with solder mask, silkscreen, shadows, or glare.
- **Data leakage discovery:** All 7 `trainval` board groups overlap with `test.txt` (`168` pairs = `33.6%`); we explicitly report the `332` pairs from 4 strictly unseen groups (`group12000`, `group12100`, `group12300`, `group90100`).
- **Low-contrast edge case:** 4 sparse `trainval` tiles triggered `NCC < 0.70` (min `0.0`).
- **Licenses:** DeepPCB is **MIT**. Ultralytics YOLO is **AGPL-3.0** (code and trained weights); commercial closed-source deployments should swap to an Apache 2.0 detector (e.g., YOLOX or RT-DETRv2).
