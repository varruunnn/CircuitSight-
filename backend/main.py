"""CircuitSight FastAPI backend application.

Endpoints:
    GET  /api/health
    GET  /api/stats
    POST /api/products
    GET  /api/products
    POST /api/products/{product_id}/revisions
    GET  /api/products/{product_id}/revisions
    POST /api/revisions/{revision_id}/references
    GET  /api/references/{reference_id}
    POST /api/inspections
    GET  /api/inspections
    GET  /api/inspections/{inspection_id}
    GET  /api/inspections/{inspection_id}/report
    GET  /api/models
    GET  /api/files/{file_key:path}
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from backend.config import settings
from backend.database import Base, SessionLocal, engine, get_db
from backend.models import (
    DetectedDefect,
    GoldenReference,
    Inspection,
    ModelVersion,
    Product,
    Report,
    Revision,
)
from backend.report import generate_inspection_pdf
from backend.schemas import (
    DashboardStatsRead,
    DefectRead,
    GoldenReferenceRead,
    InspectionRead,
    ModelVersionRead,
    ProductCreate,
    ProductRead,
    RevisionCreate,
    RevisionRead,
)
from backend.storage import (
    decode_and_validate_image,
    load_image_from_storage,
    resolve_storage_path,
    save_image_array,
    save_pdf_bytes,
)
from ml.inference import ReferenceAwareDetector

logger = logging.getLogger("circuitsight")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# Loaded ONCE at app startup (never per-request)
_detector: ReferenceAwareDetector | None = None


def get_detector() -> ReferenceAwareDetector:
    """Return the singleton detector instance; raise 503 if model weights are missing."""
    global _detector
    if _detector is None:
        if not settings.active_model_path.exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"Active model weights '{settings.active_model_name}' are missing in "
                    "models/. Copy ref_aware_best.pt from Colab first."
                ),
            )
        _detector = ReferenceAwareDetector(
            settings.active_model_path, device=settings.inference_device
        )
    return _detector


def _seed_model_versions(db: Session) -> None:
    """Register trained model metadata from models/comparison_metrics.json once."""
    metrics_path = settings.models_dir / "comparison_metrics.json"
    if not metrics_path.exists():
        logger.warning("No models/comparison_metrics.json found; skipping model seeding.")
        return
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    sizes = data.get("model_size_mb", {})
    base = data.get("base_weights", "yolo11n.pt")

    specs = [
        {
            "name": "yolo11n-ref-aware-v1",
            "architecture": f"{base} (3-ch [Ref, Test, |Diff|])",
            "dataset_version": "DeepPCB (848 train / 152 val / 500 test)",
            "artifact_name": "ref_aware_best.pt",
            "model_size_mb": float(sizes.get("exp_c_ref_aware", 0.0)),
            "metrics_json": data.get("exp_c_ref_aware", {}),
            "is_deployed": True,
        },
        {
            "name": "yolo11n-single-image-v1",
            "architecture": f"{base} (single-image baseline)",
            "dataset_version": "DeepPCB (848 train / 152 val / 500 test)",
            "artifact_name": "single_image_best.pt",
            "model_size_mb": float(sizes.get("exp_b_single", 0.0)),
            "metrics_json": data.get("exp_b_single", {}),
            "is_deployed": False,
        },
    ]
    for spec in specs:
        existing = db.scalar(select(ModelVersion).where(ModelVersion.name == spec["name"]))
        if existing is None:
            db.add(ModelVersion(**spec, device_default=settings.inference_device))
    db.commit()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        _seed_model_versions(db)
    if settings.active_model_path.exists():
        try:
            get_detector()
            logger.info("Loaded detector %s on %s", settings.active_model_name, settings.inference_device)
        except Exception as exc:  # pragma: no cover - startup warning only
            logger.warning("Could not preload detector: %s", exc)
    yield


app = FastAPI(
    title="CircuitSight API",
    description="Reference-aware PCB defect detection and inspection service.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _to_inspection_read(insp: Inspection) -> InspectionRead:
    counts = Counter(d.defect_class for d in insp.defects)
    return InspectionRead(
        id=insp.id,
        product_id=insp.product_id,
        product_name=insp.product.name,
        revision_id=insp.revision_id,
        revision_label=insp.revision.version_label,
        golden_reference_id=insp.golden_reference_id,
        ref_version=insp.golden_reference.ref_version,
        reference_image_key=insp.golden_reference.storage_key,
        model_version_name=insp.model_version.name if insp.model_version else None,
        status=insp.status,
        review_status=insp.review_status,
        test_image_key=insp.test_image_key,
        aligned_image_key=insp.aligned_image_key,
        diff_image_key=insp.diff_image_key,
        annotated_image_key=insp.annotated_image_key,
        alignment_method=insp.alignment_method,
        alignment_score=insp.alignment_score,
        alignment_message=insp.alignment_message,
        inference_ms=insp.inference_ms,
        conf_threshold=insp.conf_threshold,
        defect_count=insp.defect_count,
        class_counts=dict(sorted(counts.items())),
        defects=[DefectRead.model_validate(d) for d in insp.defects],
        created_at=insp.created_at,
    )


def _load_inspection_full(db: Session, inspection_id: str) -> Inspection:
    stmt = (
        select(Inspection)
        .where(Inspection.id == inspection_id)
        .options(
            selectinload(Inspection.product),
            selectinload(Inspection.revision),
            selectinload(Inspection.golden_reference),
            selectinload(Inspection.model_version),
            selectinload(Inspection.defects),
        )
    )
    insp = db.scalar(stmt)
    if insp is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return insp


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": _detector is not None,
        "model_file_exists": settings.active_model_path.exists(),
        "active_model": settings.active_model_name,
        "device": settings.inference_device,
    }


@app.get("/api/stats", response_model=DashboardStatsRead)
def get_stats(db: Session = Depends(get_db)) -> DashboardStatsRead:
    total_inspections = db.scalar(select(func.count(Inspection.id))) or 0
    total_defects = db.scalar(select(func.count(DetectedDefect.id))) or 0
    total_products = db.scalar(select(func.count(Product.id))) or 0
    total_revisions = db.scalar(select(func.count(Revision.id))) or 0
    deployed = db.scalar(select(ModelVersion).where(ModelVersion.is_deployed.is_(True)))

    rows = db.execute(
        select(DetectedDefect.defect_class, func.count(DetectedDefect.id)).group_by(
            DetectedDefect.defect_class
        )
    ).all()
    dist = {cls_name: int(cnt) for cls_name, cnt in sorted(rows)}
    return DashboardStatsRead(
        total_inspections=int(total_inspections),
        total_defects=int(total_defects),
        total_products=int(total_products),
        total_revisions=int(total_revisions),
        deployed_model_name=deployed.name if deployed else None,
        defect_distribution=dist,
    )


@app.post("/api/products", response_model=ProductRead, status_code=status.HTTP_201_CREATED)
def create_product(payload: ProductCreate, db: Session = Depends(get_db)) -> Product:
    product = Product(
        name=payload.name.strip(),
        sku=payload.sku.strip(),
        description=payload.description.strip(),
    )
    db.add(product)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="Product name already exists.") from exc
    db.refresh(product)
    return product


@app.get("/api/products", response_model=list[ProductRead])
def list_products(db: Session = Depends(get_db)) -> list[Product]:
    return list(db.scalars(select(Product).order_by(Product.created_at.desc())).all())


@app.post(
    "/api/products/{product_id}/revisions",
    response_model=RevisionRead,
    status_code=status.HTTP_201_CREATED,
)
def create_revision(
    product_id: str,
    payload: RevisionCreate,
    db: Session = Depends(get_db),
) -> Revision:
    if db.get(Product, product_id) is None:
        raise HTTPException(status_code=404, detail="Product not found.")
    rev = Revision(
        product_id=product_id,
        version_label=payload.version_label.strip(),
        notes=payload.notes.strip(),
    )
    db.add(rev)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=409, detail="Revision label already exists for this product."
        ) from exc
    db.refresh(rev)
    return rev


@app.get("/api/products/{product_id}/revisions", response_model=list[RevisionRead])
def list_revisions(product_id: str, db: Session = Depends(get_db)) -> list[Revision]:
    if db.get(Product, product_id) is None:
        raise HTTPException(status_code=404, detail="Product not found.")
    stmt = (
        select(Revision)
        .where(Revision.product_id == product_id)
        .options(selectinload(Revision.references))
        .order_by(Revision.created_at.desc())
    )
    return list(db.scalars(stmt).all())


@app.post(
    "/api/revisions/{revision_id}/references",
    response_model=GoldenReferenceRead,
    status_code=status.HTTP_201_CREATED,
)
async def upload_golden_reference(
    revision_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> GoldenReference:
    rev = db.get(Revision, revision_id)
    if rev is None:
        raise HTTPException(status_code=404, detail="Revision not found.")

    raw = await file.read()
    try:
        img = decode_and_validate_image(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rel_key, digest, w, h = save_image_array(img, "references")

    # Deactivate previous golden references (keep them immutable for historical audit!)
    prev_refs = db.scalars(
        select(GoldenReference).where(GoldenReference.revision_id == revision_id)
    ).all()
    next_version = max((r.ref_version for r in prev_refs), default=0) + 1
    for old in prev_refs:
        old.is_active = False

    ref = GoldenReference(
        revision_id=revision_id,
        ref_version=next_version,
        storage_key=rel_key,
        sha256_hash=digest,
        width=w,
        height=h,
        is_active=True,
    )
    db.add(ref)
    db.commit()
    db.refresh(ref)
    return ref


@app.get("/api/references/{reference_id}", response_model=GoldenReferenceRead)
def get_reference(reference_id: str, db: Session = Depends(get_db)) -> GoldenReference:
    ref = db.get(GoldenReference, reference_id)
    if ref is None:
        raise HTTPException(status_code=404, detail="Golden reference not found.")
    return ref


@app.post("/api/inspections", response_model=InspectionRead, status_code=status.HTTP_201_CREATED)
async def create_and_run_inspection(
    product_id: str = Form(...),
    revision_id: str = Form(...),
    golden_reference_id: str | None = Form(default=None),
    conf_threshold: float = Form(default=0.25),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    detector: ReferenceAwareDetector = Depends(get_detector),
) -> InspectionRead:
    if not (0.05 <= conf_threshold <= 0.95):
        raise HTTPException(status_code=400, detail="conf_threshold must be between 0.05 and 0.95.")

    product = db.get(Product, product_id)
    if product is None:
        raise HTTPException(status_code=404, detail="Product not found.")

    revision = db.get(Revision, revision_id)
    if revision is None or revision.product_id != product.id:
        raise HTTPException(
            status_code=400,
            detail="Selected revision does not belong to the selected product.",
        )

    if golden_reference_id:
        ref = db.get(GoldenReference, golden_reference_id)
        if ref is None or ref.revision_id != revision.id:
            raise HTTPException(
                status_code=400,
                detail="Selected golden reference does not belong to the selected revision.",
            )
    else:
        ref = db.scalar(
            select(GoldenReference)
            .where(
                GoldenReference.revision_id == revision.id,
                GoldenReference.is_active.is_(True),
            )
            .order_by(GoldenReference.ref_version.desc())
        )
        if ref is None:
            raise HTTPException(
                status_code=400,
                detail="No active golden reference found for this revision. Upload one first.",
            )

    raw = await file.read()
    try:
        test_img = decode_and_validate_image(raw)
        ref_img = load_image_from_storage(ref.storage_key)
        result = detector.inspect_pair(ref_img, test_img, conf_threshold=conf_threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    test_key, _, _, _ = save_image_array(test_img, "tests")
    aligned_key, _, _, _ = save_image_array(result.aligned_gray, "artifacts")
    diff_key, _, _, _ = save_image_array(result.diff_gray, "artifacts")
    annotated_key, _, _, _ = save_image_array(result.annotated_bgr, "artifacts")

    deployed_model = db.scalar(select(ModelVersion).where(ModelVersion.is_deployed.is_(True)))

    inspection = Inspection(
        product_id=product.id,
        revision_id=revision.id,
        golden_reference_id=ref.id,
        model_version_id=deployed_model.id if deployed_model else None,
        status=result.status,
        review_status="pending_review",
        test_image_key=test_key,
        aligned_image_key=aligned_key,
        diff_image_key=diff_key,
        annotated_image_key=annotated_key,
        alignment_method=result.alignment_method,
        alignment_score=result.alignment_score,
        alignment_message=result.alignment_message,
        inference_ms=result.inference_ms,
        conf_threshold=conf_threshold,
        defect_count=len(result.defects),
    )
    db.add(inspection)
    db.flush()

    for pred in result.defects:
        db.add(
            DetectedDefect(
                inspection_id=inspection.id,
                defect_class=pred.defect_class,
                confidence=pred.confidence,
                x1=pred.x1,
                y1=pred.y1,
                x2=pred.x2,
                y2=pred.y2,
            )
        )

    db.commit()
    full_insp = _load_inspection_full(db, inspection.id)
    return _to_inspection_read(full_insp)


@app.get("/api/inspections", response_model=list[InspectionRead])
def list_inspections(
    product_id: str | None = Query(default=None),
    revision_id: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    defect_class: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[InspectionRead]:
    stmt = (
        select(Inspection)
        .options(
            selectinload(Inspection.product),
            selectinload(Inspection.revision),
            selectinload(Inspection.golden_reference),
            selectinload(Inspection.model_version),
            selectinload(Inspection.defects),
        )
        .order_by(Inspection.created_at.desc())
    )
    if product_id:
        stmt = stmt.where(Inspection.product_id == product_id)
    if revision_id:
        stmt = stmt.where(Inspection.revision_id == revision_id)
    if status_filter:
        stmt = stmt.where(Inspection.status == status_filter)
    if defect_class:
        stmt = stmt.where(Inspection.defects.any(DetectedDefect.defect_class == defect_class))

    rows = db.scalars(stmt).all()
    return [_to_inspection_read(r) for r in rows]


@app.get("/api/inspections/{inspection_id}", response_model=InspectionRead)
def get_inspection(inspection_id: str, db: Session = Depends(get_db)) -> InspectionRead:
    return _to_inspection_read(_load_inspection_full(db, inspection_id))


@app.get("/api/inspections/{inspection_id}/report")
def download_inspection_report(inspection_id: str, db: Session = Depends(get_db)) -> FileResponse:
    insp = _load_inspection_full(db, inspection_id)
    existing = db.scalar(
        select(Report)
        .where(Report.inspection_id == inspection_id)
        .order_by(Report.generated_at.desc())
    )
    if existing is not None:
        try:
            pdf_path = resolve_storage_path(existing.pdf_storage_key)
            return FileResponse(
                pdf_path,
                media_type="application/pdf",
                filename=f"circuitsight_{inspection_id[:8]}.pdf",
            )
        except FileNotFoundError:
            pass

    pdf_bytes = generate_inspection_pdf(insp)
    pdf_key = save_pdf_bytes(pdf_bytes)
    db.add(Report(inspection_id=inspection_id, pdf_storage_key=pdf_key))
    db.commit()

    pdf_path = resolve_storage_path(pdf_key)
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=f"circuitsight_{inspection_id[:8]}.pdf",
    )


@app.get("/api/models", response_model=list[ModelVersionRead])
def list_models(db: Session = Depends(get_db)) -> list[ModelVersion]:
    return list(db.scalars(select(ModelVersion).order_by(ModelVersion.is_deployed.desc())).all())


@app.get("/api/files/{file_key:path}")
def serve_storage_file(file_key: str) -> FileResponse:
    try:
        path = resolve_storage_path(file_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="File not found.") from exc
    media_type = "application/pdf" if path.suffix.lower() == ".pdf" else "image/png"
    return FileResponse(path, media_type=media_type)
