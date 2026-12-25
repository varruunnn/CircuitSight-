"""Integration tests for FastAPI backend endpoints and security checks.

Uses an isolated in-memory/temp SQLite DB and a fake detector stub so tests run
fast in CI without needing the 5.25 MB YOLO weights file.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database import Base, get_db
from backend.main import app, get_detector
from backend.storage import resolve_storage_path
from ml.inference import DefectPrediction, InspectionInferenceOutput


class FakeDetector:
    """Deterministic stub detector returning one synthetic short defect."""

    def inspect_pair(self, ref_img, test_img, conf_threshold=0.25):
        ref_g = ref_img if ref_img.ndim == 2 else cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
        test_g = test_img if test_img.ndim == 2 else cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(test_g, ref_g)
        vis = cv2.cvtColor(test_g, cv2.COLOR_GRAY2BGR)
        return InspectionInferenceOutput(
            status="completed",
            alignment_method="none",
            alignment_score=0.985,
            alignment_message="Aligned using 'none' (NCC=0.9850).",
            inference_ms=12.5,
            aligned_gray=test_g,
            diff_gray=diff,
            annotated_bgr=vis,
            defects=[DefectPrediction("short", 0.91, 20.0, 20.0, 60.0, 60.0)],
        )


def _png_bytes() -> bytes:
    img = np.full((256, 256), 255, dtype=np.uint8)
    cv2.rectangle(img, (20, 40), (220, 60), 0, -1)
    cv2.rectangle(img, (80, 120), (140, 180), 0, -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.config.settings.storage_dir", tmp_path / "storage")
    monkeypatch.setattr("backend.config.settings.models_dir", tmp_path / "models")

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    def _override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_detector] = lambda: FakeDetector()
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


def test_full_inspection_and_report_flow(client: TestClient):
    p1 = client.post("/api/products", json={"name": "Router Board", "sku": "RB-01"})
    assert p1.status_code == 201
    prod_id = p1.json()["id"]

    r1 = client.post(f"/api/products/{prod_id}/revisions", json={"version_label": "V1"})
    assert r1.status_code == 201
    rev_id = r1.json()["id"]

    img_data = _png_bytes()
    ref_resp = client.post(
        f"/api/revisions/{rev_id}/references",
        files={"file": ("ref.png", img_data, "image/png")},
    )
    assert ref_resp.status_code == 201
    assert ref_resp.json()["ref_version"] == 1
    assert ref_resp.json()["is_active"] is True

    # Uploading a second reference creates v2 and keeps v1 immutable
    ref2 = client.post(
        f"/api/revisions/{rev_id}/references",
        files={"file": ("ref2.png", img_data, "image/png")},
    )
    assert ref2.status_code == 201
    assert ref2.json()["ref_version"] == 2

    insp = client.post(
        "/api/inspections",
        data={"product_id": prod_id, "revision_id": rev_id, "conf_threshold": "0.25"},
        files={"file": ("test.png", img_data, "image/png")},
    )
    assert insp.status_code == 201
    body = insp.json()
    assert body["status"] == "completed"
    assert body["ref_version"] == 2
    assert body["defect_count"] == 1
    assert body["defects"][0]["defect_class"] == "short"

    # Dashboard stats reflect the inspection
    stats = client.get("/api/stats")
    assert stats.status_code == 200
    assert stats.json()["total_inspections"] == 1
    assert stats.json()["defect_distribution"]["short"] == 1

    # PDF report generation works
    pdf = client.get(f"/api/inspections/{body['id']}/report")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")


def test_rejects_fake_image_file(client: TestClient):
    p = client.post("/api/products", json={"name": "FakeImg Board"}).json()
    r = client.post(f"/api/products/{p['id']}/revisions", json={"version_label": "V1"}).json()
    resp = client.post(
        f"/api/revisions/{r['id']}/references",
        files={"file": ("evil.png", b"not really an image", "image/png")},
    )
    assert resp.status_code == 400


def test_rejects_mismatched_product_revision(client: TestClient):
    p1 = client.post("/api/products", json={"name": "Board A"}).json()
    p2 = client.post("/api/products", json={"name": "Board B"}).json()
    r1 = client.post(f"/api/products/{p1['id']}/revisions", json={"version_label": "V1"}).json()
    client.post(
        f"/api/revisions/{r1['id']}/references",
        files={"file": ("ref.png", _png_bytes(), "image/png")},
    )
    resp = client.post(
        "/api/inspections",
        data={"product_id": p2["id"], "revision_id": r1["id"]},
        files={"file": ("test.png", _png_bytes(), "image/png")},
    )
    assert resp.status_code == 400
    assert "does not belong" in resp.json()["detail"]


def test_storage_blocks_path_traversal(tmp_path):
    with pytest.raises(ValueError):
        resolve_storage_path("../secret.txt", root=tmp_path)
    with pytest.raises(ValueError):
        resolve_storage_path("/etc/passwd", root=tmp_path)
