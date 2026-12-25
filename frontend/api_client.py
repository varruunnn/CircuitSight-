"""Thin HTTP client connecting the Streamlit UI to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""


def _request(method: str, path: str, timeout: int = 30, **kwargs) -> requests.Response:
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise ApiError(
            f"Cannot reach CircuitSight backend at {API_BASE_URL}. "
            "Make sure FastAPI is running (`uvicorn backend.main:app --reload`)."
        ) from exc

    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise ApiError(f"API error ({resp.status_code}): {detail}")
    return resp


def get_health() -> dict[str, Any]:
    return _request("GET", "/api/health", timeout=5).json()


def get_stats() -> dict[str, Any]:
    return _request("GET", "/api/stats").json()


def list_products() -> list[dict[str, Any]]:
    return _request("GET", "/api/products").json()


def create_product(name: str, sku: str, description: str) -> dict[str, Any]:
    return _request(
        "POST",
        "/api/products",
        json={"name": name, "sku": sku, "description": description},
    ).json()


def list_revisions(product_id: str) -> list[dict[str, Any]]:
    return _request("GET", f"/api/products/{product_id}/revisions").json()


def create_revision(product_id: str, version_label: str, notes: str) -> dict[str, Any]:
    return _request(
        "POST",
        f"/api/products/{product_id}/revisions",
        json={"version_label": version_label, "notes": notes},
    ).json()


def upload_reference(revision_id: str, filename: str, file_bytes: bytes, content_type: str) -> dict[str, Any]:
    return _request(
        "POST",
        f"/api/revisions/{revision_id}/references",
        files={"file": (filename, file_bytes, content_type)},
    ).json()


def run_inspection(
    product_id: str,
    revision_id: str,
    golden_reference_id: str,
    conf_threshold: float,
    filename: str,
    file_bytes: bytes,
    content_type: str,
) -> dict[str, Any]:
    return _request(
        "POST",
        "/api/inspections",
        timeout=90,
        data={
            "product_id": product_id,
            "revision_id": revision_id,
            "golden_reference_id": golden_reference_id,
            "conf_threshold": str(conf_threshold),
        },
        files={"file": (filename, file_bytes, content_type)},
    ).json()


def list_inspections(
    product_id: str | None = None,
    revision_id: str | None = None,
    status: str | None = None,
    defect_class: str | None = None,
) -> list[dict[str, Any]]:
    params = {
        k: v
        for k, v in {
            "product_id": product_id,
            "revision_id": revision_id,
            "status": status,
            "defect_class": defect_class,
        }.items()
        if v
    }
    return _request("GET", "/api/inspections", params=params).json()


def fetch_file_bytes(storage_key: str) -> bytes:
    return _request("GET", f"/api/files/{storage_key}").content


def fetch_report_pdf(inspection_id: str) -> bytes:
    return _request("GET", f"/api/inspections/{inspection_id}/report", timeout=60).content


def list_models() -> list[dict[str, Any]]:
    return _request("GET", "/api/models").json()
