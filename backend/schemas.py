"""Pydantic v2 request and response schemas (no internal filesystem paths exposed)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ProductCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    sku: str = Field(default="", max_length=64)
    description: str = Field(default="", max_length=1000)


class ProductRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    sku: str
    description: str
    created_at: datetime


class RevisionCreate(BaseModel):
    version_label: str = Field(..., min_length=1, max_length=40)
    notes: str = Field(default="", max_length=1000)


class GoldenReferenceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    revision_id: str
    ref_version: int
    storage_key: str
    sha256_hash: str
    width: int
    height: int
    is_active: bool
    uploaded_at: datetime


class RevisionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    product_id: str
    version_label: str
    notes: str
    created_at: datetime
    references: list[GoldenReferenceRead] = []


class ModelVersionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    architecture: str
    dataset_version: str
    artifact_name: str
    model_size_mb: float
    device_default: str
    metrics_json: dict
    is_deployed: bool
    created_at: datetime


class DefectRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    defect_class: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class InspectionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    product_id: str
    product_name: str
    revision_id: str
    revision_label: str
    golden_reference_id: str
    ref_version: int
    reference_image_key: str
    model_version_name: str | None
    status: str
    review_status: str
    test_image_key: str
    aligned_image_key: str
    diff_image_key: str
    annotated_image_key: str
    alignment_method: str
    alignment_score: float
    alignment_message: str
    inference_ms: float
    conf_threshold: float
    defect_count: int
    class_counts: dict[str, int]
    defects: list[DefectRead]
    created_at: datetime


class DashboardStatsRead(BaseModel):
    total_inspections: int
    total_defects: int
    total_products: int
    total_revisions: int
    deployed_model_name: str | None
    defect_distribution: dict[str, int]
