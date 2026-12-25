"""SQLAlchemy ORM tables for CircuitSight.

Images and PDFs live in the storage layer; DB rows store relative keys & metadata.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def _uuid_str() -> str:
    return str(uuid.uuid4())


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Product(Base):
    __tablename__ = "products"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    name: Mapped[str] = mapped_column(String(120), nullable=False, unique=True)
    sku: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    revisions: Mapped[list["Revision"]] = relationship(
        back_populates="product", cascade="all, delete-orphan"
    )


class Revision(Base):
    __tablename__ = "revisions"
    __table_args__ = (UniqueConstraint("product_id", "version_label", name="uq_product_version"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    product_id: Mapped[str] = mapped_column(ForeignKey("products.id"), nullable=False, index=True)
    version_label: Mapped[str] = mapped_column(String(40), nullable=False)
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    product: Mapped["Product"] = relationship(back_populates="revisions")
    references: Mapped[list["GoldenReference"]] = relationship(
        back_populates="revision", cascade="all, delete-orphan"
    )


class GoldenReference(Base):
    __tablename__ = "golden_references"
    __table_args__ = (UniqueConstraint("revision_id", "ref_version", name="uq_revision_ref_ver"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    revision_id: Mapped[str] = mapped_column(ForeignKey("revisions.id"), nullable=False, index=True)
    ref_version: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_key: Mapped[str] = mapped_column(String(255), nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    revision: Mapped["Revision"] = relationship(back_populates="references")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    architecture: Mapped[str] = mapped_column(String(80), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(80), nullable=False)
    artifact_name: Mapped[str] = mapped_column(String(120), nullable=False)
    model_size_mb: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    device_default: Mapped[str] = mapped_column(String(20), nullable=False, default="cpu")
    metrics_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    is_deployed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class Inspection(Base):
    __tablename__ = "inspections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    product_id: Mapped[str] = mapped_column(ForeignKey("products.id"), nullable=False, index=True)
    revision_id: Mapped[str] = mapped_column(ForeignKey("revisions.id"), nullable=False, index=True)
    golden_reference_id: Mapped[str] = mapped_column(
        ForeignKey("golden_references.id"), nullable=False
    )
    model_version_id: Mapped[str | None] = mapped_column(
        ForeignKey("model_versions.id"), nullable=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False)  # completed | alignment_failed
    review_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending_review"
    )
    test_image_key: Mapped[str] = mapped_column(String(255), nullable=False)
    aligned_image_key: Mapped[str] = mapped_column(String(255), nullable=False)
    diff_image_key: Mapped[str] = mapped_column(String(255), nullable=False)
    annotated_image_key: Mapped[str] = mapped_column(String(255), nullable=False)
    alignment_method: Mapped[str] = mapped_column(String(24), nullable=False, default="none")
    alignment_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    alignment_message: Mapped[str] = mapped_column(Text, nullable=False, default="")
    inference_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    conf_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.25)
    defect_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    product: Mapped["Product"] = relationship()
    revision: Mapped["Revision"] = relationship()
    golden_reference: Mapped["GoldenReference"] = relationship()
    model_version: Mapped["ModelVersion | None"] = relationship()
    defects: Mapped[list["DetectedDefect"]] = relationship(
        back_populates="inspection", cascade="all, delete-orphan"
    )
    reports: Mapped[list["Report"]] = relationship(
        back_populates="inspection", cascade="all, delete-orphan"
    )


class DetectedDefect(Base):
    __tablename__ = "detected_defects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    inspection_id: Mapped[str] = mapped_column(
        ForeignKey("inspections.id"), nullable=False, index=True
    )
    defect_class: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)

    inspection: Mapped["Inspection"] = relationship(back_populates="defects")


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    inspection_id: Mapped[str] = mapped_column(
        ForeignKey("inspections.id"), nullable=False, index=True
    )
    pdf_storage_key: Mapped[str] = mapped_column(String(255), nullable=False)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    inspection: Mapped["Inspection"] = relationship(back_populates="reports")
