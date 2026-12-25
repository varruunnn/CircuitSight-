"""Environment-driven application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./circuitsight.db")
    storage_dir: Path = (REPO_ROOT / os.getenv("STORAGE_DIR", "./storage")).resolve()
    models_dir: Path = (REPO_ROOT / os.getenv("MODELS_DIR", "./models")).resolve()
    active_model_name: str = os.getenv("ACTIVE_MODEL_NAME", "ref_aware_best.pt")
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "10"))
    inference_device: str = os.getenv("INFERENCE_DEVICE", "cpu")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def active_model_path(self) -> Path:
        return self.models_dir / self.active_model_name


settings = Settings()
