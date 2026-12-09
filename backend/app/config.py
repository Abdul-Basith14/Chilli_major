"""Environment-backed application settings."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT / "backend" / ".env")


def _configured_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    path = Path(value).expanduser() if value else default
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _configured_origins() -> list[str]:
    raw = os.getenv(
        "CHILLIGUARD_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:4173,http://127.0.0.1:4173",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(frozen=True)
class Settings:
    project_root: Path
    binary_model_path: Path
    multiclass_model_path: Path
    ftir_model_path: Path
    max_upload_bytes: int
    device: str
    cors_origins: list[str]


settings = Settings(
    project_root=PROJECT_ROOT,
    binary_model_path=_configured_path(
        "CHILLIGUARD_BINARY_MODEL",
        PROJECT_ROOT / "ml" / "models" / "binary_resnet18_best.pth",
    ),
    multiclass_model_path=_configured_path(
        "CHILLIGUARD_MULTICLASS_MODEL",
        PROJECT_ROOT / "ml" / "models" / "multiclass_exp_c_best.pth",
    ),
    ftir_model_path=_configured_path(
        "CHILLIGUARD_FTIR_MODEL",
        PROJECT_ROOT / "ml" / "models" / "ftir_classifier_best.joblib",
    ),
    max_upload_bytes=int(os.getenv("CHILLIGUARD_MAX_UPLOAD_MB", "10")) * 1024 * 1024,
    device=os.getenv("CHILLIGUARD_DEVICE", "auto").strip().lower(),
    cors_origins=_configured_origins(),
)
