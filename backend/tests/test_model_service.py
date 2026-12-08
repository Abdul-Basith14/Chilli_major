from pathlib import Path

import numpy as np
import pytest

from backend.app.config import Settings
from backend.app.services.model_service import (
    InvalidSampleError,
    ModelService,
    ModelUnavailableError,
)


def test_missing_model_files_are_reported(tmp_path: Path) -> None:
    config = Settings(
        project_root=tmp_path,
        binary_model_path=tmp_path / "missing-binary.pth",
        multiclass_model_path=tmp_path / "missing-multiclass.pth",
        ftir_model_path=tmp_path / "missing-ftir.joblib",
        max_upload_bytes=10 * 1024 * 1024,
        device="cpu",
        cors_origins=[],
    )
    service = ModelService(config)

    service.load_models()
    payload = service.status_payload()

    assert payload["status"] == "loading_failed"
    assert payload["modes"]["binary"]["error"] == "Binary checkpoint file is missing."
    with pytest.raises(ModelUnavailableError, match="missing"):
        service.predict_binary(b"not-an-image")


def test_spectral_parser_resamples_a_single_vector() -> None:
    values = np.linspace(0.0, 1.0, 100, dtype=np.float64)
    buffer = __import__("io").BytesIO()
    np.save(buffer, values)

    parsed = ModelService._parse_spectral_bytes(buffer.getvalue(), "spectrum.npy")

    assert parsed.shape == (1, 1610)
    assert parsed[0, 0] == pytest.approx(values[0])
    assert parsed[0, -1] == pytest.approx(values[-1])


def test_spectral_parser_rejects_non_spectrum_matrix() -> None:
    buffer = __import__("io").BytesIO()
    np.save(buffer, np.ones((3, 25), dtype=np.float64))

    with pytest.raises(InvalidSampleError, match="one spectrum"):
        ModelService._parse_spectral_bytes(buffer.getvalue(), "matrix.npy")


def test_spectral_parser_rejects_empty_or_non_numeric_content() -> None:
    with pytest.raises(InvalidSampleError):
        ModelService._parse_spectral_bytes(b"", "empty.csv")

    buffer = __import__("io").BytesIO()
    np.save(buffer, np.asarray(["not", "numeric"]))
    with pytest.raises(InvalidSampleError, match="numeric"):
        ModelService._parse_spectral_bytes(buffer.getvalue(), "text.npy")


def test_spectral_parser_reads_project_workbook() -> None:
    workbook = Path("data/dataset_III_ftir/raw/FTIR_DATA_Pure_RcP_Sudan(IV)_AdulteratedRcP.xlsx")
    parsed = ModelService._parse_spectral_bytes(workbook.read_bytes(), workbook.name)

    assert parsed.shape == (1, 1610)
    assert np.isfinite(parsed).all()
