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


def test_gradcam_overlay_returns_valid_png_data_uri() -> None:
    import base64
    from io import BytesIO

    import torch
    from PIL import Image

    from ml.models.binary_cnn import BinaryCNN
    from ml.utils.gradcam import generate_gradcam_overlay

    model = BinaryCNN(num_classes=2, pretrained=False, freeze_backbone=True)
    model.eval()
    image = Image.new("RGB", (64, 48), color=(180, 40, 30))
    tensor = torch.randn(1, 3, 224, 224)

    logits, data_uri = generate_gradcam_overlay(
        model=model,
        target_layer=model.model.layer4[-1],
        input_tensor=tensor,
        rgb_image=image,
    )

    assert logits.shape == (1, 2)
    assert data_uri.startswith("data:image/png;base64,")
    raw_png = base64.b64decode(data_uri.split(",", 1)[1])
    with Image.open(BytesIO(raw_png)) as overlay:
        assert overlay.format == "PNG"
        assert overlay.size == (64, 48)


@pytest.mark.parametrize("arch", ["resnet18", "efficientnet_b0", "convnext_tiny"])
def test_binary_backbone_gradcam_works_for_all_benchmarked_architectures(arch: str) -> None:
    import torch
    from PIL import Image

    from ml.models.binary_cnn import BinaryBackboneClassifier
    from ml.utils.gradcam import generate_gradcam_overlay

    model = BinaryBackboneClassifier(arch=arch, num_classes=2, pretrained=False, fine_tune_mode="partial")
    model.eval()
    image = Image.new("RGB", (48, 48), color=(160, 40, 30))
    tensor = torch.randn(1, 3, 224, 224)

    logits, data_uri = generate_gradcam_overlay(
        model=model,
        target_layer=model.gradcam_target_layer(),
        input_tensor=tensor,
        rgb_image=image,
    )

    assert logits.shape == (1, 2)
    assert data_uri.startswith("data:image/png;base64,")
