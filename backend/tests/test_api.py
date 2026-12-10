from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import settings
from backend.main import app


def _image_upload() -> tuple[str, bytes, str]:
    image = Image.new("RGB", (32, 32), color=(170, 45, 35))
    data = BytesIO()
    image.save(data, format="PNG")
    return "sample.png", data.getvalue(), "image/png"


def _spectrum_upload() -> tuple[str, bytes, str]:
    data = BytesIO()
    np.save(data, np.load("data/dataset_III_ftir/processed/X_raw.npy")[0])
    return "sample.npy", data.getvalue(), "application/octet-stream"


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_existing_frontend_bundle_is_served() -> None:
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "ChilliGuard" in response.text


def test_model_status_reports_real_checkpoints() -> None:
    with TestClient(app) as client:
        response = client.get("/api/model/status")
    assert response.status_code == 200
    payload = response.json()
    assert set(payload["modes"]) == {"binary", "multiclass", "ftir"}
    assert payload["modes"]["multiclass"]["classes"] == [
        "KT00",
        "KTBM_10",
        "KTBM_15",
        "KTBM_5",
        "KTGM_10",
        "KTGM_15",
        "KTGM_5",
        "KTRB_10",
        "KTRB_15",
        "KTRB_5",
        "KTUT_10",
        "KTUT_15",
        "KTUT_5",
        "KTWB_10",
        "KTWB_15",
        "KTWB_5",
        "KTWS_10",
        "KTWS_15",
        "KTWS_5",
    ]


def test_metrics_endpoint_returns_saved_evaluations_without_local_paths() -> None:
    with TestClient(app) as client:
        response = client.get("/api/model/metrics")
    assert response.status_code == 200
    payload = response.json()
    assert payload["binary"]["model"] == "ResNet18 Binary Classifier"
    assert payload["multiclass"]["top5_accuracy"] == 0.9634034766697164
    assert payload["binary_benchmark"]["winner_id"] == "resnet18"
    assert len(payload["binary_benchmark"]["candidates"]) == 5
    assert "checkpoint" not in payload["binary"]


def test_binary_and_multiclass_predictions_use_loaded_models() -> None:
    name, content, media_type = _image_upload()
    with TestClient(app) as client:
        binary = client.post(
            "/api/predict",
            files={"file": (name, content, media_type)},
            data={"mode": "binary"},
        )
        multiclass = client.post(
            "/api/predict",
            files={"file": (name, content, media_type)},
            data={"mode": "multiclass"},
        )

    assert binary.status_code == 200, binary.text
    assert binary.json()["predicted_class"] in {"Pure", "Adulterated"}
    assert 0 <= binary.json()["confidence"] <= 1
    assert binary.json()["gradcam_overlay"].startswith("data:image/png;base64,")
    assert multiclass.status_code == 200, multiclass.text
    assert len(multiclass.json()["top5_predictions"]) == 5
    assert multiclass.json()["predicted_class"] in multiclass.json()["class_probabilities"]
    assert multiclass.json()["gradcam_overlay"].startswith("data:image/png;base64,")


def test_ftir_prediction_uses_saved_pipeline_and_concentration_model() -> None:
    name, content, media_type = _spectrum_upload()
    with TestClient(app) as client:
        response = client.post(
            "/api/predict",
            files={"file": (name, content, media_type)},
            data={"mode": "ftir"},
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["predicted_class"] in {"Pure", "Adulterated"}
    assert 0 <= payload["confidence"] <= 1
    assert payload["gradcam_overlay"] is None
    assert payload["estimated_concentration_percent"] is None or isinstance(
        payload["estimated_concentration_percent"], (int, float)
    )


def test_gradcam_gallery_endpoints() -> None:
    with TestClient(app) as client:
        listing = client.get("/api/dataset/gradcam")
        assert listing.status_code == 200
        examples = listing.json()["examples"]
        assert len(examples) > 0
        image = client.get(examples[0]["url"])
        missing = client.get("/api/dataset/gradcam/does-not-exist.png")

    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert missing.status_code == 404


def test_dataset_status_includes_all_three_datasets_and_splits() -> None:
    with TestClient(app) as client:
        status_res = client.get("/api/dataset/status")
        ftir_chart = client.get("/api/dataset/ftir-charts/phase6_ftir_split_distribution.png")

    assert status_res.status_code == 200
    datasets = status_res.json()["datasets"]
    assert [d["id"] for d in datasets] == ["dataset_I", "dataset_II", "dataset_III"]
    assert all(len(d["splits"]) >= 3 for d in datasets)
    assert ftir_chart.status_code == 200


def test_invalid_file_and_mode_are_rejected() -> None:
    with TestClient(app) as client:
        unsupported = client.post(
            "/api/predict",
            files={"file": ("sample.txt", b"no model input", "text/plain")},
            data={"mode": "binary"},
        )
        invalid_mode = client.post(
            "/api/predict",
            files={"file": _image_upload()},
            data={"mode": "combined"},
        )
        missing_file = client.post("/api/predict", data={"mode": "binary"})

    assert unsupported.status_code == 415
    assert invalid_mode.status_code == 400
    assert missing_file.status_code == 400


def test_invalid_image_contents_are_rejected() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/predict",
            files={"file": ("sample.png", b"not an image", "image/png")},
            data={"mode": "binary"},
        )
    assert response.status_code == 400


def test_upload_size_limit_is_enforced() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/predict",
            files={
                "file": (
                    "large.png",
                    b"x" * (settings.max_upload_bytes + 1),
                    "image/png",
                )
            },
            data={"mode": "binary"},
        )
    assert response.status_code == 413
