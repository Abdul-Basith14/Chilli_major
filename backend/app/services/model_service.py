"""Load trained ChilliGuard models and perform inference."""

import io
import logging
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from backend.app.config import Settings, settings

logger = logging.getLogger(__name__)

IMAGE_SIZE = (224, 224)
IMAGE_CLASSES = ("Pure", "Adulterated")
FTIR_FEATURE_COUNT = 1610


class ModelUnavailableError(RuntimeError):
    """Raised when the requested trained checkpoint cannot be used."""


class InvalidSampleError(ValueError):
    """Raised when a provided sample cannot be decoded or interpreted."""


class InferenceError(RuntimeError):
    """Raised when inference fails after input validation."""


class ModelService:
    """Thread-safe model lifecycle manager shared by API requests."""

    def __init__(self, config: Settings = settings) -> None:
        self.config = config
        self._binary_model: Any | None = None
        self._binary_model_name: str = "ResNet18 Binary Classifier"
        self._multiclass_model: Any | None = None
        self._multiclass_idx_to_class: dict[int, str] = {}
        self._ftir_payload: dict[str, Any] | None = None
        self._errors: dict[str, str | None] = {
            "binary": None,
            "multiclass": None,
            "ftir": None,
        }
        self._load_attempted = False
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @property
    def device_name(self) -> str:
        import torch

        if self.config.device != "auto":
            if self.config.device.startswith("cuda") and not torch.cuda.is_available():
                return "cpu"
            return self.config.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def is_ready(self) -> bool:
        return any(
            model is not None
            for model in (self._binary_model, self._multiclass_model, self._ftir_payload)
        )

    @property
    def status(self) -> str:
        if self.is_ready:
            return "ready"
        if any(self._errors.values()):
            return "loading_failed"
        return "not_trained"

    def load_models(self) -> None:
        """Attempt one load per configured model; retain explicit per-mode errors."""
        if self._load_attempted:
            return
        with self._load_lock:
            if self._load_attempted:
                return
            self._load_attempted = True
            self._load_binary_model()
            self._load_multiclass_model()
            self._load_ftir_model()

    def _load_binary_model(self) -> None:
        path = self.config.binary_model_path
        if not path.is_file():
            self._errors["binary"] = "Binary checkpoint file is missing."
            logger.error("Binary checkpoint is missing: %s", path)
            return
        try:
            import torch

            from ml.models.binary_cnn import BinaryBackboneClassifier, BinaryCNN

            checkpoint = torch.load(path, map_location=self.device_name, weights_only=True)
            state_dict = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
            if not isinstance(state_dict, dict):
                raise ValueError("Checkpoint does not contain model_state_dict.")
            arch = checkpoint.get("arch")
            if arch:
                model = BinaryBackboneClassifier(
                    arch=arch,
                    num_classes=int(checkpoint.get("num_classes", 2)),
                    pretrained=False,
                    fine_tune_mode=str(checkpoint.get("fine_tune_mode", "partial")),
                )
                pretty_names = {
                    "resnet18": "ResNet18 (Fine-Tuned)",
                    "efficientnet_b0": "EfficientNet-B0",
                    "convnext_tiny": "ConvNeXt-Tiny",
                }
                self._binary_model_name = pretty_names.get(str(arch).lower(), str(arch))
            else:
                model = BinaryCNN(num_classes=2, pretrained=False, freeze_backbone=False)
                self._binary_model_name = "ResNet18 Binary Classifier"
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device_name)
            model.eval()
            self._binary_model = model
            logger.info("Binary classifier loaded from %s (%s).", path.name, self._binary_model_name)
        except Exception as exc:
            self._errors["binary"] = f"Binary checkpoint could not be loaded ({type(exc).__name__})."
            logger.exception("Could not load binary checkpoint %s.", path)

    def _load_multiclass_model(self) -> None:
        path = self.config.multiclass_model_path
        if not path.is_file():
            self._errors["multiclass"] = "Multiclass checkpoint file is missing."
            logger.error("Multiclass checkpoint is missing: %s", path)
            return
        try:
            import torch

            from ml.models.multiclass_cnn import MulticlassCNN

            checkpoint = torch.load(path, map_location=self.device_name, weights_only=True)
            state_dict = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
            class_to_idx = checkpoint.get("class_to_idx") if isinstance(checkpoint, dict) else None
            if not isinstance(state_dict, dict) or not isinstance(class_to_idx, dict):
                raise ValueError("Checkpoint must contain model_state_dict and class_to_idx.")
            num_classes = int(checkpoint.get("num_classes", len(class_to_idx)))
            if num_classes != len(class_to_idx):
                raise ValueError("Checkpoint class count does not match class_to_idx.")

            model = MulticlassCNN(
                num_classes=num_classes,
                pretrained=False,
                freeze_backbone=False,
                fine_tune_mode="partial",
            )
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device_name)
            model.eval()
            self._multiclass_model = model
            self._multiclass_idx_to_class = {
                int(index): str(class_name) for class_name, index in class_to_idx.items()
            }
            logger.info("Multiclass classifier loaded from %s.", path.name)
        except Exception as exc:
            self._errors["multiclass"] = (
                f"Multiclass checkpoint could not be loaded ({type(exc).__name__})."
            )
            logger.exception("Could not load multiclass checkpoint %s.", path)

    def _load_ftir_model(self) -> None:
        path = self.config.ftir_model_path
        if not path.is_file():
            self._errors["ftir"] = "FTIR model artifact is missing."
            logger.error("FTIR model artifact is missing: %s", path)
            return
        try:
            payload = joblib.load(path)
            if not isinstance(payload, dict) or not hasattr(payload.get("pipeline"), "predict"):
                raise ValueError("FTIR artifact does not contain a prediction pipeline.")
            if not hasattr(payload.get("conc_pipeline"), "predict"):
                raise ValueError("FTIR artifact does not contain a concentration pipeline.")
            self._ftir_payload = payload
            logger.info("FTIR classifier loaded from %s.", path.name)
        except Exception as exc:
            self._errors["ftir"] = f"FTIR model artifact could not be loaded ({type(exc).__name__})."
            logger.exception("Could not load FTIR artifact %s.", path)

    def status_payload(self) -> dict[str, Any]:
        self.load_models()
        models = {
            "binary": {
                "ready": self._binary_model is not None,
                "model_name": self._binary_model_name,
                "checkpoint": self.config.binary_model_path.name,
                "error": self._errors["binary"],
            },
            "multiclass": {
                "ready": self._multiclass_model is not None,
                "model_name": "ResNet18 19-Class Classifier",
                "checkpoint": self.config.multiclass_model_path.name,
                "num_classes": len(self._multiclass_idx_to_class),
                "classes": [
                    self._multiclass_idx_to_class[index]
                    for index in sorted(self._multiclass_idx_to_class)
                ],
                "error": self._errors["multiclass"],
            },
            "ftir": {
                "ready": self._ftir_payload is not None,
                "model_name": (
                    self._ftir_payload.get("model_name")
                    if self._ftir_payload is not None
                    else "SNV + SVM (Linear)"
                ),
                "checkpoint": self.config.ftir_model_path.name,
                "error": self._errors["ftir"],
            },
        }
        ready_models = [item["model_name"] for item in models.values() if item["ready"]]
        message = (
            "Loaded models: " + ", ".join(ready_models)
            if ready_models
            else "No trained model artifacts are available. Check the configured model files."
        )
        return {
            "status": self.status,
            "model_name": " + ".join(ready_models) if ready_models else None,
            "checkpoint_path": ", ".join(
                item["checkpoint"] for item in models.values() if item["ready"]
            ),
            "num_classes": len(self._multiclass_idx_to_class) or 2,
            "device": self.device_name,
            "modes": models,
            "message": message,
        }

    def predict(self, file_bytes: bytes, filename: str, mode: str) -> dict[str, Any]:
        self.load_models()
        selected_mode = mode.strip().lower()
        if selected_mode == "binary":
            return self.predict_binary(file_bytes)
        if selected_mode == "multiclass":
            return self.predict_multiclass(file_bytes)
        if selected_mode == "ftir":
            return self.predict_ftir(file_bytes, filename)
        raise InvalidSampleError("Unsupported prediction mode.")

    def _decode_image_and_tensor(self, image_bytes: bytes):
        from ml.utils.transforms import get_eval_transforms

        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                rgb_image = image.convert("RGB")
                tensor = get_eval_transforms(IMAGE_SIZE)(rgb_image).unsqueeze(0)
                return rgb_image, tensor
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidSampleError("Uploaded file is not a valid, readable image.") from exc

    def _run_image_gradcam(self, model: Any, image_bytes: bytes) -> tuple[list[float], str]:
        import torch

        from ml.utils.gradcam import generate_gradcam_overlay

        rgb_image, tensor = self._decode_image_and_tensor(image_bytes)
        tensor = tensor.to(self.device_name)
        target_layer = (
            model.gradcam_target_layer()
            if hasattr(model, "gradcam_target_layer")
            else model.model.layer4[-1]
        )
        with self._inference_lock:
            logits, gradcam_overlay = generate_gradcam_overlay(
                model=model,
                target_layer=target_layer,
                input_tensor=tensor,
                rgb_image=rgb_image,
            )
        probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
        return probabilities, gradcam_overlay

    def predict_binary(self, image_bytes: bytes) -> dict[str, Any]:
        self.load_models()
        if self._binary_model is None:
            raise ModelUnavailableError(
                self._errors["binary"] or "Binary classification model is not loaded."
            )

        try:
            probabilities, gradcam_overlay = self._run_image_gradcam(
                self._binary_model, image_bytes
            )
            predicted_index = int(np.argmax(probabilities))
            return {
                "status": "prediction_ready",
                "mode": "binary",
                "predicted_class": IMAGE_CLASSES[predicted_index],
                "confidence": float(probabilities[predicted_index]),
                "class_probabilities": {
                    class_name: float(probabilities[index])
                    for index, class_name in enumerate(IMAGE_CLASSES)
                },
                "gradcam_overlay": gradcam_overlay,
                "message": "Binary prediction complete.",
            }
        except InvalidSampleError:
            raise
        except Exception as exc:
            raise InferenceError("Binary image inference failed.") from exc

    def predict_multiclass(self, image_bytes: bytes) -> dict[str, Any]:
        self.load_models()
        if self._multiclass_model is None:
            raise ModelUnavailableError(
                self._errors["multiclass"] or "Multiclass classification model is not loaded."
            )

        try:
            probabilities, gradcam_overlay = self._run_image_gradcam(
                self._multiclass_model, image_bytes
            )
            ordered = sorted(
                (
                    (self._multiclass_idx_to_class[index], float(probability))
                    for index, probability in enumerate(probabilities)
                    if index in self._multiclass_idx_to_class
                ),
                key=lambda item: item[1],
                reverse=True,
            )
            if len(ordered) != len(probabilities):
                raise ValueError("Model output does not match the saved class mapping.")
            predicted_class, confidence = ordered[0]
            return {
                "status": "prediction_ready",
                "mode": "multiclass",
                "predicted_class": predicted_class,
                "confidence": confidence,
                "class_probabilities": {name: probability for name, probability in ordered},
                "top5_predictions": [
                    {"class_name": name, "probability": probability}
                    for name, probability in ordered[:5]
                ],
                "gradcam_overlay": gradcam_overlay,
                "message": "Multiclass prediction complete.",
            }
        except InvalidSampleError:
            raise
        except Exception as exc:
            raise InferenceError("Multiclass image inference failed.") from exc

    def predict_ftir(self, file_bytes: bytes, filename: str) -> dict[str, Any]:
        self.load_models()
        if self._ftir_payload is None:
            raise ModelUnavailableError(
                self._errors["ftir"] or "FTIR spectral model is not loaded."
            )
        features = self._parse_spectral_bytes(file_bytes, filename)
        try:
            pipeline = self._ftir_payload["pipeline"]
            class_mapping = self._ftir_payload.get(
                "class_mapping", {0: "Pure", 1: "Adulterated"}
            )
            predicted_index = int(np.asarray(pipeline.predict(features)).reshape(-1)[0])
            predicted_class = str(class_mapping[predicted_index])
            if hasattr(pipeline, "predict_proba"):
                probabilities = np.asarray(pipeline.predict_proba(features))[0]
                estimator_classes = getattr(pipeline, "classes_", range(len(probabilities)))
                class_probabilities = {
                    str(class_mapping[int(index)]): float(probability)
                    for index, probability in zip(estimator_classes, probabilities)
                }
            else:
                class_probabilities = {
                    class_name: float(class_name == predicted_class)
                    for class_name in ("Pure", "Adulterated")
                }
            confidence = class_probabilities[predicted_class]
            concentration = None
            if predicted_class == "Adulterated":
                concentration_values = self._ftir_payload["conc_pipeline"].predict(features)
                concentration = round(float(np.asarray(concentration_values).reshape(-1)[0]), 2)
            return {
                "status": "prediction_ready",
                "mode": "ftir",
                "predicted_class": predicted_class,
                "confidence": confidence,
                "class_probabilities": class_probabilities,
                "estimated_concentration_percent": concentration,
                "message": "FTIR spectral prediction complete.",
            }
        except Exception as exc:
            raise InferenceError("FTIR spectral inference failed.") from exc

    @staticmethod
    def _parse_spectral_bytes(file_bytes: bytes, filename: str) -> np.ndarray:
        """Read a single numeric spectrum and resample it to the trained 1610 features."""
        extension = Path(filename).suffix.lower()
        try:
            if extension == ".npy":
                values = np.load(io.BytesIO(file_bytes), allow_pickle=False)
            elif extension == ".csv":
                frame = pd.read_csv(io.BytesIO(file_bytes), header=None)
                values = ModelService._numeric_spectrum(frame)
            elif extension in {".xlsx", ".xls"}:
                frame = pd.read_excel(io.BytesIO(file_bytes), header=None)
                values = ModelService._numeric_spectrum(frame)
            else:
                raise InvalidSampleError(
                    "Unsupported FTIR file extension. Expected CSV, XLSX, XLS, or NPY."
                )
        except InvalidSampleError:
            raise
        except Exception as exc:
            raise InvalidSampleError("Could not read the uploaded spectral data.") from exc

        try:
            spectrum = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InvalidSampleError("Spectral file must contain numeric intensity values.") from exc
        if spectrum.ndim == 2:
            if 1 in spectrum.shape:
                spectrum = spectrum.reshape(-1)
            elif spectrum.shape[0] == FTIR_FEATURE_COUNT:
                spectrum = spectrum[:, 0]
            elif spectrum.shape[1] == FTIR_FEATURE_COUNT:
                spectrum = spectrum[0, :]
            else:
                raise InvalidSampleError(
                    "Spectral file must contain one spectrum, not a multi-spectrum matrix."
                )
        else:
            spectrum = spectrum.reshape(-1)
        spectrum = spectrum[np.isfinite(spectrum)]
        if spectrum.size < 10:
            raise InvalidSampleError(
                f"Spectral file contains too few numeric values ({spectrum.size}; minimum 10)."
            )
        if spectrum.size != FTIR_FEATURE_COUNT:
            original_axis = np.linspace(0.0, 1.0, spectrum.size)
            target_axis = np.linspace(0.0, 1.0, FTIR_FEATURE_COUNT)
            spectrum = np.interp(target_axis, original_axis, spectrum)
        return spectrum.reshape(1, FTIR_FEATURE_COUNT)

    @staticmethod
    def _numeric_spectrum(frame: pd.DataFrame) -> np.ndarray:
        numeric = frame.apply(pd.to_numeric, errors="coerce")
        numeric = numeric.dropna(axis=1, how="all")
        if numeric.empty:
            raise InvalidSampleError("Spectral file contains no numeric intensity values.")

        intensity_columns = [
            column
            for column in numeric.columns
            if any(word in str(column).lower() for word in ("intensity", "absorbance", "signal"))
        ]
        if intensity_columns:
            return numeric[intensity_columns[0]].dropna().to_numpy()

        coordinate_markers = ("wavenumber", "wave number", "frequency", "cm-1", "cm⁻¹")
        coordinate_columns = []
        for column in numeric.columns:
            column_name = str(column).lower()
            samples = frame[column].head(6).astype(str).str.lower()
            if any(marker in column_name for marker in coordinate_markers) or samples.str.contains(
                "|".join(coordinate_markers), regex=True, na=False
            ).any():
                coordinate_columns.append(column)
        if coordinate_columns:
            numeric = numeric.drop(columns=coordinate_columns)
        if numeric.empty:
            raise InvalidSampleError("Spectral file contains no intensity column.")

        if numeric.shape[0] <= 2 and numeric.shape[1] >= 10:
            best_row = numeric.count(axis=1).idxmax()
            spectrum = numeric.loc[best_row].dropna().to_numpy()
            if spectrum.size >= 10:
                return spectrum
        valid_columns = [
            column for column in numeric.columns if numeric[column].count() >= 10
        ]
        if not valid_columns:
            raise InvalidSampleError("Spectral file contains too few numeric intensity values.")
        return numeric[valid_columns[0]].dropna().to_numpy()


model_service = ModelService()
