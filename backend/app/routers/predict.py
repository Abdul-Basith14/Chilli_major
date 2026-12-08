"""Unified image and FTIR prediction endpoint."""

import logging
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.app.config import settings
from backend.app.schemas.predict import PredictionResponse
from backend.app.services.model_service import (
    InferenceError,
    InvalidSampleError,
    ModelUnavailableError,
    model_service,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Prediction"])

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPECTRAL_EXTENSIONS = {".csv", ".xlsx", ".xls", ".npy"}
VALID_MODES = {"binary", "multiclass", "ftir"}


@router.post("/predict", response_model=PredictionResponse)
async def predict_sample(
    file: UploadFile | None = File(default=None),
    mode: str = Form(default="binary"),
) -> PredictionResponse:
    if file is None:
        raise HTTPException(status_code=400, detail="A sample file is required.")

    selected_mode = mode.strip().lower()
    if selected_mode not in VALID_MODES:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="Unsupported prediction mode. Choose binary, multiclass, or ftir.",
        )

    extension = Path(file.filename or "").suffix.lower()
    supported_extensions = SPECTRAL_EXTENSIONS if selected_mode == "ftir" else IMAGE_EXTENSIONS
    if extension not in supported_extensions:
        await file.close()
        supported = ", ".join(sorted(supported_extensions))
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type for {selected_mode} mode. Accepted extensions: {supported}.",
        )

    try:
        content = await file.read(settings.max_upload_bytes + 1)
        if not content:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        if len(content) > settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB upload limit.",
            )

        try:
            result = model_service.predict(
                file_bytes=content,
                filename=file.filename or "uploaded-sample",
                mode=selected_mode,
            )
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except InvalidSampleError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except InferenceError as exc:
            logger.exception("Prediction failed in %s mode.", selected_mode)
            raise HTTPException(
                status_code=500,
                detail="Prediction failed while processing this sample.",
            ) from exc

        result["filename"] = file.filename or "uploaded-sample"
        result["file_size_bytes"] = len(content)
        return PredictionResponse(**result)
    finally:
        await file.close()
