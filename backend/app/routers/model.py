"""Model status and evaluation metadata endpoints."""

from fastapi import APIRouter

from backend.app.services.dataset_service import dataset_service
from backend.app.services.model_service import model_service

router = APIRouter(tags=["Model"])


@router.get("/model")
@router.get("/model/status")
async def get_model_status() -> dict:
    model_service.load_models()
    return model_service.status_payload()


@router.get("/model/metrics")
async def get_model_metrics() -> dict:
    return dataset_service.model_metrics()
