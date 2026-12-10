"""Dataset metadata and chart endpoints."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.app.services.dataset_service import dataset_service

router = APIRouter(prefix="/dataset", tags=["Dataset"])


@router.get("")
@router.get("/status")
async def get_dataset_status() -> dict:
    return dataset_service.status()


@router.post("/inspect")
async def inspect_dataset() -> dict:
    return dataset_service.inspect()


@router.get("/report")
async def get_dataset_report() -> dict:
    return dataset_service.report()


@router.get("/charts/{chart_name}")
async def get_dataset_chart(chart_name: str) -> FileResponse:
    chart = dataset_service.chart_path(chart_name)
    if chart is None:
        raise HTTPException(status_code=404, detail="Dataset chart was not found.")
    return FileResponse(chart)


@router.get("/gradcam")
async def list_gradcam_examples() -> dict:
    return dataset_service.gradcam_examples()


@router.get("/gradcam/{chart_name}")
async def get_gradcam_chart(chart_name: str) -> FileResponse:
    chart = dataset_service.gradcam_chart_path(chart_name)
    if chart is None:
        raise HTTPException(status_code=404, detail="Grad-CAM figure was not found.")
    return FileResponse(chart)


@router.get("/ftir-charts/{chart_name}")
async def get_ftir_chart(chart_name: str) -> FileResponse:
    chart = dataset_service.ftir_chart_path(chart_name)
    if chart is None:
        raise HTTPException(status_code=404, detail="FTIR dataset chart was not found.")
    return FileResponse(chart)
