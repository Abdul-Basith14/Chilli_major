"""Liveness endpoint."""

from datetime import datetime, timezone

from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "ChilliGuard API",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": "0.1.0",
    }
