"""ChilliGuard API application."""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import settings
from backend.app.routers import dataset, health, model, predict
from backend.app.services.model_service import model_service


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(model_service.load_models)
    yield


app = FastAPI(
    title="ChilliGuard API",
    description="API for chilli-powder image and FTIR adulteration detection.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api")
app.include_router(predict.router, prefix="/api")
app.include_router(model.router, prefix="/api")
app.include_router(dataset.router, prefix="/api")

frontend_dist = settings.project_root / "frontend" / "dist"
if (frontend_dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
else:

    @app.get("/", tags=["Root"])
    async def root() -> dict[str, str]:
        return {"service": "ChilliGuard API", "docs": "/docs"}
