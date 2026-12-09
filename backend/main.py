"""ChilliGuard API application."""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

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
frontend_index = frontend_dist / "index.html"
if frontend_index.is_file():
    resolved_dist = frontend_dist.resolve()

    @app.get("/", include_in_schema=False)
    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str = "") -> FileResponse:
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not Found")
        if full_path:
            candidate = (resolved_dist / full_path).resolve()
            if resolved_dist in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(frontend_index)
else:

    @app.get("/", tags=["Root"])
    async def root() -> dict[str, str]:
        return {"service": "ChilliGuard API", "docs": "/docs"}
