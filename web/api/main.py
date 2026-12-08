"""FastAPI application entrypoint for FedMML ESI 1-5 research web service."""

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .routes import experiments, health, predict, registry
from .services.triage_service import verify_startup

UI_DIST = Path(__file__).resolve().parents[1] / "ui" / "dist"


def _allowed_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    if raw.strip():
        return [item.strip() for item in raw.split(",") if item.strip()]
    return [
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail-fast cryptographic verification of registry and all 8 frozen models.
    app.state.startup_audit = verify_startup()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="FedMML ESI 1-5 Research API",
        description=(
            "REST API cho hệ thống phân loại ưu tiên cấp cứu ESI 1–5 (GROUP01 HUIT · FedMML). "
            "Dữ liệu tổng hợp phục vụ nghiên cứu, không dùng chẩn đoán hay quyết định lâm sàng."
        ),
        version="2.5.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    api_prefix = "/api/v1"
    app.include_router(health.router, prefix=api_prefix)
    app.include_router(registry.router, prefix=api_prefix)
    app.include_router(predict.router, prefix=api_prefix)
    app.include_router(experiments.router, prefix=api_prefix)

    # Optionally serve the built React SPA when web/ui/dist is present.
    if (UI_DIST / "index.html").is_file():
        assets_dir = UI_DIST / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="ui-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            if full_path.startswith("api/") or full_path in {"docs", "redoc", "openapi.json"}:
                raise HTTPException(status_code=404, detail="Not Found")
            candidate = (UI_DIST / full_path).resolve()
            if full_path and candidate.is_relative_to(UI_DIST.resolve()) and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(
                UI_DIST / "index.html",
                headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
            )

    return app


app = create_app()
