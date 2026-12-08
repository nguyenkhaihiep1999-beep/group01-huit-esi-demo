"""Read-only endpoints exposing frozen ordinal experiments and training figures."""

from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from demo.inference import ARTIFACTS
from ..services.triage_service import get_experiments_summary

router = APIRouter(tags=["experiments"])
FIG_DIR = (ARTIFACTS / "figures").resolve()


@router.get("/experiments/summary")
def get_experiments():
    try:
        return get_experiments_summary()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None


@router.get("/experiments/figures/{filename}")
def get_experiment_figure(filename: str):
    if "/" in filename or "\\" in filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Tên tệp biểu đồ không hợp lệ.")
    target = (FIG_DIR / filename).resolve()
    if not target.is_relative_to(FIG_DIR) or not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy biểu đồ.")
    return FileResponse(target, media_type="image/png")
