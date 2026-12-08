"""Health and cryptographic startup integrity endpoint."""

from fastapi import APIRouter, Request

from ..services.triage_service import verify_startup

router = APIRouter(tags=["health"])


@router.get("/health")
def get_health(request: Request):
    cached = getattr(request.app.state, "startup_audit", None)
    if cached is not None:
        return cached
    return verify_startup()
