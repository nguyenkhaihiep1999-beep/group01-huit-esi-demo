"""Registry metadata, feature bounds, and train-only examples endpoint."""

from fastapi import APIRouter, HTTPException

from ..services.triage_service import get_registry_payload

router = APIRouter(tags=["registry"])


@router.get("/registry")
def get_registry():
    try:
        return get_registry_payload()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None
