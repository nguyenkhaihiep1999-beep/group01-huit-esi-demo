"""Single-case, 8-model comparison and CSV batch prediction endpoints."""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..schemas import BatchResponse, CompareRequest, CompareResponse, PredictRequest, PredictResponse
from ..services.triage_service import (
    MAX_BATCH_BYTES,
    format_validation_error,
    predict_batch_csv,
    predict_compare,
    predict_single,
)

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictResponse)
def post_predict(body: PredictRequest):
    try:
        return predict_single(body.model_id, body.payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=format_validation_error(exc)) from None
    except (OSError, AttributeError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"Không thể nạp mô hình: {exc}") from None


@router.post("/predict/compare", response_model=CompareResponse)
def post_predict_compare(body: CompareRequest):
    try:
        return predict_compare(body.primary_model_id, body.payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=format_validation_error(exc)) from None
    except (OSError, AttributeError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"Không thể nạp mô hình: {exc}") from None


@router.post("/predict/batch", response_model=BatchResponse)
def post_predict_batch(
    file: UploadFile = File(...),
    model_id: str = Form("ordinal_cascade_t1"),
):
    # Plain "def" runs in the thread pool, so a 500-row batch does not block
    # other requests. Read at most limit + 1 bytes to reject oversized uploads.
    raw = file.file.read(MAX_BATCH_BYTES + 1)
    if len(raw) > MAX_BATCH_BYTES:
        raise HTTPException(status_code=413, detail=f"Tệp quá lớn (tối đa {MAX_BATCH_BYTES // (1024 * 1024)} MB).")
    try:
        return predict_batch_csv(raw, model_id=model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=format_validation_error(exc)) from None
    except (OSError, AttributeError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"Không thể nạp mô hình: {exc}") from None