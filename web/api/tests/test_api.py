"""Contract, parity, safety-guard and batch tests for the FedMML ESI FastAPI backend."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.inference import predict_case, read_registry
from demo.policy import assess_prediction
from fedmml_triage.config import BOUNDS, LABS
from web.api.main import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


def test_health_verifies_all_eight_models_at_startup(client):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["startup_sha256_ok"] is True
    assert body["models_verified_count"] == 8
    assert len(body["verified_models"]) == 8
    assert all(item["verified"] and len(item["sha256"]) == 64 for item in body["verified_models"])


def test_registry_exposes_schema_and_five_train_examples(client):
    res = client.get("/api/v1/registry")
    assert res.status_code == 200
    body = res.json()
    assert body["selected_model"] == "ordinal_cascade_t1"
    assert body["classes"] == [1, 2, 3, 4, 5]
    assert len(body["models"]) == 8
    assert len(body["examples"]) == 5
    assert "clinical_notes" in body["schema"]["forbidden_columns"]


def test_predict_endpoint_matches_demo_inference_exactly_for_all_models_and_examples(client):
    registry = read_registry()
    for model_id in registry["models"]:
        for example in registry["examples"]:
            expected = predict_case(example["input"], model_id)
            expected_review = assess_prediction(expected, registry["models"][model_id])
            res = client.post("/api/v1/predict", json={"model_id": model_id, "payload": example["input"]})
            assert res.status_code == 200
            body = res.json()
            assert body["predicted_esi"] == expected["predicted_esi"]
            np.testing.assert_allclose(
                [body["scores"][str(c)] for c in range(1, 6)],
                [expected["scores"][str(c)] for c in range(1, 6)],
                atol=1e-12,
                rtol=1e-12,
            )
            assert body["review"]["status"] == expected_review["status"]
            assert (body["emergency_report"] is not None) == (body["predicted_esi"] in (1, 2))


@pytest.mark.parametrize(
    "overrides",
    [
        {"age": 0},
        {"age": 17},
        {"age": 101},
        {"systolic_bp": 64, "diastolic_bp": 111},
        {"systolic_bp": 80, "diastolic_bp": 80},
        {"heart_rate": ""},
        {"spo2": ""},
        {"esi_level": 1},
        {"clinical_notes": "leak"},
        {"arrival_timestamp": "2026-01-01T12:00:00+07:00"},
    ],
)
def test_predict_rejects_invalid_or_forbidden_inputs_with_422(client, overrides):
    payload = {**read_registry()["examples"][2]["input"], **overrides}
    res = client.post("/api/v1/predict", json={"model_id": "ordinal_cascade_t1", "payload": payload})
    assert res.status_code == 422
    assert res.json()["detail"]


def test_t0_lab_free_model_ignores_lab_values_through_api(client):
    base = dict(read_registry()["examples"][2]["input"])
    blank_labs = {**base, **{col: "" for col in LABS}}
    mid_labs = {**base, **{col: sum(BOUNDS[col]) / 2 for col in LABS}}
    res_blank = client.post("/api/v1/predict", json={"model_id": "ordinal_cascade_t0", "payload": blank_labs})
    res_mid = client.post("/api/v1/predict", json={"model_id": "ordinal_cascade_t0", "payload": mid_labs})
    assert res_blank.status_code == 200 and res_mid.status_code == 200
    a, b = res_blank.json(), res_mid.json()
    assert a["predicted_esi"] == b["predicted_esi"]
    np.testing.assert_allclose(list(a["scores"].values()), list(b["scores"].values()), atol=1e-12)
    assert set(LABS) <= set(a["ignored_fields"])
    assert not (set(LABS) & set(a["missing_fields"]))


def test_compare_endpoint_returns_all_eight_models_and_consensus(client):
    payload = read_registry()["examples"][0]["input"]
    res = client.post(
        "/api/v1/predict/compare",
        json={"primary_model_id": "ordinal_cascade_t1", "payload": payload},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["primary"]["model_id"] == "ordinal_cascade_t1"
    assert len(body["comparisons"]) == 8
    assert body["consensus"]["total_models"] == 8
    assert 1 <= body["consensus"]["agreement_count"] <= 8


def test_experiments_summary_and_figures_return_valid_responses(client):
    res = client.get("/api/v1/experiments/summary")
    assert res.status_code == 200
    body = res.json()
    assert len(body["historical_models"]) == 8
    assert body["v3_ordinal_summary"] is not None
    assert body["independent_2023_test_rows"] == 4729

    for fig in [
        "00_so_do_tuan_tu_esi_1_5.png",
        "01_training_loss_curves.png",
        "02_learning_curves_sample_size.png",
        "03_regularization_validation_curve.png",
        "04_nominal_vs_ordinal_comparison.png",
        "05_independent_2023_confusion_matrices.png",
        "06_complaint_noise_robustness.png",
        "07_lda_and_calibration.png",
        "08_spearman_and_kmeans_pca.png",
    ]:
        f_res = client.get(f"/api/v1/experiments/figures/{fig}")
        assert f_res.status_code == 200
        assert f_res.headers["content-type"] == "image/png"


def test_batch_csv_strips_forbidden_columns_and_reports_row_errors(client):
    examples = read_registry()["examples"]
    good_row = {**examples[0]["input"], "patient_id": "SIM-1", "clinical_notes": "should strip"}
    bad_row = {**examples[1]["input"], "systolic_bp": 60, "diastolic_bp": 110, "patient_id": "SIM-2", "clinical_notes": "bad"}
    csv_bytes = pd.DataFrame([good_row, bad_row]).to_csv(index=False).encode("utf-8")
    res = client.post(
        "/api/v1/predict/batch",
        data={"model_id": "baseline_XGBoost"},
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total_rows"] == 2
    assert body["succeeded_rows"] == 1
    assert body["failed_rows"] == 1
    assert {"patient_id", "clinical_notes"} <= set(body["stripped_forbidden_columns"])
    assert body["rows"][0]["ok"] is True
    assert body["rows"][1]["ok"] is False
    assert "tâm thu" in body["rows"][1]["error"]


def test_spa_root_is_served_and_unknown_api_stays_404(client):
    dist_index = ROOT / "web" / "ui" / "dist" / "index.html"
    assert dist_index.is_file()
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "text/html" in root_res.headers["content-type"]
    assert '<div id="root"></div>' in root_res.text

    missing_api = client.get("/api/v1/does-not-exist")
    assert missing_api.status_code == 404


def test_batch_csv_accepts_semicolon_excel_files_and_rejects_missing_columns(client):
    examples = read_registry()["examples"]
    csv_bytes = pd.DataFrame([examples[0]["input"], examples[2]["input"]]).to_csv(index=False, sep=";").encode("utf-8-sig")
    res = client.post(
        "/api/v1/predict/batch",
        data={"model_id": "ordinal_cascade_t0"},
        files={"file": ("excel.csv", csv_bytes, "text/csv")},
    )
    assert res.status_code == 200
    assert res.json()["succeeded_rows"] == 2

    res_bad = client.post(
        "/api/v1/predict/batch",
        data={"model_id": "baseline_XGBoost"},
        files={"file": ("bad.csv", b"age,sex\n30,F\n", "text/csv")},
    )
    assert res_bad.status_code == 400
    assert "thiếu cột bắt buộc" in res_bad.json()["detail"]


def test_batch_csv_rejects_oversized_upload(client):
    from demo.batch import MAX_BATCH_BYTES

    res = client.post(
        "/api/v1/predict/batch",
        data={"model_id": "baseline_XGBoost"},
        files={"file": ("big.csv", b"a" * (MAX_BATCH_BYTES + 1), "text/csv")},
    )
    assert res.status_code == 413
