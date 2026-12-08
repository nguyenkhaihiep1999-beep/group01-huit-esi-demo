"""Automated verification tests for v3.0 Ordinal Cascade, Temporal Holdout & API."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from demo.inference import predict_case, read_registry
from fedmml_triage.config import CLASSES, LABS
from fedmml_triage.io import read_json
from fedmml_triage.metrics import CLINICAL_COST_MATRIX, compute_ordinal_metrics, expected_cost_decision
from fedmml_triage.temporal_audit import PROCESSED_V2, TEMPORAL_SPLIT_PLAN
from web.api.main import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


def test_double_isolated_2023_temporal_split_zero_leakage():
    plan = read_json(TEMPORAL_SPLIT_PLAN)
    assert plan["patient_overlap"] == 0
    assert plan["temporal_overlap"] == 0
    assert plan["historical_test_exposure"] is False

    tr = pd.read_csv(PROCESSED_V2 / "train_temporal_2020_2022.csv", dtype={"patient_id": str})
    va = pd.read_csv(PROCESSED_V2 / "val_temporal_2020_2022.csv", dtype={"patient_id": str})
    te = pd.read_csv(PROCESSED_V2 / "test_independent_2023.csv", dtype={"patient_id": str})

    assert len(set(tr.patient_id) & set(va.patient_id)) == 0
    assert len(set(tr.patient_id) & set(te.patient_id)) == 0
    assert len(set(va.patient_id) & set(te.patient_id)) == 0

    assert pd.to_datetime(tr.arrival_timestamp).dt.year.max() <= 2022
    assert pd.to_datetime(va.arrival_timestamp).dt.year.max() <= 2022
    assert pd.to_datetime(te.arrival_timestamp).dt.year.min() == 2023
    assert set(te.esi_level.unique()) == set(CLASSES)


def test_asymmetric_clinical_cost_matrix_properties():
    # Diagonal must be zero; undertriage must cost strictly more than overtriage for severe cases
    assert np.all(np.diag(CLINICAL_COST_MATRIX) == 0.0)
    assert CLINICAL_COST_MATRIX[0, 4] > CLINICAL_COST_MATRIX[0, 1] > CLINICAL_COST_MATRIX[3, 4]
    assert CLINICAL_COST_MATRIX[0, 4] > CLINICAL_COST_MATRIX[4, 0]
    assert CLINICAL_COST_MATRIX[1, 3] > CLINICAL_COST_MATRIX[3, 1]

    # When uncertain 50/50 between ESI 1 and ESI 3, Bayes cost decision must choose ESI 1
    p = np.array([[0.50, 0.0, 0.50, 0.0, 0.0]])
    assert int(expected_cost_decision(p)[0]) == 1


def test_ordinal_metrics_detect_distance_and_direction():
    y_true = np.array([1, 2, 3, 4, 5])
    pred_mild_err = np.array([1, 2, 3, 5, 4])       # only 4<->5 swapped
    pred_severe_err = np.array([5, 2, 3, 4, 1])     # 1<->5 swapped
    m_mild = compute_ordinal_metrics(y_true, pred_mild_err)
    m_sev = compute_ordinal_metrics(y_true, pred_severe_err)
    assert m_mild["quadratic_weighted_kappa"] > m_sev["quadratic_weighted_kappa"]
    assert m_mild["mean_clinical_cost"] < m_sev["mean_clinical_cost"]
    assert m_mild["ordinal_mae"] < m_sev["ordinal_mae"]


def test_sequential_cascade_trace_and_t0_lab_invariance():
    reg = read_registry()
    ex1 = reg["examples"][0]["input"]
    res = predict_case(ex1, "ordinal_cascade_t1")
    assert res["is_ordinal"] is True
    assert res["cascade_trace"] is not None
    assert len(res["cascade_trace"]["steps"]) == 4
    assert np.isclose(sum(res["scores"].values()), 1.0, atol=1e-5)

    # T0 model must be strictly invariant to lab changes (zero lab leakage)
    blank_labs = {**ex1, **{c: "" for c in LABS}}
    high_labs = {**ex1, "lactate": 10.0, "troponin": 5.0, "wbc": 35.0}
    r_a = predict_case(blank_labs, "ordinal_cascade_t0")
    r_b = predict_case(high_labs, "ordinal_cascade_t0")
    assert r_a["predicted_esi"] == r_b["predicted_esi"]
    np.testing.assert_allclose(list(r_a["scores"].values()), list(r_b["scores"].values()), atol=1e-12)


def test_stage4_complaint_isolation_does_not_leak_into_numeric_models():
    reg = read_registry()
    ex4 = dict(reg["examples"][3]["input"])
    a = {**ex4, "chief_complaint": "Cardiac arrest"}
    b = {**ex4, "chief_complaint": "Prescription refill"}
    # Numeric-only Ordinal Cascade T1 must ignore chief_complaint completely
    r_a = predict_case(a, "ordinal_cascade_t1")
    r_b = predict_case(b, "ordinal_cascade_t1")
    assert r_a["predicted_esi"] == r_b["predicted_esi"]
    np.testing.assert_allclose(list(r_a["scores"].values()), list(r_b["scores"].values()), atol=1e-12)


def test_api_v3_health_predict_and_training_figures(client):
    h = client.get("/api/v1/health")
    assert h.status_code == 200
    body = h.json()
    assert body["startup_sha256_ok"] is True
    assert body["models_verified_count"] == 8

    reg = read_registry()
    p = client.post("/api/v1/predict", json={"model_id": "ordinal_cascade_t1", "payload": reg["examples"][0]["input"]})
    assert p.status_code == 200
    pb = p.json()
    assert pb["is_ordinal"] is True
    assert pb["cascade_trace"] is not None
    assert len(pb["cascade_trace"]["steps"]) == 4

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


def test_pava_matches_sklearn_isotonic_regression_exactly():
    from sklearn.isotonic import IsotonicRegression
    from fedmml_triage.ordinal import pava_monotone_increasing

    rng = np.random.default_rng(2026)
    raw = rng.uniform(0.0, 1.0, size=(30, 4))
    proj = pava_monotone_increasing(raw)
    assert np.all(np.diff(proj, axis=1) >= -1e-12)
    iso = IsotonicRegression(increasing=True)
    x = np.arange(4, dtype=float)
    for i in range(len(raw)):
        expected = iso.fit_transform(x, raw[i])
        np.testing.assert_allclose(proj[i], expected, atol=1e-10)


def test_four_tier_calibration_and_holm_metrics():
    from fedmml_triage.metrics import (
        compute_four_tier_metrics,
        expected_calibration_error,
        holm_bonferroni,
        multiclass_brier_score,
    )

    y_true = np.array([1, 2, 3, 4, 5])
    y_pred = np.array([1, 2, 3, 5, 4])
    four = compute_four_tier_metrics(y_true, y_pred)
    assert four["four_tier_macro_f1"] == pytest.approx(1.0)
    assert four["four_tier_accuracy"] == pytest.approx(1.0)

    probs = np.eye(5)
    ece, _ = expected_calibration_error(y_true, probs)
    assert ece == pytest.approx(0.0)
    assert multiclass_brier_score(y_true, probs) == pytest.approx(0.0)

    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert adj[0] == pytest.approx(0.03)
    assert adj[1] == pytest.approx(0.08)
    assert adj[2] == pytest.approx(0.20)


def test_registry_unified_roles_temporal_models_and_zero_orphans():
    from fedmml_triage.compat import load_joblib_compat

    reg = read_registry()
    assert reg["demo_version"] == "2.5.0"
    assert reg["selected_model"] == "ordinal_cascade_t1"
    assert reg["models"]["ordinal_cascade_t1"]["model_role"] == "demo_default_interpretable"
    assert reg["models"]["ordinal_cascade_t1"]["selected_on_validation"] is False
    assert reg["models"]["cumulative_ordinal_cost"]["model_role"] == "cost_optimal_policy"
    assert reg["models"]["cumulative_ordinal_cost"]["selected_on_validation"] is True
    assert reg["models"]["ordinal_cascade_clinical"]["model_role"] == "upper_bound_stage4_complaint"

    models_dir = ROOT / "demo" / "artifacts" / "models"
    assert reg["provenance"]["packaged_training_split"] == "data/processed_v2/train_temporal_2020_2022.csv"
    expected_files = set()
    for mid, rec in reg["models"].items():
        assert rec.get("trained_on_split") == "train_temporal_2020_2022", f"{mid} not trained on 2020-2022"
        mpath = ROOT / "demo" / "artifacts" / rec["file"]
        expected_files.add(mpath.name)
        mdl = load_joblib_compat(mpath)
        assert list(mdl.classes_) == list(CLASSES)
    disk_files = {p.name for p in models_dir.glob("*.joblib")}
    assert disk_files == expected_files


def test_experiments_summary_exposes_excluded_validation_rows_and_extended_studies(client):
    res = client.get("/api/v1/experiments/summary")
    assert res.status_code == 200
    body = res.json()
    lf = body["lab_free_study"]
    assert lf is not None
    assert lf["all_validation_rows"] == 13124
    assert lf["validation_rows"] == 11982
    assert lf["excluded_validation_rows"] == 1142
    v3 = body["v3_ordinal_summary"]
    assert "nested_3x3_group_cv" in v3
    assert "full_factorial_2023" in v3
    assert "dimred_cluster_calibration_2023" in v3
    assert "cost_matrix_sensitivity_2023" in v3


def test_compat_loader_restores_remainder_cols_list():
    import sklearn.compose._column_transformer as ct_mod
    from fedmml_triage.compat import _ensure_sklearn_compat

    orig = getattr(ct_mod, "_RemainderColsList", None)
    try:
        if hasattr(ct_mod, "_RemainderColsList"):
            delattr(ct_mod, "_RemainderColsList")
        _ensure_sklearn_compat()
        assert hasattr(ct_mod, "_RemainderColsList")
        inst = ct_mod._RemainderColsList([1, 2, 3])
        assert list(inst) == [1, 2, 3]
    finally:
        if orig is not None:
            setattr(ct_mod, "_RemainderColsList", orig)


def test_temporal_split_plan_documents_audit_transparency_fields():
    plan = read_json(TEMPORAL_SPLIT_PLAN)
    assert plan["protocol"] == "patient_year_holdout_2023"
    assert plan["site_or_country_isolated"] is False
    assert plan["legacy_split_overlap"] is True
    assert plan["total_source_patients"] == 96
    assert plan["retained_patients"] == 89
    assert len(plan["dropped_patients_due_to_year_window"]) == 7


def test_demo_policy_differentiates_ordinal_vs_nominal_decision_shift():
    from demo.policy import assess_prediction

    shifted_result = {
        "predicted_esi": 2,
        "scores": {"1": 0.05, "2": 0.40, "3": 0.50, "4": 0.03, "5": 0.02},
        "missing_fields": [],
    }
    fh_rev = assess_prediction(shifted_result, {"algorithm": "CumulativeOrdinalClassifier", "uses_labs": True})
    assert any("Bayes" in r or "chi phí" in r for r in fh_rev["reasons"])
    casc_rev = assess_prediction(shifted_result, {"algorithm": "SequentialOrdinalCascade", "uses_labs": True})
    assert any("tuần tự" in r or "ngưỡng" in r for r in casc_rev["reasons"])


def test_batch_keeps_complaint_only_for_stage4_clinical_model():
    from demo.batch import read_batch_csv, score_batch

    reg = read_registry()
    row = {**reg["examples"][4]["input"], "chief_complaint": "Prescription refill"}
    csv_bytes = pd.DataFrame([row]).to_csv(index=False).encode("utf-8")
    _, sum_tab = score_batch(read_batch_csv(csv_bytes), "ordinal_cascade_t1")
    _, sum_clin = score_batch(read_batch_csv(csv_bytes), "ordinal_cascade_clinical")
    assert "chief_complaint" in sum_tab["stripped_columns"]
    assert "chief_complaint" not in sum_clin["stripped_columns"]


def test_api_health_exposes_unified_model_roles(client):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    by_id = {item["model_id"]: item for item in body["verified_models"]}
    assert by_id["ordinal_cascade_t1"]["model_role"] == "demo_default_interpretable"
    assert by_id["ordinal_cascade_t1"]["is_demo_default"] is True
    assert by_id["cumulative_ordinal_cost"]["model_role"] == "cost_optimal_policy"
    assert by_id["ordinal_cascade_clinical"]["model_role"] == "upper_bound_stage4_complaint"
