import numpy as np
import pandas as pd
import pytest

from fedmml_triage.config import CATEGORICAL, CLASSES, CONTINUOUS, FEATURES, FORBIDDEN, TARGET
from fedmml_triage.data import clean_data, make_features, split_patients
from fedmml_triage.experiment import group_folds
from fedmml_triage.metrics import evaluate_predictions, select_winner
from fedmml_triage.models import FoldWeightedXGB, TrainQuantileClipper, make_preprocessor


def frame():
    rows = []
    for patient in range(20):
        for level in CLASSES:
            row = {name: 10.0 for name in CONTINUOUS}
            row.update(patient_id=f"P{patient}", encounter_id=f"P{patient}-{level}", esi_level=level,
                       age=40, sex="F", site_id=1, country="Denmark", arrival_timestamp="2026-01-01T12:00:00",
                       systolic_bp=120, diastolic_bp=80, heart_rate=75, respiratory_rate=16, temperature=37, spo2=98,
                       pain_score=level, sodium=140, potassium=4, chief_complaint="ESI 5", clinical_notes="target leak")
            rows.append(row)
    return pd.DataFrame(rows)


def test_cleaning_preserves_missingness_and_sanitizes_invalid_values():
    data = frame()
    data.loc[0, "spo2"] = 150
    data.loc[1, "troponin"] = -5
    data.loc[2, "glucose"] = np.nan
    original = data.copy(deep=True)
    cleaned, report = clean_data(data)
    assert cleaned.loc[[0, 1, 2], ["spo2", "troponin", "glucose"]].isna().to_numpy().diagonal().all()
    assert report["total_invalid_numeric_values"] == 2
    pd.testing.assert_frame_equal(data, original)


def test_conflicting_encounter_is_rejected():
    data = frame()
    data.loc[1, "encounter_id"] = data.loc[0, "encounter_id"]
    with pytest.raises(ValueError, match="Conflicting"):
        clean_data(data)


def test_identifiers_labels_and_leaky_text_never_enter_features():
    features = make_features(frame())
    assert list(features.columns) == FEATURES
    assert not (set(features.columns) & set(FORBIDDEN))
    assert features.arrival_hour.eq(12).all()


def test_patient_split_is_disjoint_and_complete():
    data = frame()
    parts = split_patients(data)
    assert sum(len(p) for p in parts.values()) == len(data)
    assert not (set(parts["train"].patient_id) & set(parts["test"].patient_id))
    assert not (set(parts["validation"].patient_id) & set(parts["test"].patient_id))


def test_overlapping_frozen_split_is_rejected():
    data = frame()
    plan = {"patients": {"train": ["P0"], "validation": ["P0"], "test": ["P1"]}}
    with pytest.raises(ValueError, match="leakage"):
        split_patients(data, plan)


def test_cv_never_mixes_patients():
    data = frame()
    folds, report = group_folds(data)
    assert len(folds) == 3
    assert report.patient_overlap.eq(0).all()
    for train, validation in folds:
        assert not (set(data.iloc[train].patient_id) & set(data.iloc[validation].patient_id))


def test_outlier_bounds_do_not_learn_from_validation():
    clip = TrainQuantileClipper(lower=.1, upper=.9).fit(np.array([[0.], [10.], [20.], [30.]]))
    before = clip.upper_.copy()
    result = clip.transform([[1e9]])
    np.testing.assert_array_equal(clip.upper_, before)
    assert result[0, 0] == 27


def test_missing_and_unknown_categories_have_finite_encoded_output():
    data = make_features(frame())
    data.loc[0, "glucose"] = np.nan
    pre = make_preprocessor().fit(data)
    unseen = data.iloc[:1].copy()
    unseen["country"] = "UNSEEN"
    assert np.isfinite(pre.transform(unseen)).all()


def test_perfect_predictions_have_perfect_macro_metrics_and_auc():
    y = np.array(list(CLASSES) * 2)
    probabilities = np.eye(5)[y - 1]
    metrics = evaluate_predictions(y, y, probabilities)
    assert metrics["macro_f1"] == metrics["macro_recall"] == metrics["roc_auc_macro_ovr"] == 1
    assert np.trace(metrics["confusion_matrix"]) == len(y)


def test_invalid_probability_order_or_mass_is_rejected():
    y = np.array(CLASSES)
    with pytest.raises(ValueError, match="distribution"):
        evaluate_predictions(y, y, np.ones((5, 5)))


def test_validation_winner_ties_are_order_independent():
    values = {"macro_f1": .7, "macro_recall": .8, "roc_auc_macro_ovr": .9}
    assert select_winner({"XGBoost": values, "RandomForest": values}) == select_winner({"RandomForest": values, "XGBoost": values})


def test_xgboost_preserves_esi_label_and_probability_order():
    rng = np.random.default_rng(42)
    X, y = rng.normal(size=(50, 4)), np.tile(np.array(CLASSES), 10)
    clf = FoldWeightedXGB(n_estimators=3, max_depth=2, n_jobs=1, weight_mode="balanced").fit(X, y)
    assert clf.classes_.tolist() == list(CLASSES)
    assert set(clf.predict(X)) <= set(CLASSES)
    assert clf.predict_proba(X).shape == (50, 5)
    assert np.allclose(clf.predict_proba(X).sum(axis=1), 1)


def test_modified_artifact_is_rejected_before_loading_model_or_test(tmp_path, monkeypatch):
    from fedmml_triage import experiment
    from fedmml_triage.io import sha256
    source = tmp_path / "source.csv"
    source.write_text("source", encoding="utf-8")
    processed = tmp_path / "processed"
    processed.mkdir()
    split_hashes = {}
    for name in ["train", "validation", "test"]:
        path = processed / f"{name}.csv"
        path.write_text(name, encoding="utf-8")
        split_hashes[name] = sha256(path)
    artifact, cv = tmp_path / "model.joblib", tmp_path / "cv.csv"
    artifact.write_bytes(b"original model")
    cv.write_text("original CV", encoding="utf-8")
    lock = {"identity": {"source_sha256": sha256(source), "split_hashes": split_hashes},
            "models": {"XGBoost": {"artifact": {"file": artifact.name, "sha256": sha256(artifact)},
                                    "cv_results": {"file": cv.name, "sha256": sha256(cv)}}}}
    artifact.write_bytes(b"changed model")
    monkeypatch.setattr(experiment, "SOURCE", source)
    monkeypatch.setattr(experiment, "PROCESSED", processed)
    def forbidden(*args, **kwargs):
        raise AssertionError("Test data/model must not load when artifact checksum is wrong")
    monkeypatch.setattr(experiment.joblib, "load", forbidden)
    monkeypatch.setattr(experiment.pd, "read_csv", forbidden)
    with pytest.raises(ValueError, match="model checksum"):
        experiment.evaluate_final({"out": tmp_path}, lock)


def test_existing_receipt_reuses_report_without_reading_test(tmp_path, monkeypatch):
    from fedmml_triage import experiment
    from fedmml_triage.io import sha256, write_json
    lock = {"run_id": "verified-run"}
    write_json(tmp_path / "model_lock.json", lock)
    report = {"run_id": "verified-run", "selected_on_validation": "XGBoost"}
    write_json(tmp_path / "test_metrics.json", report)
    write_json(tmp_path / "evaluation_receipt.json", {
        "model_lock_sha256": sha256(tmp_path / "model_lock.json"),
        "report_sha256": sha256(tmp_path / "test_metrics.json"), "prediction_sha256": {},
    })
    verified = []
    monkeypatch.setattr(experiment, "verify_lock", lambda locked, out: verified.append(True))
    def forbidden(*args, **kwargs):
        raise AssertionError("Cached evaluation must not reread test or rerun inference")
    monkeypatch.setattr(experiment.pd, "read_csv", forbidden)
    monkeypatch.setattr(experiment.joblib, "load", forbidden)
    assert experiment.evaluate_final({"out": tmp_path}, lock) == report
    assert verified == [True]
