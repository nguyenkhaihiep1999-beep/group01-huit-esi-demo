import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from fedmml_triage.config import CLASSES, CONTINUOUS, LOG_LABS, MISSING_FLAGS, TEMPORAL
from fedmml_triage.data import make_features
from fedmml_triage.decision import FrozenSoftVoting, ValidationDecisionClassifier, tune_class_weights, weighted_prediction
from fedmml_triage.models import FoldWeightedXGB, make_preprocessor


def raw_rows(n=20):
    rows = pd.DataFrame({name: np.full(n, 10.) for name in CONTINUOUS})
    return rows.assign(age=40., sex="F", site_id=1, country="DK", systolic_bp=120.,
                       diastolic_bp=80., heart_rate=75., temperature=37., spo2=98.,
                       respiratory_rate=16., arrival_timestamp="2026-01-01 12:00:00")


def test_missing_counts_and_derived_values_come_from_unimputed_row():
    rows = raw_rows()
    rows.loc[0, ["spo2", "troponin", "bnp"]] = np.nan
    rows.loc[1, ["heart_rate", "systolic_bp", "temperature"]] = [120, 80, 39]
    rows.loc[1, ["respiratory_rate", "spo2"]] = [21, 91]
    features = make_features(rows)
    assert features.loc[0, "missing_vitals_count"] == 1
    assert features.loc[0, "missing_labs_count"] == 2
    assert features.loc[0, MISSING_FLAGS].eq(1).all()
    assert features.loc[0, "shock_index"] == pytest.approx(75 / 120)
    assert features.loc[0, "mean_arterial_pressure"] == pytest.approx(280 / 3)
    assert features.loc[0, "pulse_pressure"] == 40
    assert features.loc[1, "danger_vital_count"] == 5
    rows.loc[0, "systolic_bp"] = 0
    assert pd.isna(make_features(rows).loc[0, "shock_index"])


def test_danger_thresholds_are_strict_and_unknown_vitals_are_not_normal_imputations():
    rows = raw_rows()
    rows.loc[0, ["heart_rate", "respiratory_rate", "spo2", "systolic_bp", "temperature"]] = [100, 20, 92, 90, 38]
    rows.loc[1, CONTINUOUS[1:8]] = np.nan
    rows.loc[2, "temperature"] = 35.9
    features = make_features(rows)
    assert features.loc[0, "danger_vital_count"] == 0
    assert features.loc[1, "missing_vitals_count"] == 7
    assert features.loc[1, "danger_vital_count"] == 0
    assert pd.isna(features.loc[1, "shock_index"])
    assert features.loc[2, "danger_vital_count"] == 1


def test_cyclic_time_wraps_at_midnight_week_and_year_without_raw_coordinates():
    rows = raw_rows()
    rows.loc[0:3, "arrival_timestamp"] = ["2026-12-31 23:00", "2027-01-01 00:00", "2027-01-01 01:00", None]
    features = make_features(rows)
    xy = features[["hour_sin", "hour_cos"]].to_numpy()
    assert np.linalg.norm(xy[0] - xy[1]) == pytest.approx(np.linalg.norm(xy[1] - xy[2]))
    assert np.linalg.norm(features.loc[0, ["month_sin", "month_cos"]].to_numpy(dtype=float)
                          - features.loc[1, ["month_sin", "month_cos"]].to_numpy(dtype=float)) < 0.52
    assert features.loc[3, TEMPORAL].isna().all()
    pre = make_preprocessor().fit(features)
    names = pre.get_feature_names_out()
    assert not any("arrival_hour" in name or "arrival_month" in name or "arrival_day_of_week" in name for name in names)


@pytest.mark.parametrize("algorithm", ["LogisticRegression", "RandomForest", "XGBoost"])
def test_log_transform_missing_policy_and_binary_flags(algorithm):
    rows = raw_rows()
    rows.loc[0, LOG_LABS + ["spo2"]] = np.nan
    rows.loc[1, LOG_LABS] = 0.
    features = make_features(rows)
    pre = make_preprocessor(algorithm).fit(features)
    result = pre.transform(features)
    names = list(pre.get_feature_names_out())
    for col in MISSING_FLAGS:
        np.testing.assert_array_equal(result[:, names.index(f"missing_flags__{col}")], features[col])
    assert sum("missing_flags__" in name for name in names) == 3
    assert not any("missingindicator" in name for name in names)
    log = pre.named_transformers_["log_labs"]
    clipped = log.named_steps["outlier"].transform(features[LOG_LABS])
    np.testing.assert_allclose(log.named_steps["log1p"].transform(clipped), np.log1p(clipped))
    assert np.isnan(result[0]).any() if algorithm == "XGBoost" else np.isfinite(result).all()
    # Transforming new extremes cannot alter fold-fitted statistics.
    before = log.named_steps["outlier"].upper_.copy()
    unseen = features.iloc[:1].copy()
    unseen[LOG_LABS] = 1e9
    pre.transform(unseen)
    np.testing.assert_array_equal(log.named_steps["outlier"].upper_, before)


def test_tuning_improves_ambiguous_4_5_and_identity_wins_ties():
    y = np.repeat(CLASSES, 5)
    probabilities = np.eye(5)[y - 1] * .9 + .02
    probabilities[y == 4] = [.02, .02, .02, .44, .50]
    weights, audit = tune_class_weights(y, probabilities)
    assert audit["tuned_macro_f1"] > audit["argmax_macro_f1"]
    np.testing.assert_array_equal(weighted_prediction(probabilities, weights), y)
    again, _ = tune_class_weights(y, probabilities)
    np.testing.assert_array_equal(weights, again)
    weights, audit = tune_class_weights(y, np.eye(5)[y - 1])
    np.testing.assert_array_equal(weights, np.ones(5))
    assert audit["tuned_macro_f1"] == 1


def test_serialized_decisions_and_soft_voting_use_native_probabilities_without_refit(tmp_path):
    X, y = make_features(raw_rows(25)), np.tile(CLASSES, 5)
    rf = Pipeline([("preprocessor", make_preprocessor("RandomForest")),
                   ("classifier", RandomForestClassifier(n_estimators=3, random_state=42))]).fit(X, y)
    xgb = Pipeline([("preprocessor", make_preprocessor("XGBoost")),
                    ("classifier", FoldWeightedXGB(n_estimators=3, n_jobs=1))]).fit(X, y)
    original = rf.predict_proba(X)
    classifier = rf.named_steps["classifier"]
    rf.steps[-1] = ("classifier", ValidationDecisionClassifier(classifier, (1, 1, 1, 2, .5)))
    np.testing.assert_allclose(rf.predict_proba(X), original)
    model = FrozenSoftVoting(rf, xgb, .25, (1, 1, 1, 2, .5))
    expected = .25 * original + .75 * xgb.predict_proba(X)
    np.testing.assert_allclose(model.predict_proba(X), expected)
    np.testing.assert_array_equal(model.predict(X), weighted_prediction(expected, model.class_weights))
    destination = tmp_path / "ensemble.joblib"
    joblib.dump(model, destination)
    loaded = joblib.load(destination)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    with pytest.raises(RuntimeError, match="fitted"):
        loaded.fit(X, y)


@pytest.mark.parametrize("probabilities", [np.full((5, 5), np.nan), np.ones((5, 5)), np.ones((5, 4))])
def test_decision_tuning_rejects_invalid_probability_contract(probabilities):
    with pytest.raises(ValueError, match="distributions"):
        tune_class_weights(CLASSES, probabilities)


def test_training_lock_and_receipt_cover_tuned_models_and_ensemble(tmp_path, monkeypatch):
    from sklearn.linear_model import LogisticRegression
    from fedmml_triage import experiment
    from fedmml_triage.io import sha256

    processed, out = tmp_path / "processed", tmp_path / "run"
    processed.mkdir()
    (out / "models").mkdir(parents=True)
    parts = {}
    for split, n in [("train", 50), ("validation", 25), ("test", 25)]:
        rows = raw_rows(n).assign(esi_level=np.tile(CLASSES, n // 5),
                                  patient_id=[f"{split}-{i // 5}" for i in range(n)])
        rows.to_csv(processed / f"{split}.csv", index=False)
        parts[split] = rows
    source = processed / "train.csv"
    monkeypatch.setattr(experiment, "SOURCE", source)
    monkeypatch.setattr(experiment, "PROCESSED", processed)
    monkeypatch.setattr(experiment, "PROTOCOL", {"search_iterations_per_algorithm": 1, "soft_voting_rf_weights": [.5]})
    spaces = {"LogisticRegression": (LogisticRegression(max_iter=100), {"classifier__C": [1.]}),
              "RandomForest": (RandomForestClassifier(n_estimators=2, random_state=42), {"classifier__max_depth": [2]}),
              "XGBoost": (FoldWeightedXGB(n_estimators=2, n_jobs=1), {"classifier__max_depth": [2]})}
    monkeypatch.setattr(experiment, "model_spaces", lambda: spaces)
    folds, _ = experiment.group_folds(parts["train"])
    context = {"out": out, "run_id": "integration", "train": parts["train"], "validation": parts["validation"],
               "X_train": make_features(parts["train"]), "y_train": parts["train"].esi_level.to_numpy(),
               "X_validation": make_features(parts["validation"]), "y_validation": parts["validation"].esi_level.to_numpy(),
               "folds": folds, "identity": {"source_sha256": sha256(source),
                   "split_hashes": {split: sha256(processed / f"{split}.csv") for split in parts}}}
    results = {name: experiment.tune_algorithm(context, name) for name in spaces}
    lock = experiment.lock_models(context, results)
    assert set(lock["models"]) == set(spaces) | {"SoftVoting"}
    for record in lock["models"].values():
        assert record["decision_tuning"]["source"] == "train_oof_cv"
    # Verify validation labels cannot influence tuned decision or ensemble weights.
    perturbed = dict(context, y_validation=np.roll(context["y_validation"], 1))
    out2 = tmp_path / "run2"
    (out2 / "models").mkdir(parents=True)
    perturbed["out"] = out2
    results2 = {name: experiment.tune_algorithm(perturbed, name) for name in spaces}
    lock2 = experiment.lock_models(perturbed, results2)
    for name in lock["models"]:
        assert lock2["models"][name]["decision_tuning"]["class_weights"] == lock["models"][name]["decision_tuning"]["class_weights"]
    assert lock2["models"]["SoftVoting"]["best_parameters"] == lock["models"]["SoftVoting"]["best_parameters"]
    report = experiment.evaluate_final(context, lock, update_latest=False)
    assert set(report["test_metrics"]) == set(lock["models"])
    assert experiment.lock_models(context, results) == lock

    def forbidden(*args, **kwargs):
        raise AssertionError("Receipt reuse must not parse test data or deserialize models")

    monkeypatch.setattr(experiment.pd, "read_csv", forbidden)
    monkeypatch.setattr(experiment.joblib, "load", forbidden)
    assert experiment.evaluate_final(context, lock, update_latest=False) == report
