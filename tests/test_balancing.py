import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from fedmml_triage.balancing.estimators import BalancedTrainingClassifier, STRATEGIES, prepare_training
from fedmml_triage.balancing.study import eligible_for_promotion
from fedmml_triage.config import CLASSES
from fedmml_triage.models import FoldWeightedXGB


def labels():
    return np.repeat(CLASSES, [4, 9, 25, 15, 5])


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_training_indices_are_local_and_reproducible(strategy):
    y = labels()
    indices, weights, audit = prepare_training(y, strategy)
    again, _, _ = prepare_training(y, strategy)
    np.testing.assert_array_equal(indices, again)
    assert indices.min() >= 0 and indices.max() < len(y)
    assert set(y[indices]) == set(CLASSES)
    assert audit["indices_within_fit_rows"]
    if weights is not None:
        assert len(weights) == len(indices)
        assert np.isfinite(weights).all() and (weights > 0).all()
        assert weights.mean() == pytest.approx(1)


def test_sampling_only_changes_the_intended_class_and_does_not_double_weight():
    y = labels()
    over, weights, over_audit = prepare_training(y, "oversample_5_to_4")
    under, under_weights, under_audit = prepare_training(y, "undersample_4_to_5")
    assert weights is under_weights is None
    assert over_audit["class_counts_after"] == {"1": 4, "2": 9, "3": 25, "4": 15, "5": 15}
    assert under_audit["class_counts_after"] == {"1": 4, "2": 9, "3": 25, "4": 5, "5": 5}
    assert set(over) == set(range(len(y)))
    assert len(np.unique(under)) == len(under)


def test_fold_local_weights_and_custom_multipliers():
    y = labels()
    _, balanced, _ = prepare_training(y, "balanced_global")
    for c in CLASSES:
        assert balanced[y == c].sum() == pytest.approx(len(y) / 5)
    _, softer, _ = prepare_training(y, "balanced_45_soft")
    _, boosted, _ = prepare_training(y, "balanced_5_boost")
    assert softer[y == 5].sum() / softer[y == 3].sum() == pytest.approx(.5)
    assert softer[y == 4].sum() / softer[y == 3].sum() == pytest.approx(.85)
    assert boosted[y == 5].sum() / boosted[y == 3].sum() == pytest.approx(2)


class SpyClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, class_weight=None):
        self.class_weight = class_weight

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.array(CLASSES)
        self.fit_X_ = np.asarray(X).copy()
        self.fit_y_ = np.asarray(y).copy()
        self.fit_weights_ = sample_weight
        return self

    def predict_proba(self, X):
        return np.full((len(X), 5), .2)


def test_predictions_do_not_resample_or_refit_and_disable_double_class_weight():
    y = labels()
    X = np.arange(len(y), dtype=float).reshape(-1, 1)
    model = BalancedTrainingClassifier(SpyClassifier(class_weight="balanced"), "oversample_5_to_4").fit(X, y)
    before = model.sample_indices_.copy()
    unseen = np.array([[10000.], [10001.], [10002.]])
    assert model.predict(unseen).shape == (3,)
    assert model.predict_proba(unseen).shape == (3, 5)
    assert model.estimator_.fit_X_.max() < len(y)
    assert model.estimator_.class_weight is None
    assert model.estimator_.fit_weights_ is None
    np.testing.assert_array_equal(model.sample_indices_, before)


@pytest.mark.parametrize("strategy", ["balanced_45_soft", "oversample_5_to_4"])
def test_xgboost_custom_weights_and_sampling_preserve_esi_probability_order(strategy):
    y = labels()
    X = np.random.default_rng(42).normal(size=(len(y), 4))
    model = BalancedTrainingClassifier(FoldWeightedXGB(n_estimators=3, max_depth=2, n_jobs=1), strategy).fit(X, y)
    assert model.estimator_.classes_.tolist() == [0, 1, 2, 3, 4]
    assert model.classes_.tolist() == list(CLASSES)
    assert set(model.predict(X)) <= set(CLASSES)
    assert np.allclose(model.predict_proba(X).sum(axis=1), 1)


def test_promotion_requires_macro_f1_and_esi5_f1_without_excess_recall_loss():
    base = {"macro_f1": .75, "recall_esi_1": .95, "recall_esi_2": .97,
            "per_class": {"5": {"f1-score": .17}}}
    good = {**base, "macro_f1": .76, "per_class": {"5": {"f1-score": .18}}}
    assert eligible_for_promotion(good, base)
    assert not eligible_for_promotion(base, base)
    assert not eligible_for_promotion({**good, "recall_esi_1": .93}, base)
    assert not eligible_for_promotion({**good, "per_class": {"5": {"f1-score": .16}}}, base)


def test_rejected_balancing_keeps_previous_metrics_without_reading_test(tmp_path, monkeypatch):
    from fedmml_triage.balancing import study
    from fedmml_triage.io import sha256, write_json
    base_out = tmp_path / "baseline"
    base_out.mkdir()
    out = tmp_path / "balancing"
    out.mkdir()
    base_metrics = {"macro_f1": .77}
    write_json(base_out / "test_metrics.json", {"test_metrics": {"RandomForest": base_metrics},
                                              "test_rows": 100, "test_patients": 10})
    write_json(base_out / "evaluation_receipt.json", {"report_sha256": sha256(base_out / "test_metrics.json")})
    selection = {"promoted": False, "selected_algorithm": "RandomForest", "selected_strategy": "baseline",
                 "baseline_winner": "RandomForest", "candidate_results": {}}
    write_json(out / "selection_lock.json", selection)
    context = {"out": out, "baseline_out": base_out, "baseline_lock": {}, "study_id": "test",
               "identity": {"baseline_run_id": "base", "split_hashes": {"test": "unchanged"}}}
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study, "verify_lock", lambda *args: True)
    monkeypatch.setattr(study, "_check", lambda *args: True)
    def forbidden(*args, **kwargs):
        raise AssertionError("Rejected strategies must not load test data or run inference")
    monkeypatch.setattr(study.pd, "read_csv", forbidden)
    monkeypatch.setattr(study.joblib, "load", forbidden)
    report = study.final_evaluation(context, selection)
    assert not report["new_test_inference"]
    assert report["selected_test_metrics"] == base_metrics
    assert study.final_evaluation(context, selection) == report
