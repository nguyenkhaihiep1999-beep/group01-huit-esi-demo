"""Two-stage specialist binary classifiers for the ESI 4 vs ESI 5 boundary.

Everything fits strictly inside train folds; decision multipliers are tuned on
train OOF CV only so validation stays completely untouched for unbiased selection.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ..config import CLASSES, PROCESSED, ROOT, SEED, TARGET
from ..data import make_features
from ..decision import tune_class_weights, weighted_prediction
from ..experiment import verify_lock, versions
from ..io import read_json, sha256, write_json
from ..metrics import evaluate_predictions
from ..models import make_preprocessor


PROTOCOL = {
    "purpose": "test whether a dedicated ESI 4 vs ESI 5 binary specialist improves Macro F1 without hurting ESI 1-3",
    "specialists": [
        "LogisticRegression_45_balanced",
        "RandomForest_45_balanced",
        "XGBoost_45_balanced",
        "XGBoost_45_soft",
    ],
    "combination": "keep p1, p2, p3 from frozen 5-class base; re-split (p4 + p5) using specialist P(ESI 5 | ESI in {4,5})",
    "decision_tuning": "train-OOF-CV bounded coordinate search on combined 5-class OOF probabilities; validation untouched",
    "promotion": "validation macro_f1 > baseline + 0.0001; ESI 5 F1 >= baseline; ESI 1/2 recall drop <= 0.005",
    "seed": SEED,
    "historical_test_exposure": True,
}


class ScaledBinaryXGB(ClassifierMixin, BaseEstimator):
    """Fold-local scale_pos_weight binary XGBoost for ESI 4 (0) vs ESI 5 (1)."""

    def __init__(self, n_estimators=200, max_depth=4, learning_rate=0.04,
                 min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                 reg_lambda=5.0, reg_alpha=0.1, gamma=1.0, pos_multiplier=1.0,
                 n_jobs=4, random_state=SEED):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.gamma = gamma
        self.pos_multiplier = pos_multiplier
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        n_pos = int(np.count_nonzero(y == 1))
        n_neg = int(np.count_nonzero(y == 0))
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Specialist ESI 4-5 fold must contain both classes 4 and 5")
        scale = (n_neg / n_pos) * self.pos_multiplier
        self.estimator_ = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, min_child_weight=self.min_child_weight,
            subsample=self.subsample, colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda, reg_alpha=self.reg_alpha, gamma=self.gamma,
            scale_pos_weight=scale, n_jobs=self.n_jobs,
            random_state=self.random_state, verbosity=0,
        )
        self.estimator_.fit(X, y)
        self.classes_ = np.asarray([0, 1])
        self.n_features_in_ = self.estimator_.n_features_in_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


class Specialist45Pipeline(ClassifierMixin, BaseEstimator):
    """Combine a frozen 5-class model with a fitted binary ESI 4 vs 5 specialist."""

    def __init__(self, base_estimator, specialist_estimator, class_weights=(1., 1., 1., 1., 1.)):
        self.base_estimator = base_estimator
        self.specialist_estimator = specialist_estimator
        self.class_weights = class_weights

    @property
    def classes_(self):
        return np.asarray(CLASSES)

    def fit(self, X, y):
        raise RuntimeError("Fit base and specialist pipelines on train folds, then freeze")

    def __sklearn_is_fitted__(self):
        return hasattr(self.base_estimator, "classes_") and hasattr(self.specialist_estimator, "classes_")

    def predict_proba(self, X):
        return combine_base_and_specialist(
            self.base_estimator.predict_proba(X),
            self.specialist_estimator.predict_proba(X),
        )

    def predict(self, X):
        return weighted_prediction(self.predict_proba(X), self.class_weights)


def combine_base_and_specialist(base_proba, specialist_proba):
    """Preserve p1, p2, p3; reallocate (p4 + p5) using specialist P(5 | 4 or 5)."""
    base = np.asarray(base_proba, dtype=float)
    spec = np.asarray(specialist_proba, dtype=float)
    if base.ndim != 2 or base.shape[1] != 5 or spec.shape != (len(base), 2):
        raise ValueError("Incompatible probability shapes for specialist combination")
    p45 = base[:, 3] + base[:, 4]
    combined = base.copy()
    combined[:, 3] = p45 * spec[:, 0]
    combined[:, 4] = p45 * spec[:, 1]
    totals = combined.sum(axis=1, keepdims=True)
    combined = np.clip(combined / totals, 0.0, 1.0)
    return combined / combined.sum(axis=1, keepdims=True)


def _specialist_candidates():
    return {
        "LogisticRegression_45_balanced": (
            "LogisticRegression",
            LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", l1_ratio=0.0, max_iter=2000, random_state=SEED),
        ),
        "RandomForest_45_balanced": (
            "RandomForest",
            RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10,
                                   max_features="sqrt", class_weight="balanced_subsample",
                                   n_jobs=4, random_state=SEED),
        ),
        "XGBoost_45_balanced": (
            "XGBoost",
            ScaledBinaryXGB(pos_multiplier=1.0, n_jobs=4, random_state=SEED),
        ),
        "XGBoost_45_soft": (
            "XGBoost",
            ScaledBinaryXGB(pos_multiplier=0.7, n_jobs=4, random_state=SEED),
        ),
    }


def _fit_specialist_oof(algorithm, estimator, X_train, y_train, folds):
    """Fit binary ESI 4 vs 5 specialist inside each train fold; predict OOF on all train rows."""
    oof_spec = np.full((len(y_train), 2), np.nan, dtype=float)
    for fit_idx, val_idx in folds:
        fit_mask = np.isin(y_train[fit_idx], [4, 5])
        sub_fit = fit_idx[fit_mask]
        y_bin = (y_train[sub_fit] == 5).astype(int)
        pipe = Pipeline([("preprocessor", make_preprocessor(algorithm)), ("classifier", clone(estimator))])
        pipe.fit(X_train.iloc[sub_fit], y_bin)
        oof_spec[val_idx] = pipe.predict_proba(X_train.iloc[val_idx])
    if not np.isfinite(oof_spec).all():
        raise ValueError("Incomplete specialist OOF predictions")
    full_mask = np.isin(y_train, [4, 5])
    full_pipe = Pipeline([("preprocessor", make_preprocessor(algorithm)), ("classifier", clone(estimator))])
    full_pipe.fit(X_train.loc[full_mask], (y_train[full_mask] == 5).astype(int))
    return oof_spec, full_pipe


def _binary_metrics_on_45(y_true, spec_proba):
    mask = np.isin(y_true, [4, 5])
    y_bin = (y_true[mask] == 5).astype(int)
    p5 = spec_proba[mask, 1]
    return {
        "rows_45": int(mask.sum()),
        "rows_5": int(y_bin.sum()),
        "binary_roc_auc": float(roc_auc_score(y_bin, p5)),
        "binary_f1_at_0_5": float(f1_score(y_bin, (p5 >= 0.5).astype(int), zero_division=0)),
    }


def _plot_specialist(out, baseline_val, candidates):
    labels = ["Base\n(Frozen)"] + [name.replace("_45_", "\n") for name in candidates]
    macro_f1 = [baseline_val["macro_f1"]] + [c["validation_metrics"]["macro_f1"] for c in candidates.values()]
    f1_4 = [baseline_val["per_class"]["4"]["f1-score"]] + [c["validation_metrics"]["per_class"]["4"]["f1-score"] for c in candidates.values()]
    f1_5 = [baseline_val["per_class"]["5"]["f1-score"]] + [c["validation_metrics"]["per_class"]["5"]["f1-score"] for c in candidates.values()]
    rec_5 = [baseline_val["per_class"]["5"]["recall"]] + [c["validation_metrics"]["per_class"]["5"]["recall"] for c in candidates.values()]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(labels))
    axes[0].bar(x, macro_f1, color=["#234761"] + ["#5c85a6"] * len(candidates))
    for i, val in enumerate(macro_f1):
        axes[0].text(i, val + 0.008, f"{val:.4f}", ha="center", fontsize=8)
    axes[0].set(title="Validation Macro F1: Base vs Specialist ESI 4-5", xticks=x, xticklabels=labels, ylim=(0.65, 0.85), ylabel="Macro F1")
    axes[0].grid(axis="y", alpha=0.25)

    w = 0.26
    axes[1].bar(x - w, f1_4, width=w, label="F1 ESI 4", color="#355366")
    axes[1].bar(x, f1_5, width=w, label="F1 ESI 5", color="#d97706")
    axes[1].bar(x + w, rec_5, width=w, label="Recall ESI 5", color="#7aa0bc")
    axes[1].set(title="ESI 4 vs ESI 5 Trade-off on Validation", xticks=x, xticklabels=labels, ylim=(0, 0.95), ylabel="Score (0-1)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.text(0.5, 0.01, "FedMML validation (13.124 ca): specialist fit & OOF thresholds strictly on train", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = out / "figures" / "specialist_45_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_specialist_study(context, lock=None):
    base_out = context["out"]
    if lock is None:
        lock = read_json(base_out / "model_lock.json")
    verify_lock(lock, base_out)
    base_name = lock["selected_on_validation"]
    base_record = lock["models"][base_name]
    identity = {
        "protocol": PROTOCOL,
        "base_run_id": context["run_id"],
        "base_model": base_name,
        "base_lock_sha256": sha256(base_out / "model_lock.json"),
        "split_hashes": context["identity"]["split_hashes"],
        "dependency_versions": versions(),
        "script_sha256": sha256(__file__),
    }
    study_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT / "outputs" / "specialist_45" / study_id
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        saved = read_json(report_path)
        if saved.get("identity") == identity:
            print(f"Specialist ESI 4-5: reusing verified study {study_id}.", flush=True)
            return saved

    base_model = joblib.load(base_out / base_record["artifact"]["file"])
    if base_name == "SoftVoting":
        rf_w = base_record["best_parameters"]["rf_weight"]
        with np.load(base_out / lock["models"]["RandomForest"]["oof_probabilities"]["file"], allow_pickle=False) as rf_f:
            rf_oof = rf_f["probabilities"]
        with np.load(base_out / lock["models"]["XGBoost"]["oof_probabilities"]["file"], allow_pickle=False) as xgb_f:
            xgb_oof = xgb_f["probabilities"]
        base_oof = rf_w * rf_oof + (1 - rf_w) * xgb_oof
    else:
        with np.load(base_out / base_record["oof_probabilities"]["file"], allow_pickle=False) as f:
            base_oof = f["probabilities"]

    X_train, y_train = context["X_train"], context["y_train"]
    X_val, y_val = context["X_validation"], context["y_validation"]
    base_val_proba = base_model.predict_proba(X_val)
    base_train_proba = base_model.predict_proba(X_train)
    baseline_val = base_record["validation_metrics"]

    # Also compute base model's intrinsic ESI 4 vs 5 binary ROC-AUC on validation
    mask_val_45 = np.isin(y_val, [4, 5])
    base_p45_val = base_val_proba[mask_val_45, 3] + base_val_proba[mask_val_45, 4]
    base_q5_val = np.divide(base_val_proba[mask_val_45, 4], np.where(base_p45_val > 0, base_p45_val, 1.0))
    base_binary_auc_val = float(roc_auc_score((y_val[mask_val_45] == 5).astype(int), base_q5_val))

    candidates = {}
    rows = [{
        "candidate": f"Base ({base_name})",
        "oof_macro_f1": base_record.get("decision_tuning", {}).get("tuned_macro_f1", base_record.get("best_cv_macro_f1")),
        "val_macro_f1": baseline_val["macro_f1"],
        "val_macro_recall": baseline_val["macro_recall"],
        "val_roc_auc_ovr": baseline_val["roc_auc_macro_ovr"],
        "val_f1_esi_4": baseline_val["per_class"]["4"]["f1-score"],
        "val_f1_esi_5": baseline_val["per_class"]["5"]["f1-score"],
        "val_recall_esi_5": baseline_val["per_class"]["5"]["recall"],
        "val_binary_45_auc": base_binary_auc_val,
        "train_macro_f1": base_record.get("train_macro_f1"),
    }]

    for spec_name, (algo, est) in _specialist_candidates().items():
        started = time.perf_counter()
        oof_spec, full_spec = _fit_specialist_oof(algo, est, X_train, y_train, context["folds"])
        combined_oof = combine_base_and_specialist(base_oof, oof_spec)
        weights, decision = tune_class_weights(y_train, combined_oof, source="train_oof_cv")
        oof_metrics = evaluate_predictions(y_train, weighted_prediction(combined_oof, weights), combined_oof)

        wrapped = Specialist45Pipeline(base_model, full_spec, tuple(weights))
        val_spec_proba = full_spec.predict_proba(X_val)
        val_proba = combine_base_and_specialist(base_val_proba, val_spec_proba)
        val_pred = weighted_prediction(val_proba, weights)
        val_metrics = evaluate_predictions(y_val, val_pred, val_proba)

        tr_proba = combine_base_and_specialist(base_train_proba, full_spec.predict_proba(X_train))
        tr_metrics = evaluate_predictions(y_train, weighted_prediction(tr_proba, weights), tr_proba)

        binary_oof = _binary_metrics_on_45(y_train, oof_spec)
        binary_val = _binary_metrics_on_45(y_val, val_spec_proba)
        model_path = out / "models" / f"{spec_name}.joblib"
        joblib.dump(wrapped, model_path)
        elapsed = round(time.perf_counter() - started, 3)

        eligible = bool(
            val_metrics["macro_f1"] > baseline_val["macro_f1"] + 1e-4
            and val_metrics["per_class"]["5"]["f1-score"] >= baseline_val["per_class"]["5"]["f1-score"]
            and val_metrics["recall_esi_1"] >= baseline_val["recall_esi_1"] - 0.005
            and val_metrics["recall_esi_2"] >= baseline_val["recall_esi_2"] - 0.005
        )
        candidates[spec_name] = {
            "specialist": spec_name,
            "algorithm": algo,
            "base_model": base_name,
            "seconds": elapsed,
            "train_macro_f1": float(tr_metrics["macro_f1"]),
            "oof_macro_f1": float(oof_metrics["macro_f1"]),
            "validation_metrics": val_metrics,
            "binary_45_oof": binary_oof,
            "binary_45_validation": binary_val,
            "decision_tuning": decision,
            "eligible_for_promotion": eligible,
            "artifact": {"file": model_path.relative_to(out).as_posix(), "sha256": sha256(model_path)},
        }
        rows.append({
            "candidate": spec_name,
            "oof_macro_f1": oof_metrics["macro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_macro_recall": val_metrics["macro_recall"],
            "val_roc_auc_ovr": val_metrics["roc_auc_macro_ovr"],
            "val_f1_esi_4": val_metrics["per_class"]["4"]["f1-score"],
            "val_f1_esi_5": val_metrics["per_class"]["5"]["f1-score"],
            "val_recall_esi_5": val_metrics["per_class"]["5"]["recall"],
            "val_binary_45_auc": binary_val["binary_roc_auc"],
            "train_macro_f1": tr_metrics["macro_f1"],
        })
        print(
            f"Specialist {spec_name}: OOF F1={oof_metrics['macro_f1']:.4f}, Val F1={val_metrics['macro_f1']:.4f}, "
            f"Val ESI5 F1={val_metrics['per_class']['5']['f1-score']:.4f}, Bin 4v5 AUC={binary_val['binary_roc_auc']:.4f}, "
            f"eligible={eligible}; {elapsed:.1f}s",
            flush=True,
        )

    best_eligible = [k for k, v in candidates.items() if v["eligible_for_promotion"]]
    promoted_name = (
        max(best_eligible, key=lambda k: (candidates[k]["validation_metrics"]["macro_f1"],
                                          candidates[k]["validation_metrics"]["per_class"]["5"]["f1-score"]))
        if best_eligible else None
    )
    promoted = promoted_name is not None
    test_metrics = None
    if promoted:
        test_df = pd.read_csv(PROCESSED / "test.csv", dtype={"patient_id": str})
        X_test, y_test = make_features(test_df), test_df[TARGET].to_numpy()
        chosen = joblib.load(out / candidates[promoted_name]["artifact"]["file"])
        pred, proba = chosen.predict(X_test), chosen.predict_proba(X_test)
        test_metrics = evaluate_predictions(y_test, pred, proba)
        np.savez_compressed(out / "promoted_test_predictions.npz", y=y_test, prediction=pred, probabilities=proba)

    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    fig_path = _plot_specialist(out, baseline_val, candidates)
    report = {
        "study_id": study_id,
        "identity": identity,
        "base_model": base_name,
        "base_validation_metrics": baseline_val,
        "base_binary_45_auc_validation": base_binary_auc_val,
        "candidates": candidates,
        "promoted_on_validation": promoted,
        "promoted_specialist": promoted_name,
        "new_test_inference": promoted,
        "promoted_test_metrics": test_metrics,
        "figure": fig_path.relative_to(out).as_posix(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(report_path, report)
    write_json(ROOT / "outputs" / "latest_specialist_45.json", {
        "study_id": study_id,
        "directory": out.relative_to(ROOT).as_posix(),
        "base_run_id": context["run_id"],
        "promoted_on_validation": promoted,
        "promoted_specialist": promoted_name,
        "report_sha256": sha256(report_path),
    })
    return report
