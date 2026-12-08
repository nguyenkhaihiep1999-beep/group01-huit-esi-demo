"""Multi-split stability evaluation across repeated StratifiedGroupKFold patient splits.

Evaluates the frozen anti-overfit hyperparameters and nested train-OOF-CV decision
tuning across 15 independent patient-group holdout splits (3 seeds x 5 folds on all
96 simulated patient IDs) with strict zero patient overlap in every outer and inner fold.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from ..config import CLASSES, PROCESSED, ROOT, TARGET
from ..data import make_features
from ..decision import tune_class_weights, weighted_prediction
from ..experiment import _oof_probabilities, group_folds, verify_lock, versions
from ..io import read_json, sha256, write_json
from ..metrics import evaluate_predictions
from ..models import FoldWeightedXGB, make_preprocessor


PROTOCOL = {
    "purpose": "quantify performance variance across genuinely distinct independent patient_id group splits",
    "dataset_scope": "all 87,234 cleaned encounters / 96 simulated patient_ids (train + validation + test)",
    "splitter": "GroupShuffleSplit(n_splits=10, test_size=0.20, random_state=42)",
    "total_splits": 10,
    "test_size": 0.20,
    "seed": 42,
    "inner_oof_folds": 3,
    "decision_tuning": "nested train-OOF-CV inside each outer training split; holdout patients never touched",
    "patient_overlap_allowed": 0,
    "distinct_holdout_sets_required": True,
    "note": "diagnostic stability audit across all 96 IDs; does not select hyperparameters or modify locked test models",
}


def _build_base_estimator(algorithm, params, n_jobs=4):
    clean = {k.replace("classifier__", ""): v for k, v in params.items()}
    if algorithm == "LogisticRegression":
        return LogisticRegression(solver="lbfgs", l1_ratio=0.0, max_iter=2000, random_state=42, **clean)
    if algorithm == "RandomForest":
        return RandomForestClassifier(random_state=42, n_jobs=n_jobs, **clean)
    if algorithm == "XGBoost":
        return FoldWeightedXGB(random_state=42, n_jobs=n_jobs, **clean)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def _plot_stability(out, splits_df):
    models = ["LogisticRegression", "RandomForest", "XGBoost", "SoftVoting"]
    labels = ["LR", "RF", "XGBoost", "SoftVoting"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, col, title in zip(
        axes,
        ["macro_f1", "roc_auc_macro_ovr", "recall_esi_5"],
        ["Macro F1 (10 Distinct Group Splits)", "ROC-AUC OvR (10 Distinct Group Splits)", "Recall ESI 5 (10 Distinct Group Splits)"],
    ):
        data = [splits_df.loc[splits_df["algorithm"] == m, col].to_numpy() for m in models]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
        for patch, color in zip(bp["boxes"], ["#6e8190", "#496b83", "#355366", "#234761"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for i, arr in enumerate(data, 1):
            ax.scatter(np.full_like(arr, i, dtype=float), arr, color="#111827", s=18, alpha=0.75, zorder=3)
        ax.set(title=title, ylabel="Score (0-1)")
        ax.grid(axis="y", alpha=0.25)
    fig.text(0.5, 0.01, "FedMML 96 simulated IDs: 10 distinct 80/20 GroupShuffleSplits (nested train-OOF decision tuning; patient overlap = 0)", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = out / "figures" / "stability_10splits.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_stability_study(context, lock=None):
    base_out = context["out"]
    if lock is None:
        lock = read_json(base_out / "model_lock.json")
    verify_lock(lock, base_out)
    identity = {
        "protocol": PROTOCOL,
        "base_run_id": context["run_id"],
        "base_lock_sha256": sha256(base_out / "model_lock.json"),
        "split_hashes": context["identity"]["split_hashes"],
        "dependency_versions": versions(),
        "script_sha256": sha256(__file__),
    }
    study_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT / "outputs" / "stability" / study_id
    (out / "figures").mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    if summary_path.exists():
        saved = read_json(summary_path)
        if saved.get("identity") == identity:
            print(f"Multi-split stability: reusing verified study {study_id}.", flush=True)
            return saved

    frames = [pd.read_csv(PROCESSED / f"{name}.csv", dtype={"patient_id": str}) for name in ["train", "validation", "test"]]
    full_df = pd.concat(frames, ignore_index=True)
    X_full = make_features(full_df)
    y_full = full_df[TARGET].to_numpy()
    groups = full_df["patient_id"].to_numpy()

    base_params = {
        algo: lock["models"][algo]["best_parameters"]
        for algo in ["LogisticRegression", "RandomForest", "XGBoost"]
    }
    rf_weight = float(lock["models"]["SoftVoting"]["best_parameters"]["rf_weight"])

    records = []
    seen_holdout_sets = set()
    started_all = time.perf_counter()
    splitter = GroupShuffleSplit(n_splits=PROTOCOL["total_splits"], test_size=PROTOCOL["test_size"], random_state=PROTOCOL["seed"])
    for split_counter, (tr_idx, te_idx) in enumerate(splitter.split(full_df, y_full, groups=groups), 1):
        split_start = time.perf_counter()
        tr_patients = set(groups[tr_idx])
        te_patients = frozenset(groups[te_idx])
        if tr_patients & te_patients:
            raise ValueError("Patient leakage in outer stability split")
        if te_patients in seen_holdout_sets:
            raise ValueError("Duplicate holdout patient set detected in stability study")
        seen_holdout_sets.add(te_patients)
        if set(np.unique(y_full[tr_idx])) != set(CLASSES) or set(np.unique(y_full[te_idx])) != set(CLASSES):
            raise ValueError("Outer stability split lacks one of the 5 ESI classes")

        tr_df = full_df.iloc[tr_idx].reset_index(drop=True)
        X_tr, y_tr = X_full.iloc[tr_idx].reset_index(drop=True), y_full[tr_idx]
        X_te, y_te = X_full.iloc[te_idx].reset_index(drop=True), y_full[te_idx]
        inner_folds, _ = group_folds(tr_df, n_splits=PROTOCOL["inner_oof_folds"])

        oof_cache = {}
        tr_proba_cache = {}
        te_proba_cache = {}

        for algo in ["LogisticRegression", "RandomForest", "XGBoost"]:
            est = _build_base_estimator(algo, base_params[algo], n_jobs=6)
            pipe = Pipeline([("preprocessor", make_preprocessor(algo)), ("classifier", est)])
            oof_p = _oof_probabilities(pipe, X_tr, y_tr, inner_folds)
            weights, _ = tune_class_weights(y_tr, oof_p, source="train_oof_cv")
            fitted = clone(pipe).fit(X_tr, y_tr)
            tr_p = fitted.predict_proba(X_tr)
            te_p = fitted.predict_proba(X_te)
            oof_cache[algo] = oof_p
            tr_proba_cache[algo] = tr_p
            te_proba_cache[algo] = te_p

            tr_m = evaluate_predictions(y_tr, weighted_prediction(tr_p, weights), tr_p)
            te_m = evaluate_predictions(y_te, weighted_prediction(te_p, weights), te_p)
            records.append({
                "split_id": split_counter, "seed": PROTOCOL["seed"], "fold": split_counter,
                "train_rows": len(tr_idx), "holdout_rows": len(te_idx),
                "train_patients": len(tr_patients), "holdout_patients": len(te_patients),
                "patient_overlap": 0, "algorithm": algo,
                "train_macro_f1": tr_m["macro_f1"],
                "overfit_gap": tr_m["macro_f1"] - te_m["macro_f1"],
                "macro_f1": te_m["macro_f1"], "macro_recall": te_m["macro_recall"],
                "roc_auc_macro_ovr": te_m["roc_auc_macro_ovr"], "accuracy": te_m["accuracy"],
                "recall_esi_1": te_m["recall_esi_1"], "recall_esi_2": te_m["recall_esi_2"],
                "f1_esi_4": te_m["per_class"]["4"]["f1-score"],
                "f1_esi_5": te_m["per_class"]["5"]["f1-score"],
                "recall_esi_5": te_m["per_class"]["5"]["recall"],
            })

        # SoftVoting using the frozen rf_weight + nested OOF decision tuning
        blend_oof = rf_weight * oof_cache["RandomForest"] + (1 - rf_weight) * oof_cache["XGBoost"]
        sv_weights, _ = tune_class_weights(y_tr, blend_oof, source="train_oof_cv")
        blend_tr = rf_weight * tr_proba_cache["RandomForest"] + (1 - rf_weight) * tr_proba_cache["XGBoost"]
        blend_te = rf_weight * te_proba_cache["RandomForest"] + (1 - rf_weight) * te_proba_cache["XGBoost"]
        sv_tr_m = evaluate_predictions(y_tr, weighted_prediction(blend_tr, sv_weights), blend_tr)
        sv_te_m = evaluate_predictions(y_te, weighted_prediction(blend_te, sv_weights), blend_te)
        records.append({
            "split_id": split_counter, "seed": PROTOCOL["seed"], "fold": split_counter,
            "train_rows": len(tr_idx), "holdout_rows": len(te_idx),
            "train_patients": len(tr_patients), "holdout_patients": len(te_patients),
            "patient_overlap": 0, "algorithm": "SoftVoting",
            "train_macro_f1": sv_tr_m["macro_f1"],
            "overfit_gap": sv_tr_m["macro_f1"] - sv_te_m["macro_f1"],
            "macro_f1": sv_te_m["macro_f1"], "macro_recall": sv_te_m["macro_recall"],
            "roc_auc_macro_ovr": sv_te_m["roc_auc_macro_ovr"], "accuracy": sv_te_m["accuracy"],
            "recall_esi_1": sv_te_m["recall_esi_1"], "recall_esi_2": sv_te_m["recall_esi_2"],
            "f1_esi_4": sv_te_m["per_class"]["4"]["f1-score"],
            "f1_esi_5": sv_te_m["per_class"]["5"]["f1-score"],
            "recall_esi_5": sv_te_m["per_class"]["5"]["recall"],
        })
        print(
            f"Split {split_counter:2d}/{PROTOCOL['total_splits']} (holdout={len(te_patients)} distinct IDs): "
            f"XGB F1={records[-2]['macro_f1']:.4f}, RF F1={records[-3]['macro_f1']:.4f}, "
            f"SV F1={sv_te_m['macro_f1']:.4f}; {time.perf_counter() - split_start:.1f}s",
            flush=True,
        )
    assert len(seen_holdout_sets) == PROTOCOL["total_splits"]

    splits_df = pd.DataFrame(records)
    splits_path = out / "splits.csv"
    splits_df.to_csv(splits_path, index=False)

    metrics_cols = ["macro_f1", "macro_recall", "roc_auc_macro_ovr", "accuracy",
                    "recall_esi_1", "recall_esi_2", "f1_esi_4", "f1_esi_5", "recall_esi_5",
                    "train_macro_f1", "overfit_gap"]
    summary_models = {}
    for algo in ["LogisticRegression", "RandomForest", "XGBoost", "SoftVoting"]:
        sub = splits_df.loc[splits_df["algorithm"] == algo]
        stats = {}
        for col in metrics_cols:
            vals = sub[col].to_numpy(dtype=float)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1))
            half_ci = float(1.96 * std / np.sqrt(len(vals)))
            stats[col] = {
                "mean": mean, "std": std, "min": float(np.min(vals)), "max": float(np.max(vals)),
                "ci95_low": mean - half_ci, "ci95_high": mean + half_ci,
            }
        summary_models[algo] = stats

    # Count how many of the 15 splits each model won by macro_f1
    pivot = splits_df.pivot(index="split_id", columns="algorithm", values="macro_f1")
    winners = pivot.idxmax(axis=1).value_counts().to_dict()

    fig_path = _plot_stability(out, splits_df)
    summary = {
        "study_id": study_id,
        "identity": identity,
        "total_splits": int(split_counter),
        "total_encounters": int(len(full_df)),
        "total_patients": int(full_df["patient_id"].nunique()),
        "max_patient_overlap": int(splits_df["patient_overlap"].max()),
        "elapsed_seconds": round(time.perf_counter() - started_all, 2),
        "soft_voting_rf_weight": rf_weight,
        "split_winner_counts": {k: int(v) for k, v in winners.items()},
        "models": summary_models,
        "splits_csv": {"file": splits_path.name, "sha256": sha256(splits_path)},
        "figure": fig_path.relative_to(out).as_posix(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(summary_path, summary)
    write_json(ROOT / "outputs" / "latest_stability.json", {
        "study_id": study_id,
        "directory": out.relative_to(ROOT).as_posix(),
        "base_run_id": context["run_id"],
        "total_splits": int(split_counter),
        "summary_sha256": sha256(summary_path),
    })
    return summary
