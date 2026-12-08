"""Patient-grouped search, validation-only selection and a verifiable test receipt."""

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from .config import CLASSES, EXPERIMENTS, PROCESSED, PROTOCOL, ROOT, SEED, SOURCE, TARGET
from .data import make_features
from .decision import FrozenSoftVoting, ValidationDecisionClassifier, tune_class_weights, weighted_prediction
from .io import read_json, sha256, write_json
from .metrics import evaluate_predictions, metric_table, select_winner
from .models import make_preprocessor, model_spaces


def versions():
    return {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib", "matplotlib", "nbformat", "nbclient"]}


def group_folds(train, n_splits=3):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    folds = list(splitter.split(train, train[TARGET], groups=train.patient_id))
    summary = []
    for i, (fit, validation) in enumerate(folds, 1):
        overlap = set(train.iloc[fit].patient_id) & set(train.iloc[validation].patient_id)
        if overlap:
            raise ValueError("Patient leakage inside cross-validation")
        if set(train.iloc[fit][TARGET].unique()) != set(CLASSES) or set(train.iloc[validation][TARGET].unique()) != set(CLASSES):
            raise ValueError("Each CV training/validation fold must contain all five classes")
        summary.append({"fold": i, "fit_rows": len(fit), "validation_rows": len(validation),
                        "fit_patients": int(train.iloc[fit].patient_id.nunique()),
                        "validation_patients": int(train.iloc[validation].patient_id.nunique()), "patient_overlap": 0})
    return folds, pd.DataFrame(summary)


def create_context():
    # Read train and validation only. The test file is hashed as bytes, not parsed for model selection.
    hashes = {name: sha256(PROCESSED / f"{name}.csv") for name in ["train", "validation", "test"]}
    code_hashes = {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    identity = {"protocol": PROTOCOL, "source_sha256": sha256(SOURCE), "split_hashes": hashes,
                "dependency_versions": versions(), "code_hashes": code_hashes}
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    out = EXPERIMENTS / run_id
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    train = pd.read_csv(PROCESSED / "train.csv", dtype={"patient_id": str})
    validation = pd.read_csv(PROCESSED / "validation.csv", dtype={"patient_id": str})
    if set(train.patient_id) & set(validation.patient_id):
        raise ValueError("Patient overlap between train and validation")
    folds, fold_summary = group_folds(train, PROTOCOL["cv_folds"])
    return {"run_id": run_id, "out": out, "identity": identity, "train": train, "validation": validation,
            "X_train": make_features(train), "y_train": train[TARGET].to_numpy(),
            "X_validation": make_features(validation), "y_validation": validation[TARGET].to_numpy(),
            "folds": folds, "fold_summary": fold_summary}


def _oof_probabilities(pipeline, X, y, folds):
    """Generate out-of-fold probability estimates strictly inside train folds."""
    oof = np.full((len(y), len(CLASSES)), np.nan, dtype=float)
    seen = np.zeros(len(y), dtype=bool)
    for fit_idx, val_idx in folds:
        if seen[val_idx].any():
            raise ValueError("Overlapping validation indices in CV folds")
        fold_model = clone(pipeline).fit(X.iloc[fit_idx], y[fit_idx])
        oof[val_idx] = fold_model.predict_proba(X.iloc[val_idx])
        seen[val_idx] = True
    if not seen.all() or not np.isfinite(oof).all():
        raise ValueError("Incomplete out-of-fold probability matrix")
    return oof


def tune_algorithm(context, algorithm):
    out = context["out"]
    record_path = out / f"{algorithm}_selection.json"
    if record_path.exists():
        record = read_json(record_path)
        items = [record["artifact"], record["cv_results"]]
        if "oof_probabilities" in record:
            items.append(record["oof_probabilities"])
        for item in items:
            if sha256(out / item["file"]) != item["sha256"]:
                raise ValueError(f"Cached {algorithm} checksum mismatch; do not silently retrain against an evaluated test.")
        print(f"{algorithm}: reusing verified training/validation results.")
        return record
    if (out / "evaluation_receipt.json").exists():
        raise ValueError("A test receipt exists but training results are missing; recover the run rather than retune it.")
    estimator, params = model_spaces()[algorithm]
    pipeline = Pipeline([("preprocessor", make_preprocessor(algorithm)), ("classifier", estimator)])
    n_iter = min(PROTOCOL["search_iterations_per_algorithm"], len(ParameterGrid(params)))
    scoring = {"macro_f1": "f1_macro", "macro_recall": "recall_macro", "roc_auc_macro_ovr": "roc_auc_ovr"}
    search = RandomizedSearchCV(
        pipeline, param_distributions=params, n_iter=n_iter,
        scoring=scoring, refit="macro_f1", cv=context["folds"], random_state=SEED,
        n_jobs=2, pre_dispatch=2, verbose=1, error_score="raise", return_train_score=False,
    )
    print(f"{algorithm}: {n_iter} candidate configurations, {len(context['folds'])} patient-grouped folds.", flush=True)
    started = time.perf_counter()
    search.fit(context["X_train"], context["y_train"])
    elapsed = time.perf_counter() - started
    fitted = search.best_estimator_
    clf = fitted.named_steps["classifier"]
    if algorithm == "LogisticRegression" and int(np.max(clf.n_iter_)) >= clf.max_iter:
        raise RuntimeError("Selected Logistic Regression has not converged; increase the predeclared training budget.")
    oof_probabilities = _oof_probabilities(fitted, context["X_train"], context["y_train"], context["folds"])
    oof_path = out / f"{algorithm}_oof_probabilities.npz"
    np.savez_compressed(oof_path, probabilities=oof_probabilities)
    weights, decision = tune_class_weights(context["y_train"], oof_probabilities, source="train_oof_cv")
    probabilities = fitted.predict_proba(context["X_validation"])
    argmax_metrics = evaluate_predictions(context["y_validation"], fitted.predict(context["X_validation"]), probabilities)
    fitted.steps[-1] = ("classifier", ValidationDecisionClassifier(clf, tuple(weights)))
    prediction = fitted.predict(context["X_validation"])
    metrics = evaluate_predictions(context["y_validation"], prediction, probabilities)
    train_metrics = evaluate_predictions(context["y_train"], fitted.predict(context["X_train"]), fitted.predict_proba(context["X_train"]))
    model_path = out / "models" / f"{algorithm}.joblib"
    joblib.dump(fitted, model_path)
    cv_frame = pd.DataFrame(search.cv_results_)
    cv_path = out / f"{algorithm}_cv.csv"
    cv_frame.to_csv(cv_path, index=False)
    record = {
        "algorithm": algorithm, "run_id": context["run_id"], "search_seconds": round(elapsed, 3),
        "best_cv_macro_f1": float(search.best_score_), "best_parameters": search.best_params_,
        "train_macro_f1": float(train_metrics["macro_f1"]),
        "train_recall_esi_5": float(train_metrics["per_class"]["5"]["recall"]),
        "validation_metrics": metrics, "probability_calibrated": False,
        "validation_argmax_metrics": argmax_metrics, "decision_tuning": decision,
        "estimator_parameters": {k: v for k, v in clf.get_params().items() if isinstance(v, (str, int, float, bool, type(None)))},
        "features_after_preprocessing": int(fitted.named_steps["preprocessor"].transform(context["X_train"].iloc[:1]).shape[1]),
        "artifact": {"file": model_path.relative_to(out).as_posix(), "sha256": sha256(model_path)},
        "cv_results": {"file": cv_path.name, "sha256": sha256(cv_path)},
        "oof_probabilities": {"file": oof_path.name, "sha256": sha256(oof_path)},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(record_path, record)
    print(f"{algorithm}: train F1={train_metrics['macro_f1']:.4f}, CV F1={search.best_score_:.4f}, val F1={metrics['macro_f1']:.4f}, ROC-AUC={metrics['roc_auc_macro_ovr']:.4f}; {elapsed:.1f}s", flush=True)
    return record


def tune_ensemble(context, results):
    """Select blend and decision multipliers strictly on train OOF CV, then evaluate once on validation."""
    out = context["out"]
    path = out / "SoftVoting_selection.json"
    if path.exists():
        record = read_json(path)
        for item in [record["artifact"], record["cv_results"]]:
            if sha256(out / item["file"]) != item["sha256"]:
                raise ValueError("Cached soft-voting checksum mismatch")
        if record["base_artifact_sha256"] != {name: results[name]["artifact"]["sha256"] for name in ["RandomForest", "XGBoost"]}:
            raise ValueError("Soft-voting base artifacts changed")
        return record
    if (out / "evaluation_receipt.json").exists():
        raise ValueError("Cannot tune soft voting after a test receipt exists")
    models, oof = {}, {}
    for name in ["RandomForest", "XGBoost"]:
        item = results[name]["artifact"]
        if sha256(out / item["file"]) != item["sha256"]:
            raise ValueError(f"{name} model checksum mismatch")
        models[name] = joblib.load(out / item["file"])
        oof_item = results[name]["oof_probabilities"]
        if sha256(out / oof_item["file"]) != oof_item["sha256"]:
            raise ValueError(f"{name} OOF probability checksum mismatch")
        with np.load(out / oof_item["file"], allow_pickle=False) as saved:
            oof[name] = saved["probabilities"]
    candidates = []
    for rf_weight in PROTOCOL["soft_voting_rf_weights"]:
        blended_oof = rf_weight * oof["RandomForest"] + (1 - rf_weight) * oof["XGBoost"]
        weights, decision = tune_class_weights(context["y_train"], blended_oof, source="train_oof_cv")
        oof_metrics = evaluate_predictions(context["y_train"], weighted_prediction(blended_oof, weights), blended_oof)
        candidates.append((rf_weight, weights, decision, oof_metrics))
    rf_weight, weights, decision, best_oof_metrics = max(candidates, key=lambda item: (
        item[3]["macro_f1"], item[3]["macro_recall"], item[3]["roc_auc_macro_ovr"]))
    fitted = FrozenSoftVoting(models["RandomForest"], models["XGBoost"], rf_weight, tuple(weights))
    val_probabilities = fitted.predict_proba(context["X_validation"])
    metrics = evaluate_predictions(context["y_validation"], fitted.predict(context["X_validation"]), val_probabilities)
    train_metrics = evaluate_predictions(context["y_train"], fitted.predict(context["X_train"]), fitted.predict_proba(context["X_train"]))
    model_path = out / "models" / "SoftVoting.joblib"
    joblib.dump(fitted, model_path)
    selection_path = out / "SoftVoting_oof_search.csv"
    pd.DataFrame([{"rf_weight": candidate[0], "oof_macro_f1": candidate[3]["macro_f1"],
                   "class_weights": json.dumps(candidate[1].tolist())} for candidate in candidates]).to_csv(selection_path, index=False)
    record = {"algorithm": "SoftVoting", "run_id": context["run_id"],
              "best_parameters": {"rf_weight": rf_weight},
              "best_oof_macro_f1": float(best_oof_metrics["macro_f1"]),
              "train_macro_f1": float(train_metrics["macro_f1"]),
              "train_recall_esi_5": float(train_metrics["per_class"]["5"]["recall"]),
              "validation_metrics": metrics,
              "decision_tuning": decision, "probability_calibrated": False,
              "selection_source": "train_oof_cv_only; validation untouched during tuning",
              "base_artifact_sha256": {name: results[name]["artifact"]["sha256"] for name in models},
              "artifact": {"file": model_path.relative_to(out).as_posix(), "sha256": sha256(model_path)},
              "cv_results": {"file": selection_path.name, "sha256": sha256(selection_path), "stage": "train_oof_cv"}}
    write_json(path, record)
    print(f"SoftVoting: rf_weight={rf_weight}, train F1={train_metrics['macro_f1']:.4f}, OOF F1={best_oof_metrics['macro_f1']:.4f}, val F1={metrics['macro_f1']:.4f}", flush=True)
    return record


def verify_lock(lock, out):
    out = Path(out)
    if sha256(SOURCE) != lock["identity"]["source_sha256"]:
        raise ValueError("Source CSV checksum mismatch")
    for name, expected in lock["identity"]["split_hashes"].items():
        if sha256(PROCESSED / f"{name}.csv") != expected:
            raise ValueError(f"{name} split checksum mismatch")
    for name, record in lock["models"].items():
        if sha256(out / record["artifact"]["file"]) != record["artifact"]["sha256"]:
            raise ValueError(f"{name} model checksum mismatch")
        if sha256(out / record["cv_results"]["file"]) != record["cv_results"]["sha256"]:
            raise ValueError(f"{name} CV checksum mismatch")
    return True


def lock_models(context, results):
    if set(results) != set(model_spaces()):
        raise ValueError("All three model families must finish before the test is opened")
    results = dict(results)
    results["SoftVoting"] = tune_ensemble(context, results)
    path = context["out"] / "model_lock.json"
    validation_metrics = {name: r["validation_metrics"] for name, r in results.items()}
    winner = select_winner(validation_metrics)
    if path.exists():
        lock = read_json(path)
        verify_lock(lock, context["out"])
        if lock["selected_on_validation"] != winner or lock["identity"] != context["identity"]:
            raise ValueError("Frozen run configuration changed")
        return lock
    lock = {"run_id": context["run_id"], "identity": context["identity"], "models": results,
            "selected_on_validation": winner, "locked_at_utc": datetime.now(timezone.utc).isoformat(),
            "historical_test_exposure": True, "test_not_used_for_tuning": True}
    write_json(path, lock)
    verify_lock(lock, context["out"])
    metric_table(validation_metrics).to_csv(context["out"] / "validation_comparison.csv")
    return lock


def evaluate_final(context, lock, update_latest=True):
    out = context["out"]
    verify_lock(lock, out)  # Check artifacts before any deserialization or test feature parsing.
    lock_hash = sha256(out / "model_lock.json")
    receipt_path = out / "evaluation_receipt.json"
    report_path = out / "test_metrics.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt["model_lock_sha256"] != lock_hash or receipt["report_sha256"] != sha256(report_path):
            raise ValueError("Evaluation receipt or report checksum mismatch")
        for name, expected in receipt["prediction_sha256"].items():
            if sha256(out / f"{name}_test_predictions.npz") != expected:
                raise ValueError("Cached prediction checksum mismatch")
        print("Reusing verified final test results; no new test evaluation.")
        return read_json(report_path)
    test = pd.read_csv(PROCESSED / "test.csv", dtype={"patient_id": str})
    if set(test.patient_id) & (set(context["train"].patient_id) | set(context["validation"].patient_id)):
        raise ValueError("Patient leakage into final test")
    X, y = make_features(test), test[TARGET].to_numpy()
    metrics, prediction_hashes = {}, {}
    for name, record in lock["models"].items():
        fitted = joblib.load(out / record["artifact"]["file"])
        prediction, probabilities = fitted.predict(X), fitted.predict_proba(X)
        metrics[name] = evaluate_predictions(y, prediction, probabilities)
        np.savez_compressed(out / f"{name}_test_predictions.npz", y=y, prediction=prediction, probabilities=probabilities)
        prediction_hashes[name] = sha256(out / f"{name}_test_predictions.npz")
    report = {"run_id": context["run_id"], "dataset": "FedMML", "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "test_rows": len(test), "test_patients": int(test.patient_id.nunique()),
              "selected_on_validation": lock["selected_on_validation"], "test_metrics": metrics,
              "roc_auc_definition": "macro average, one-vs-rest, probability columns in ESI order 1..5",
              "historical_test_exposure": True, "research_only": True, "probability_calibrated": False}
    write_json(report_path, report)
    metric_table(metrics).to_csv(out / "test_comparison.csv")
    write_json(receipt_path, {"run_id": context["run_id"], "model_lock_sha256": lock_hash,
                            "report_sha256": sha256(report_path), "prediction_sha256": prediction_hashes,
                            "model_sha256": {n: r["artifact"]["sha256"] for n, r in lock["models"].items()},
                            "test_sha256": lock["identity"]["split_hashes"]["test"],
                            "timestamp_utc": report["evaluation_timestamp_utc"]})
    if update_latest:
        write_json(ROOT / "outputs" / "latest_run.json", {"run_id": context["run_id"], "directory": out.relative_to(ROOT).as_posix()})
    return report
