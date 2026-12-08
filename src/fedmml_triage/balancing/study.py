"""Fixed-hyperparameter balancing comparison; select on CV/validation before test."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, make_scorer, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from ..config import CLASSES, PROCESSED, ROOT, SEED, TARGET
from ..data import make_features
from ..decision import ValidationDecisionClassifier, tune_class_weights
from ..experiment import _oof_probabilities, verify_lock, versions
from ..io import read_json, sha256, write_json
from ..metrics import evaluate_predictions
from ..models import FoldWeightedXGB, make_preprocessor, model_spaces
from .estimators import BalancedTrainingClassifier, STRATEGIES


PROTOCOL = {
    "purpose": "compare balancing with the current feature contract and frozen baseline hyperparameters",
    "strategies": list(STRATEGIES), "cv_folds": 3, "seed": SEED,
    "parallel_backend": "loky, n_jobs=2, matching the frozen baseline search",
    "weighting": "inverse class frequency calculated on fit rows; normalize sample weights to mean 1",
    "balanced_45_soft_multipliers": {"4": 0.85, "5": 0.5},
    "balanced_5_boost_multiplier": {"5": 2.0},
    "sampling": "ESI 5 oversampled to ESI 4 count, or ESI 4 undersampled to ESI 5 count; other classes unchanged",
    "sampling_weights": "no additional class/sample weighting for either sampling strategy",
    "preprocessing": "fit on original rows within each training fold, before resampling",
    "decision_tuning": "train-OOF-CV bounded coordinate search; validation untouched during tuning",
    "strategy_selection": "mean CV Macro F1, then mean Macro Recall, then strategy order",
    "promotion": "validation Macro F1 strictly exceeds baseline winner; ESI 5 F1 does not decrease; ESI 1/2 recall drop at most 0.01",
    "max_validation_recall_drop_esi_1_2": 0.01,
    "test_usage": "only evaluate the promoted frozen winner once; otherwise keep previous test results",
    "historical_test_exposure": True,
}


def create_study(context):
    baseline_out = context["out"]
    lock = read_json(baseline_out / "model_lock.json")
    verify_lock(lock, baseline_out)
    if lock["identity"] != context["identity"]:
        raise ValueError("Baseline identity does not match the current context")
    identity = {
        "protocol": PROTOCOL, "baseline_run_id": context["run_id"],
        "baseline_lock_sha256": sha256(baseline_out / "model_lock.json"),
        "split_hashes": context["identity"]["split_hashes"], "dependency_versions": versions(),
        "code_hashes": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    study_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT / "outputs" / "balancing" / study_id
    for name in ["cv", "models", "figures"]:
        (out / name).mkdir(parents=True, exist_ok=True)
    if (out / "study_manifest.json").exists():
        if read_json(out / "study_manifest.json") != identity:
            raise ValueError("Balancing protocol changed within an existing study")
    else:
        write_json(out / "study_manifest.json", identity)
    return {"study_id": study_id, "out": out, "identity": identity,
            "context": context, "baseline_lock": lock, "baseline_out": baseline_out}


def _register(study, path):
    index_path = study["out"] / "checksums.json"
    index = read_json(index_path) if index_path.exists() else {}
    index[Path(path).relative_to(study["out"]).as_posix()] = sha256(path)
    write_json(index_path, index)


def _check(study, path):
    relative = Path(path).relative_to(study["out"]).as_posix()
    expected = read_json(study["out"] / "checksums.json").get(relative)
    if expected is None or sha256(path) != expected:
        raise ValueError(f"Balancing artifact checksum mismatch: {relative}")


def _save_record(study, path, record):
    write_json(path, record)
    _register(study, path)


def _pipeline(estimator, strategy):
    algorithm = ("XGBoost" if isinstance(estimator, FoldWeightedXGB) else
                 "RandomForest" if estimator.__class__.__name__ == "RandomForestClassifier" else "LogisticRegression")
    return Pipeline([
        ("preprocessor", make_preprocessor(algorithm)),
        ("classifier", BalancedTrainingClassifier(clone(estimator), strategy=strategy)),
    ])


def _scoring():
    scoring = {"macro_f1": "f1_macro", "macro_recall": "recall_macro", "roc_auc_macro_ovr": "roc_auc_ovr",
               "f1_esi_5": make_scorer(f1_score, labels=[5], average="macro", zero_division=0)}
    for c in [1, 2, 4, 5]:
        scoring[f"recall_esi_{c}"] = make_scorer(recall_score, labels=[c], average="macro", zero_division=0)
    return scoring


def comparison_frame(records):
    return pd.DataFrame([
        {"strategy": r["strategy"], **r["cv_mean"], "macro_f1_std": r["cv_std"]["macro_f1"],
         "seconds": r["seconds"]} for r in records
    ]).set_index("strategy")


def run_algorithm(study, algorithm):
    context, out = study["context"], study["out"]
    selection_path = out / f"{algorithm}_selection.json"
    if selection_path.exists():
        _check(study, selection_path)
        selection = read_json(selection_path)
        for strategy in STRATEGIES:
            _check(study, out / "cv" / f"{algorithm}_{strategy}.json")
        _check(study, out / f"{algorithm}_cv.csv")
        _check_model(study, selection)
        print(f"{algorithm}: tái sử dụng kết quả cân bằng đã xác minh.", flush=True)
        return selection
    if (out / "selection_lock.json").exists():
        raise ValueError("Selection was frozen; missing training records must be recovered")
    baseline = study["baseline_lock"]["models"][algorithm]
    fitted_baseline = joblib.load(study["baseline_out"] / baseline["artifact"]["file"])
    estimator = fitted_baseline.named_steps["classifier"]
    if isinstance(estimator, ValidationDecisionClassifier):
        estimator = estimator.estimator
    records = []
    scoring = _scoring()
    for strategy in STRATEGIES:
        path = out / "cv" / f"{algorithm}_{strategy}.json"
        if path.exists():
            _check(study, path)
            records.append(read_json(path))
            print(f"{algorithm} / {strategy}: dùng lại CV đã xác minh.", flush=True)
            continue
        print(f"{algorithm} / {strategy}: 3 fold train theo bệnh nhân...", flush=True)
        started = time.perf_counter()
        # Match baseline worker/BLAS thread limits; changing backend can shift L-BFGS solutions.
        with joblib.parallel_backend("loky", n_jobs=2):
            result = cross_validate(
                _pipeline(estimator, strategy), context["X_train"], context["y_train"],
                cv=context["folds"], scoring=scoring, n_jobs=2, pre_dispatch=2,
                return_estimator=True, error_score="raise",
            )
        audits = []
        for i, ((fit_indices, validation_indices), fitted) in enumerate(zip(context["folds"], result["estimator"]), 1):
            audit = dict(fitted.named_steps["classifier"].fit_audit_)
            assert audit["fit_input_rows"] == len(fit_indices)
            assert audit["indices_within_fit_rows"]
            local_indices = fitted.named_steps["classifier"].sample_indices_
            assert not (set(fit_indices[local_indices]) & set(validation_indices))
            audit.update(fold=i, validation_rows=len(validation_indices),
                         patient_overlap=0, sampled_row_overlap_with_validation=0)
            audits.append(audit)
        record = {
            "algorithm": algorithm, "strategy": strategy, "study_id": study["study_id"],
            "cv_mean": {key: float(np.mean(result[f"test_{key}"])) for key in scoring},
            "cv_std": {key: float(np.std(result[f"test_{key}"])) for key in scoring},
            "fold_scores": {key: result[f"test_{key}"].tolist() for key in scoring},
            "fit_audits": audits, "seconds": round(time.perf_counter() - started, 3),
        }
        if strategy == "baseline" and not np.isclose(record["cv_mean"]["macro_f1"], baseline["best_cv_macro_f1"], atol=1e-10):
            raise ValueError("Frozen baseline CV could not be reproduced")
        _save_record(study, path, record)
        records.append(record)
        print(f"  Macro F1 CV={record['cv_mean']['macro_f1']:.5f}; ESI 5 F1={record['cv_mean']['f1_esi_5']:.5f}; {record['seconds']:.1f}s", flush=True)
        del result
    chosen = sorted(records, key=lambda r: (-r["cv_mean"]["macro_f1"], -r["cv_mean"]["macro_recall"], STRATEGIES.index(r["strategy"])))[0]
    strategy = chosen["strategy"]
    if strategy == "baseline":
        metrics = baseline["validation_metrics"]
        artifact = {"origin": "baseline", **baseline["artifact"]}
        fit_audit = {"strategy": "baseline", "fit_input_rows": len(context["train"]),
                     "fit_output_rows": len(context["train"]), "existing_model_reused": True}
    else:
        fitted = _pipeline(estimator, strategy).fit(context["X_train"], context["y_train"])
        classifier = fitted.named_steps["classifier"]
        underlying = classifier.estimator_
        if algorithm == "LogisticRegression" and int(np.max(underlying.n_iter_)) >= underlying.max_iter:
            raise RuntimeError("Selected Logistic Regression did not converge")
        oof_probabilities = _oof_probabilities(_pipeline(estimator, strategy), context["X_train"], context["y_train"], context["folds"])
        weights, decision = tune_class_weights(context["y_train"], oof_probabilities, source="train_oof_cv")
        probabilities = fitted.predict_proba(context["X_validation"])
        fitted.steps[-1] = ("classifier", ValidationDecisionClassifier(classifier, tuple(weights)))
        metrics = evaluate_predictions(context["y_validation"], fitted.predict(context["X_validation"]), probabilities)
        model_path = out / "models" / f"{algorithm}.joblib"
        joblib.dump(fitted, model_path)
        _register(study, model_path)
        artifact = {"origin": "balancing", "file": model_path.relative_to(out).as_posix(), "sha256": sha256(model_path)}
        fit_audit = classifier.fit_audit_
    cv_path = out / f"{algorithm}_cv.csv"
    comparison_frame(records).to_csv(cv_path)
    _register(study, cv_path)
    selection = {
        "algorithm": algorithm, "study_id": study["study_id"], "selected_strategy": strategy,
        "best_cv": chosen, "candidates": records, "validation_metrics": metrics,
        "baseline_validation_metrics": baseline["validation_metrics"],
        "frozen_baseline_hyperparameters": baseline["best_parameters"],
        "artifact": artifact, "fit_audit": fit_audit,
        "decision_tuning": baseline.get("decision_tuning") if strategy == "baseline" else decision,
    }
    _save_record(study, selection_path, selection)
    print(f"{algorithm}: chọn {strategy} bằng CV; validation Macro F1={metrics['macro_f1']:.5f}.", flush=True)
    return selection


def _check_model(study, selection):
    artifact = selection["artifact"]
    root = study["baseline_out"] if artifact["origin"] == "baseline" else study["out"]
    if sha256(root / artifact["file"]) != artifact["sha256"]:
        raise ValueError("Selected balancing model checksum mismatch")
    return root / artifact["file"]


def eligible_for_promotion(candidate, baseline, tolerance=0.01):
    return bool(
        candidate["macro_f1"] > baseline["macro_f1"] + 1e-12
        and candidate["per_class"]["5"]["f1-score"] >= baseline["per_class"]["5"]["f1-score"]
        and candidate["recall_esi_1"] >= baseline["recall_esi_1"] - tolerance
        and candidate["recall_esi_2"] >= baseline["recall_esi_2"] - tolerance
    )


def freeze_selection(study, results):
    if set(results) != set(model_spaces()):
        raise ValueError("All three model families must finish before selection")
    for name, selection in results.items():
        _check(study, study["out"] / f"{name}_selection.json")
        _check_model(study, selection)
    baseline_name = study["baseline_lock"]["selected_on_validation"]
    baseline = study["baseline_lock"]["models"][baseline_name]["validation_metrics"]
    eligible = [name for name, r in results.items() if eligible_for_promotion(r["validation_metrics"], baseline)]
    promoted = sorted(eligible, key=lambda name: (-results[name]["validation_metrics"]["macro_f1"],
                                                -results[name]["validation_metrics"]["macro_recall"], name))
    selection = {
        "study_id": study["study_id"], "identity": study["identity"],
        "baseline_winner": baseline_name, "baseline_validation_metrics": baseline,
        "promoted": bool(promoted), "selected_algorithm": promoted[0] if promoted else baseline_name,
        "selected_strategy": results[promoted[0]]["selected_strategy"] if promoted else "baseline",
        "candidate_results": results, "test_not_used_for_selection": True,
        "promotion_guard": PROTOCOL["promotion"],
    }
    path = study["out"] / "selection_lock.json"
    if path.exists():
        _check(study, path)
        saved = read_json(path)
        for key, value in selection.items():
            if saved[key] != value:
                raise ValueError("Frozen balancing selection changed")
        return saved
    selection["locked_at_utc"] = datetime.now(timezone.utc).isoformat()
    _save_record(study, path, selection)
    return selection


def final_evaluation(study, selection):
    """No test reads for rejected strategies; one receipt for a promoted winner."""
    verify_lock(study["baseline_lock"], study["baseline_out"])
    _check(study, study["out"] / "selection_lock.json")
    for result in selection["candidate_results"].values():
        _check_model(study, result)
    baseline_report_path = study["baseline_out"] / "test_metrics.json"
    baseline_receipt = read_json(study["baseline_out"] / "evaluation_receipt.json")
    if baseline_receipt["report_sha256"] != sha256(baseline_report_path):
        raise ValueError("Baseline test report checksum mismatch")
    baseline_report = read_json(baseline_report_path)
    report_path = study["out"] / "final_report.json"
    if report_path.exists():
        _check(study, report_path)
        _check(study, study["out"] / "evaluation_receipt.json")
        receipt = read_json(study["out"] / "evaluation_receipt.json")
        if receipt["selection_lock_sha256"] != sha256(study["out"] / "selection_lock.json"):
            raise ValueError("Balancing selection receipt mismatch")
        if receipt["report_sha256"] != sha256(report_path):
            raise ValueError("Balancing report receipt mismatch")
        if receipt.get("predictions_sha256"):
            _check(study, study["out"] / "selected_test_predictions.npz")
            if receipt["predictions_sha256"] != sha256(study["out"] / "selected_test_predictions.npz"):
                raise ValueError("Balancing prediction receipt mismatch")
        print("Dùng lại báo cáo có checksum; không chạy lại test.", flush=True)
        return read_json(report_path)
    baseline_metrics = baseline_report["test_metrics"][selection["baseline_winner"]]
    report = {
        "study_id": study["study_id"], "baseline_run_id": study["identity"]["baseline_run_id"],
        "promoted_on_validation": selection["promoted"], "selected_algorithm": selection["selected_algorithm"],
        "selected_strategy": selection["selected_strategy"], "baseline_test_metrics": baseline_metrics,
        "test_rows": baseline_report["test_rows"], "test_patients": baseline_report["test_patients"],
        "historical_test_exposure": True, "probability_calibrated": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    prediction_hash = None
    if selection["promoted"]:
        context = study["context"]
        test = pd.read_csv(PROCESSED / "test.csv", dtype={"patient_id": str})
        if set(test.patient_id) & (set(context["train"].patient_id) | set(context["validation"].patient_id)):
            raise ValueError("Patient leakage in balancing test")
        winner = selection["candidate_results"][selection["selected_algorithm"]]
        model = joblib.load(_check_model(study, winner))
        X, y = make_features(test), test[TARGET].to_numpy()
        prediction, probabilities = model.predict(X), model.predict_proba(X)
        report["selected_test_metrics"] = evaluate_predictions(y, prediction, probabilities)
        report["new_test_inference"] = True
        predictions_path = study["out"] / "selected_test_predictions.npz"
        np.savez_compressed(predictions_path, y=y, prediction=prediction, probabilities=probabilities)
        _register(study, predictions_path)
        prediction_hash = sha256(predictions_path)
    else:
        report["selected_test_metrics"] = baseline_metrics
        report["new_test_inference"] = False
        print("Không phương án nào vượt điều kiện validation; giữ baseline, không suy luận test mới.", flush=True)
    _save_record(study, report_path, report)
    _save_record(study, study["out"] / "evaluation_receipt.json", {
        "study_id": study["study_id"], "selection_lock_sha256": sha256(study["out"] / "selection_lock.json"),
        "report_sha256": sha256(report_path), "predictions_sha256": prediction_hash,
        "test_sha256": study["identity"]["split_hashes"]["test"],
        "baseline_report_sha256": sha256(baseline_report_path), "new_test_inference": report["new_test_inference"],
    })
    write_json(ROOT / "outputs" / "latest_balancing.json", {
        "study_id": study["study_id"], "directory": study["out"].relative_to(ROOT).as_posix(),
        "promoted_on_validation": selection["promoted"],
    })
    return report


def verify_study(study):
    verify_lock(study["baseline_lock"], study["baseline_out"])
    if read_json(study["out"] / "study_manifest.json") != study["identity"]:
        raise ValueError("Study manifest differs from frozen identity")
    for relative in read_json(study["out"] / "checksums.json"):
        _check(study, study["out"] / relative)
    lock = read_json(study["out"] / "selection_lock.json")
    receipt = read_json(study["out"] / "evaluation_receipt.json")
    if sha256(study["out"] / "selection_lock.json") != receipt["selection_lock_sha256"]:
        raise ValueError("Selection lock differs from test receipt")
    if sha256(study["out"] / "final_report.json") != receipt["report_sha256"]:
        raise ValueError("Balancing report differs from test receipt")
    for result in lock["candidate_results"].values():
        _check_model(study, result)
        for record in result["candidates"]:
            for audit in record["fit_audits"]:
                assert audit["patient_overlap"] == audit["sampled_row_overlap_with_validation"] == 0
                assert audit["indices_within_fit_rows"]
    report = read_json(study["out"] / "final_report.json")
    assert sum(map(sum, report["selected_test_metrics"]["confusion_matrix"])) == report["test_rows"]
    return True
