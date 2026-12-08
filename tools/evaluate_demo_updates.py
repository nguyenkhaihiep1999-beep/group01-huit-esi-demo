"""Train lab-free candidates and derive review margins on validation only.

Original fitted models, source data and historical test results stay frozen.
This study does not open the test CSV or claim independent clinical validation.
"""

import hashlib
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.inference import read_registry
from fedmml_triage.config import CLASSES, CONTINUOUS, LABS, TARGET, VITALS
from fedmml_triage.data import make_features
from fedmml_triage.decision import ValidationDecisionClassifier, tune_class_weights
from fedmml_triage.experiment import _oof_probabilities, group_folds
from fedmml_triage.io import read_json, sha256, write_json
from fedmml_triage.metrics import evaluate_predictions

CORE_VITALS = [name for name in VITALS if name != "pain_score"]
LAB_DEPENDENT = set(LABS) | {"missing_labs_count", "troponin_missing", "bnp_missing"}
PROTOCOL = {
    "version": 2,
    "training": "clone frozen hyperparameters; remove all eleven labs and lab-derived flags/counts; refit preprocessing and classifier on train only; tune decision multipliers on train OOF CV",
    "validation_scope": "age 18-100, six measured vitals present, systolic BP greater than diastolic BP",
    "selection": "lowest ESI 1-2 undertriage rate, then highest macro F1, macro recall, lexical model ID",
    "promotion": "undertriage no worse than full model with labs masked; macro F1 decrease at most 0.005; each ESI 1/2 recall decrease at most 0.01",
    "margin_grid": [round(i / 100, 2) for i in range(0, 51, 2)],
    "margin_constraints": {"minimum_overall_coverage": 0.8, "minimum_severe_coverage": 0.8},
    "margin_selection": "lowest undertriage rate in accepted severe rows; then highest accepted macro F1, coverage, lowest threshold",
    "margin_meaning": "uncalibrated top-two score gap for research review; not a clinical safety cutoff",
    "test_usage": "not opened; a new independent test cohort is unavailable",
    "synthetic_data": True,
    "historical_validation_exposure": True,
}


def undertriage(y, prediction):
    severe = np.asarray(y) <= 2
    errors = int(np.count_nonzero(severe & (np.asarray(prediction) >= 3)))
    denominator = int(severe.sum())
    return {"severe_rows": denominator, "severe_to_3_5": errors,
            "severe_undertriage_rate": errors / denominator if denominator else 0.0}


def scored(y, prediction, probabilities):
    return {**evaluate_predictions(y, prediction, probabilities), **undertriage(y, prediction)}


def eligible(frame):
    return (frame.age.between(18, 100) & frame[CORE_VITALS].notna().all(axis=1)
            & (frame.systolic_bp > frame.diastolic_bp))


def margin_policy(y, prediction, probabilities):
    sorted_scores = np.sort(probabilities, axis=1)
    gap = sorted_scores[:, -1] - sorted_scores[:, -2]
    severe = np.asarray(y) <= 2
    candidates = []
    for threshold in PROTOCOL["margin_grid"]:
        accepted = gap >= threshold
        coverage = float(accepted.mean())
        severe_coverage = float(accepted[severe].mean())
        if coverage < 0.8 or severe_coverage < 0.8:
            continue
        metrics = scored(y[accepted], prediction[accepted], probabilities[accepted])
        candidates.append({"minimum_margin": threshold, "coverage": coverage,
                           "severe_coverage": severe_coverage, "accepted_rows": int(accepted.sum()),
                           "metrics": metrics})
    selected = min(candidates, key=lambda r: (r["metrics"]["severe_undertriage_rate"],
                                              -r["metrics"]["macro_f1"], -r["coverage"], r["minimum_margin"]))
    return {**selected, "selection_split": "validation", "validation_rows": len(y),
            "probability_calibrated": False, "clinical_cutoff": False,
            "candidate_thresholds": PROTOCOL["margin_grid"]}


def main():
    registry = read_registry()
    full_models = [key for key, value in registry["models"].items() if value.get("uses_labs", True)]
    candidate_templates = [key for key in full_models if registry["models"][key]["algorithm"] != "SoftVoting"]
    identity = {
        "protocol": {**PROTOCOL, "candidate_templates": candidate_templates, "full_models": full_models},
        "script_sha256": sha256(__file__),
        "train_sha256": sha256(ROOT / "data/processed/train.csv"),
        "validation_sha256": sha256(ROOT / "data/processed/validation.csv"),
        "model_hashes": {key: registry["models"][key]["sha256"] for key in full_models},
        "runtime_versions": registry["runtime_versions"],
    }
    study_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT / "outputs" / "demo_review" / study_id
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != identity:
        raise ValueError("Study identity mismatch")
    write_json(protocol_path, identity)  # Commit the rules before looking at candidate results.
    train = pd.read_csv(ROOT / "data/processed/train.csv", dtype={"patient_id": str})
    validation = pd.read_csv(ROOT / "data/processed/validation.csv", dtype={"patient_id": str})
    assert not set(train.patient_id) & set(validation.patient_id)
    folds, _ = group_folds(train, n_splits=3)
    usable = validation.loc[eligible(validation)].copy()
    X_train, X_val = make_features(train), make_features(usable)
    y_train, y_val = train[TARGET].to_numpy(), usable[TARGET].to_numpy()
    all_val_X, all_val_y = make_features(validation), validation[TARGET].to_numpy()
    records, policies = {}, {}

    for key in full_models:
        source = ROOT / "demo/artifacts" / registry["models"][key]["file"]
        if sha256(source) != registry["models"][key]["sha256"]:
            raise ValueError("Frozen model changed")
        frozen = joblib.load(source)
        probabilities = frozen.predict_proba(X_val)
        prediction = frozen.predict(X_val)
        policies[key] = margin_policy(y_val, prediction, probabilities)

    for key in candidate_templates:
        source = ROOT / "demo/artifacts" / registry["models"][key]["file"]
        frozen = joblib.load(source)
        candidate_path = out / f"{key}_no_labs.joblib"
        record_path = out / f"{key}_no_labs.json"
        if record_path.exists():
            record = read_json(record_path)
            if sha256(candidate_path) != record["artifact"]["sha256"]:
                raise ValueError("Candidate cache checksum mismatch")
            candidate = joblib.load(candidate_path)
        else:
            from sklearn.pipeline import Pipeline
            pre = clone(frozen.named_steps["preprocessor"])
            new_transformers = []
            for name, transformer, columns in pre.transformers:
                kept = [field for field in columns if field not in LAB_DEPENDENT]
                if kept:
                    new_transformers.append((name, transformer, kept))
            pre.transformers = new_transformers
            raw_clf = frozen.named_steps["classifier"]
            if isinstance(raw_clf, ValidationDecisionClassifier):
                raw_clf = raw_clf.estimator
            base_pipe = Pipeline([("preprocessor", pre), ("classifier", clone(raw_clf))])
            print(f"Training {key} without labs on {len(train)} train rows (with OOF CV decision tuning)...", flush=True)
            started = time.perf_counter()
            oof_p = _oof_probabilities(base_pipe, X_train, y_train, folds)
            weights, decision = tune_class_weights(y_train, oof_p, source="train_oof_cv")
            candidate = clone(base_pipe).fit(X_train, y_train)
            clf_fitted = candidate.named_steps["classifier"]
            if key == "baseline_LogisticRegression" and np.max(clf_fitted.n_iter_) >= 2000:
                raise RuntimeError("Lab-free Logistic Regression did not converge")
            candidate.steps[-1] = ("classifier", ValidationDecisionClassifier(clf_fitted, tuple(weights)))
            joblib.dump(candidate, candidate_path)
            predicted, scores = candidate.predict(X_val), candidate.predict_proba(X_val)
            all_predicted, all_scores = candidate.predict(all_val_X), candidate.predict_proba(all_val_X)
            record = {
                "template_model": key, "algorithm": registry["models"][key]["algorithm"],
                "strategy": registry["models"][key]["strategy"], "uses_labs": False,
                "training_rows": len(train), "validation_rows": len(usable),
                "decision_tuning": decision,
                "validation_metrics": scored(y_val, predicted, scores),
                "all_validation_metrics": scored(all_val_y, all_predicted, all_scores),
                "artifact": {"file": candidate_path.name, "sha256": sha256(candidate_path)},
                "fit_seconds": round(time.perf_counter() - started, 3),
            }
            np.savez_compressed(out / f"{key}_no_labs_validation.npz", y_true=y_val,
                                y_pred=predicted, probabilities=scores)
            write_json(record_path, record)
        # Validate that lab values (present or missing) cannot affect a lab-free pipeline.
        sample_raw = usable.iloc[:100].copy()
        altered_hi = sample_raw.copy()
        altered_hi.loc[:, LABS] = 999999.0
        altered_nan = sample_raw.copy()
        altered_nan.loc[:, LABS] = np.nan
        base_X, hi_X, nan_X = make_features(sample_raw), make_features(altered_hi), make_features(altered_nan)
        np.testing.assert_array_equal(candidate.named_steps["preprocessor"].transform(base_X),
                                      candidate.named_steps["preprocessor"].transform(hi_X))
        np.testing.assert_array_equal(candidate.named_steps["preprocessor"].transform(base_X),
                                      candidate.named_steps["preprocessor"].transform(nan_X))
        np.testing.assert_allclose(candidate.predict_proba(base_X), candidate.predict_proba(hi_X), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(candidate.predict_proba(base_X), candidate.predict_proba(nan_X), atol=1e-12, rtol=1e-12)
        records[key] = record
        print(f"{key}: undertriage={record['validation_metrics']['severe_to_3_5']}; F1={record['validation_metrics']['macro_f1']:.5f}", flush=True)

    old = joblib.load(ROOT / "demo/artifacts" / registry["models"][registry["selected_model"]]["file"])
    masked_raw = usable.copy()
    masked_raw.loc[:, LABS] = np.nan
    masked = make_features(masked_raw)
    reference = scored(y_val, old.predict(masked), old.predict_proba(masked))

    def passes_guard(metrics):
        return bool(
            metrics["severe_undertriage_rate"] <= reference["severe_undertriage_rate"]
            and metrics["macro_f1"] >= reference["macro_f1"] - 0.005
            and all(metrics["per_class"][str(c)]["recall"] >= reference["per_class"][str(c)]["recall"] - 0.01 for c in [1, 2])
        )

    eligible_keys = [key for key, item in records.items() if passes_guard(item["validation_metrics"])]
    pool = eligible_keys if eligible_keys else list(records)
    selected = min(pool, key=lambda key: (records[key]["validation_metrics"]["severe_undertriage_rate"],
                                          -records[key]["validation_metrics"]["macro_f1"],
                                          -records[key]["validation_metrics"]["macro_recall"], key))
    selected_record = records[selected]
    candidate = joblib.load(out / selected_record["artifact"]["file"])
    policies["triage_without_labs"] = margin_policy(y_val, candidate.predict(X_val), candidate.predict_proba(X_val))
    chosen = selected_record["validation_metrics"]
    promoted = bool(eligible_keys)
    report = {
        "study_id": study_id, "identity": identity, "train_rows": len(train),
        "validation_rows": len(usable), "all_validation_rows": len(validation),
        "excluded_validation_rows": len(validation) - len(usable),
        "selected_template": selected, "selected_candidate": selected_record,
        "candidates": records, "masked_reference": reference, "promoted_on_validation": bool(promoted),
        "review_policies": policies, "new_independent_test_available": False,
        "test_opened": False, "synthetic_data": True,
    }
    write_json(out / "report.json", report)
    receipt = {"study_id": study_id, "directory": out.relative_to(ROOT).as_posix(),
               "report_sha256": sha256(out / "report.json"), "protocol_sha256": sha256(protocol_path)}
    write_json(ROOT / "outputs/latest_demo_review.json", receipt)
    print(json.dumps({"study_id": study_id, "selected": selected, "promoted": bool(promoted),
                      "validation_rows": len(usable), "new_undertriage": chosen["severe_to_3_5"],
                      "masked_undertriage": reference["severe_to_3_5"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
