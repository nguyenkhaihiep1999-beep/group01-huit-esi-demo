"""[LEGACY v2.2] Copy v2.2 nominal frozen models into demo/artifacts.

NOTE (v2.5.0): For the current 8-model Ordinal + 2023 Holdout demo bundle,
use `python -X utf8 tools/run_v3_ordinal_suite.py` instead. Running this
legacy script directly requires `--allow-legacy-overwrite` so v2.5.0
artifacts are not overwritten accidentally.
"""

import argparse
from pathlib import Path
import shutil
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedmml_triage.config import CATEGORICAL, CLASSES, CONTINUOUS, VITALS
from fedmml_triage.experiment import create_context, verify_lock
from fedmml_triage.balancing.study import create_study, verify_study
from fedmml_triage.io import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", action="store_true",
                        help="Prepare base demo registry before running evaluate_demo_updates.py")
    parser.add_argument("--allow-legacy-overwrite", action="store_true",
                        help="Explicitly allow overwriting v2.5.0 artifacts with legacy v2.2 models")
    args = parser.parse_args()
    if not args.allow_legacy_overwrite:
        raise SystemExit(
            "Refusing to overwrite v2.5.0 demo/artifacts with legacy v2.2 models. "
            "Use `tools/run_v3_ordinal_suite.py` for v2.5.0, or pass --allow-legacy-overwrite."
        )
    context = create_context()
    baseline_out = context["out"]
    lock = read_json(baseline_out / "model_lock.json")
    verify_lock(lock, baseline_out)
    study = create_study(context)
    verify_study(study)
    selection = read_json(study["out"] / "selection_lock.json")
    final = read_json(study["out"] / "final_report.json")
    baseline_report = read_json(baseline_out / "test_metrics.json")
    if sha256(baseline_out / "test_metrics.json") != read_json(baseline_out / "evaluation_receipt.json")["report_sha256"]:
        raise ValueError("Baseline report receipt mismatch")
    target = ROOT / "demo" / "artifacts"
    models_dir = target / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for old_model in models_dir.glob("*.joblib"):
        old_model.unlink()
    selected_id = "selected_balancing" if final["promoted_on_validation"] else "baseline_" + selection["selected_algorithm"]
    registry = {
        "schema_version": 2, "demo_version": "2.2", "dataset": "FedMML", "classes": list(CLASSES), "selected_model": selected_id,
        "runtime_versions": {name: context["identity"]["dependency_versions"][name]
                             for name in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib"]},
        "provenance": {"baseline_run_id": context["run_id"], "study_id": study["study_id"],
                       "source_sha256": context["identity"]["source_sha256"],
                       "decision_tuning_source": "train_oof_cv",
                       "selected_on_validation": True, "test_not_used_for_selection": True,
                       "historical_test_exposure": True, "probability_calibrated": False},
        "test_rows": final["test_rows"], "test_patients": final["test_patients"],
        "models": {}, "examples": [],
        "categories": {name: sorted(context["train"][name].dropna().unique().tolist()) for name in CATEGORICAL},
        "training_ranges": {name: {"minimum": float(context["train"][name].min()), "maximum": float(context["train"][name].max())}
                            for name in CONTINUOUS},
    }
    sources = []
    if final["promoted_on_validation"]:
        record = selection["candidate_results"][selection["selected_algorithm"]]
        source_root = study["out"] if record["artifact"]["origin"] == "balancing" else baseline_out
        strategy_labels = {"oversample_5_to_4": "tăng mẫu ESI 5", "undersample_4_to_5": "giảm mẫu ESI 4",
                           "balanced_global": "trọng số cân bằng", "balanced_45_soft": "trọng số ESI 4–5 nhẹ",
                           "balanced_5_boost": "tăng trọng số ESI 5", "baseline": "baseline"}
        sources.append((selected_id, f"{selection['selected_algorithm']} · {strategy_labels[selection['selected_strategy']]}", source_root,
                        record, final["selected_test_metrics"], True))
    for algorithm in ["LogisticRegression", "RandomForest", "XGBoost", "SoftVoting"]:
        if algorithm not in lock["models"]:
            continue
        is_selected = (not final["promoted_on_validation"]) and (selection["selected_algorithm"] == algorithm)
        label = "Soft Voting · RF + XGBoost" if algorithm == "SoftVoting" else f"{algorithm} · OOF anti-overfit"
        sources.append(("baseline_" + algorithm, label, baseline_out,
                        lock["models"][algorithm], baseline_report["test_metrics"][algorithm], is_selected))
    for model_id, label, source_root, record, metrics, selected in sources:
        source = source_root / record["artifact"]["file"]
        if sha256(source) != record["artifact"]["sha256"]:
            raise ValueError("Model changed before packaging")
        destination = target / "models" / f"{model_id}.joblib"
        shutil.copyfile(source, destination)
        if sha256(destination) != sha256(source):
            raise ValueError("Model copy checksum mismatch")
        registry["models"][model_id] = {
            "label": label, "algorithm": record["algorithm"], "selected_on_validation": selected,
            "strategy": record.get("selected_strategy", "oof_tuned"),
            "file": destination.relative_to(target).as_posix(), "sha256": sha256(destination),
            "test_metrics": metrics, "validation_metrics": record["validation_metrics"],
            "uses_labs": True,
        }
    review_receipt_path = ROOT / "outputs/latest_demo_review.json"
    if not args.bootstrap and review_receipt_path.exists():
        receipt = read_json(review_receipt_path)
        review_root = (ROOT / receipt["directory"]).resolve()
        if not review_root.is_relative_to(ROOT / "outputs/demo_review") or sha256(review_root / "report.json") != receipt["report_sha256"]:
            raise ValueError("Review study checksum mismatch")
        review = read_json(review_root / "report.json")
        if review["identity"]["train_sha256"] != context["identity"]["split_hashes"]["train"] or review["identity"]["validation_sha256"] != context["identity"]["split_hashes"]["validation"]:
            raise ValueError("Review study uses different splits")
        for key, record in registry["models"].items():
            if review["identity"]["model_hashes"].get(key) != record["sha256"]:
                raise ValueError(f"Review study uses a different frozen model for {key}; run prepare_demo.py --bootstrap then evaluate_demo_updates.py")
            record["review_policy"] = review["review_policies"][key]
        if review["promoted_on_validation"]:
            chosen = review["selected_candidate"]
            source = review_root / chosen["artifact"]["file"]
            if sha256(source) != chosen["artifact"]["sha256"]:
                raise ValueError("Lab-free model checksum mismatch")
            destination = target / "models/triage_without_labs.joblib"
            shutil.copyfile(source, destination)
            registry["models"]["triage_without_labs"] = {
                "label": f"{chosen['algorithm']} · không xét nghiệm", "algorithm": chosen["algorithm"],
                "strategy": chosen["strategy"], "selected_on_validation": True, "uses_labs": False,
                "file": destination.relative_to(target).as_posix(), "sha256": sha256(destination),
                "test_metrics": None, "validation_metrics": chosen["validation_metrics"],
                "validation_rows": review["validation_rows"], "review_policy": review["review_policies"]["triage_without_labs"],
            }
        registry["review_study"] = {
            "study_id": review["study_id"], "validation_rows": review["validation_rows"],
            "all_validation_rows": review["all_validation_rows"], "excluded_validation_rows": review["excluded_validation_rows"],
            "selected_template": review["selected_template"], "promoted_on_validation": review["promoted_on_validation"],
            "masked_reference": review["masked_reference"],
            "candidates": {key: {"algorithm": value["algorithm"], "validation_metrics": value["validation_metrics"]}
                           for key, value in review["candidates"].items()},
            "test_opened": False, "new_independent_test_available": False,
        }
    # Deterministic train-only cases with complete vitals and consistent BP.
    # Never select an example by whether a model predicts its reference label.
    train = context["train"]
    eligible = (train[VITALS].notna().all(axis=1) & train.age.between(18, 100)
                & (train.systolic_bp > train.diastolic_bp))
    for level in CLASSES:
        case = train.loc[(train.esi_level == level) & eligible].sort_values("encounter_id").iloc[0]
        payload = {}
        for field in CONTINUOUS + CATEGORICAL:
            value = case[field]
            payload[field] = None if pd.isna(value) else (value.item() if hasattr(value, "item") else value)
        payload["arrival_timestamp"] = str(case.arrival_timestamp)
        registry["examples"].append({"id": f"train_esi_{level}", "label": f"Ca mẫu ESI {level} — tập train",
                                     "source_split": "train", "observed_esi": level, "input": payload})
    registry_path = target / "model_registry.json"
    write_json(registry_path, registry)
    (target / "model_registry.sha256").write_text(sha256(registry_path) + "\n", encoding="utf-8")
    for source, name in [(study["out"] / "figures" / "balancing_test_per_class.png", "test_per_class.png")]:
        shutil.copyfile(source, target / name)
    print(f"Prepared {len(registry['models'])} verified frozen pipelines and 5 train-only cases.")
    print(f"Default model: {registry['models'][selected_id]['label']}; no training or test evaluation performed.")


if __name__ == "__main__":
    main()
