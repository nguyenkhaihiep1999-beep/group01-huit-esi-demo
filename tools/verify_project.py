"""Verify source preservation, executed notebooks and every current artifact/receipt hash."""

from pathlib import Path
import sys
import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedmml_triage.config import SOURCE
from fedmml_triage.experiment import verify_lock
from fedmml_triage.io import read_json, sha256


def main():
    plan = read_json(ROOT / "configs" / "split_plan.json")
    assert sha256(SOURCE) == plan["source_sha256"], "Source CSV changed"
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    expected_nbs = [
        "01_preprocessing.ipynb",
        "02_model_comparison.ipynb",
        "03_ordinal_cascade_and_training_curves.ipynb",
    ]
    assert [p.name for p in notebooks] == expected_nbs, f"Unexpected notebooks: {[p.name for p in notebooks]}"
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        assert all(cell.execution_count is not None and cell.outputs for cell in cells), f"Unexecuted/empty output in {path.name}"
        assert not any(o.output_type == "error" for cell in cells for o in cell.outputs), f"Error output in {path.name}"
        png_count = sum("image/png" in o.get("data", {}) for cell in cells for o in cell.outputs)
        assert png_count >= (1 if path.name.startswith("01") else 4), f"Plots not embedded under notebook cells: {path.name}"
        print(f"PASS notebook: {path.name}, {len(cells)} code cells with outputs")
    latest = read_json(ROOT / "outputs" / "latest_run.json")
    out = ROOT / latest["directory"]
    lock = read_json(out / "model_lock.json")
    verify_lock(lock, out)
    receipt = read_json(out / "evaluation_receipt.json")
    assert sha256(out / "model_lock.json") == receipt["model_lock_sha256"]
    assert sha256(out / "test_metrics.json") == receipt["report_sha256"]
    for name, expected in receipt["prediction_sha256"].items():
        assert sha256(out / f"{name}_test_predictions.npz") == expected
    report = read_json(out / "test_metrics.json")
    for name, metrics in report["test_metrics"].items():
        assert sum(sum(row) for row in metrics["confusion_matrix"]) == report["test_rows"]
        assert all(0 <= metrics[key] <= 1 for key in ["macro_f1", "macro_recall", "roc_auc_macro_ovr", "accuracy"])
    for name in ["ml", "backend", "frontend", "contracts", "eda_output", "requirements", "scripts"]:
        assert not (ROOT / name).exists(), f"Legacy directory remains: {name}"
    print(f"PASS source CSV, 3 model hashes, test receipt, prediction hashes, confusion matrices and cleanup; run={latest['run_id']}")
    balancing_latest = ROOT / "outputs" / "latest_balancing.json"
    if balancing_latest.exists():
        from fedmml_triage.balancing.study import verify_study
        saved = read_json(balancing_latest)
        study_out = ROOT / saved["directory"]
        identity = read_json(study_out / "study_manifest.json")
        baseline_out = ROOT / "outputs" / "experiments" / identity["baseline_run_id"]
        study = {"study_id": saved["study_id"], "out": study_out, "identity": identity,
                 "baseline_out": baseline_out, "baseline_lock": read_json(baseline_out / "model_lock.json")}
        assert verify_study(study)
        result_notebook = nbformat.read(ROOT / "notebooks" / "02_model_comparison.ipynb", as_version=4)
        assert sum(c.cell_type == "code" for c in result_notebook.cells) >= 15
        assert sum("image/png" in o.get("data", {}) for c in result_notebook.cells if c.cell_type == "code" for o in c.outputs) >= 7
        print(f"PASS balancing: six strategies x three models x three folds; study={saved['study_id']}")
    enhanced_latest = ROOT / "outputs" / "latest_enhancements.json"
    if enhanced_latest.exists():
        from fedmml_triage.experiment import evaluate_final
        enhanced = read_json(enhanced_latest)
        enhanced_out = ROOT / enhanced["directory"]
        enhanced_lock = read_json(enhanced_out / "model_lock.json")
        evaluate_final({"out": enhanced_out}, enhanced_lock, update_latest=False)
        assert set(enhanced_lock["models"]) == {"LogisticRegression", "RandomForest", "XGBoost", "SoftVoting"}
        for record in enhanced_lock["models"].values():
            assert record["decision_tuning"]["source"] == "train_oof_cv"
            assert record["decision_tuning"]["tuned_macro_f1"] >= record["decision_tuning"]["argmax_macro_f1"]
        print(f"PASS enhancements: four frozen models, OOF CV decisions and test receipt; run={enhanced['run_id']}")
    specialist_latest = ROOT / "outputs" / "latest_specialist_45.json"
    if specialist_latest.exists():
        spec = read_json(specialist_latest)
        assert sha256(ROOT / spec["directory"] / "report.json") == spec["report_sha256"]
        print(f"PASS specialist ESI 4-5 study: study={spec['study_id']}, promoted={spec['promoted_on_validation']}")
    stability_latest = ROOT / "outputs" / "latest_stability.json"
    if stability_latest.exists():
        stab = read_json(stability_latest)
        assert sha256(ROOT / stab["directory"] / "summary.json") == stab["summary_sha256"]
        print(f"PASS multi-split stability audit: study={stab['study_id']}, splits={stab['total_splits']}")
    ordinal_summary_path = ROOT / "outputs" / "v3_ordinal" / "summary_v3.json"
    if ordinal_summary_path.exists():
        ord_sum = read_json(ordinal_summary_path)
        tp = ord_sum["temporal_split_plan"]
        assert tp["patient_overlap"] == 0 and tp["temporal_overlap"] == 0
        assert tp["historical_test_exposure"] is False
        for split_key, info in tp["splits"].items():
            assert sha256(ROOT / info["file"]) == info["sha256"], f"Temporal split SHA mismatch: {split_key}"
        reg_path = ROOT / "demo" / "artifacts" / "model_registry.json"
        reg_sha_path = ROOT / "demo" / "artifacts" / "model_registry.sha256"
        assert sha256(reg_path) == reg_sha_path.read_text(encoding="utf-8").strip().split()[0]
        reg = read_json(reg_path)
        expected_model_files = set()
        for mid, mrec in reg["models"].items():
            mpath = ROOT / "demo" / "artifacts" / mrec["file"]
            assert sha256(mpath) == mrec["sha256"], f"Model SHA mismatch: {mid}"
            expected_model_files.add(mpath.name)
        disk_model_files = {p.name for p in (ROOT / "demo" / "artifacts" / "models").glob("*.joblib")}
        orphans = disk_model_files - expected_model_files
        assert not orphans, f"Orphan model files on disk not in registry: {sorted(orphans)}"
        from fedmml_triage.compat import load_joblib_compat
        for mid, mrec in reg["models"].items():
            mdl = load_joblib_compat(ROOT / "demo" / "artifacts" / mrec["file"])
            assert list(mdl.classes_) == [1, 2, 3, 4, 5], f"Invalid classes in {mid}"
        print(
            f"PASS ordinal suite & 2023 patient-year holdout: run={ord_sum['run_id']}, "
            f"{len(reg['models'])} SHA-256 models (0 orphans, compat-loaded), 0 patient/temporal overlap"
        )


if __name__ == "__main__":
    main()
