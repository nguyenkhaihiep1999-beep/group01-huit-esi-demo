"""Run the complete synchronized OOF pipeline: main models, balancing, ESI 4-5 specialist, and 15-split stability."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fedmml_triage.balancing.plots import cv_plot, final_plot, validation_plot
from fedmml_triage.balancing.report import write_report as write_balancing_report
from fedmml_triage.balancing.study import (
    create_study, final_evaluation as balancing_final_evaluation,
    freeze_selection, run_algorithm as run_balancing_algorithm, verify_study,
)
from fedmml_triage.experiment import create_context, evaluate_final, lock_models, tune_algorithm
from fedmml_triage.io import write_json
from fedmml_triage.models import model_spaces
from fedmml_triage.plots import comparison_plot, confusion_plot, roc_plot
from fedmml_triage.report import write_summary
from fedmml_triage.studies.specialist_45 import run_specialist_study
from fedmml_triage.studies.stability import run_stability_study


def main():
    context = create_context()
    print(f"=== 1. Synchronized OOF Run: {context['run_id']} ===", flush=True)
    results = {name: tune_algorithm(context, name) for name in model_spaces()}
    lock = lock_models(context, results)
    final_report = evaluate_final(context, lock, update_latest=True)
    write_json(ROOT / "outputs" / "latest_enhancements.json", {
        "run_id": context["run_id"],
        "directory": context["out"].relative_to(ROOT).as_posix(),
        "selected_on_validation": lock["selected_on_validation"],
    })
    val_metrics = {name: item["validation_metrics"] for name, item in lock["models"].items()}
    plt.close(comparison_plot(val_metrics, context["out"] / "figures" / "validation_comparison.png", "Validation"))
    plt.close(comparison_plot(final_report["test_metrics"], context["out"] / "figures" / "test_comparison.png"))
    plt.close(confusion_plot(final_report["test_metrics"], context["out"] / "figures" / "confusion_matrices.png"))
    plt.close(roc_plot(context["out"]))
    write_summary(context, final_report)

    print("\n=== 2. Synchronized OOF Balancing Study ===", flush=True)
    study = create_study(context)
    bal_results = {name: run_balancing_algorithm(study, name) for name in model_spaces()}
    bal_lock = freeze_selection(study, bal_results)
    bal_report = balancing_final_evaluation(study, bal_lock)
    assert verify_study(study)
    plt.close(cv_plot(study, bal_results))
    plt.close(validation_plot(study, bal_results))
    plt.close(final_plot(study, bal_report))
    write_balancing_report(study, bal_lock, bal_report)
    print(f"Balancing promoted: {bal_report['promoted_on_validation']} ({bal_report['selected_algorithm']} / {bal_report['selected_strategy']})", flush=True)

    print("\n=== 3. Study 1A: Specialist ESI 4-5 Classifier ===", flush=True)
    spec_report = run_specialist_study(context, lock)
    print(f"Specialist promoted on validation: {spec_report['promoted_on_validation']} ({spec_report['promoted_specialist']})", flush=True)

    print("\n=== 4. Study 1B: 10-Split Distinct Patient-Group Stability Audit ===", flush=True)
    stab_report = run_stability_study(context, lock)
    for algo, stats in stab_report["models"].items():
        print(
            f"Stability {algo:18s}: F1={stats['macro_f1']['mean']:.4f} +/- {stats['macro_f1']['std']:.4f} "
            f"| AUC={stats['roc_auc_macro_ovr']['mean']:.4f} +/- {stats['roc_auc_macro_ovr']['std']:.4f} "
            f"| ESI5_R={stats['recall_esi_5']['mean']:.4f} +/- {stats['recall_esi_5']['std']:.4f} "
            f"| Gap={stats['overfit_gap']['mean']:.4f}",
            flush=True,
        )
    print("\nALL DEEP STUDIES COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
