"""Run enhanced training/validation/test while retaining the frozen demo registry."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fedmml_triage.experiment import create_context, evaluate_final, lock_models, tune_algorithm
from fedmml_triage.io import write_json
from fedmml_triage.models import model_spaces


def main():
    context = create_context()
    print(f"Enhanced run: {context['run_id']}", flush=True)
    results = {name: tune_algorithm(context, name) for name in model_spaces()}
    lock = lock_models(context, results)
    report = evaluate_final(context, lock, update_latest=False)
    write_json(ROOT / "outputs" / "latest_enhancements.json", {
        "run_id": context["run_id"], "directory": context["out"].relative_to(ROOT).as_posix(),
        "selected_on_validation": lock["selected_on_validation"],
    })
    print(f"Selected on validation: {lock['selected_on_validation']}", flush=True)
    for name, metrics in report["test_metrics"].items():
        print(f"{name}: test macro F1={metrics['macro_f1']:.5f}; ESI 4 F1={metrics['per_class']['4']['f1-score']:.5f}; "
              f"ESI 5 recall={metrics['per_class']['5']['recall']:.5f}", flush=True)
    print(context["out"], flush=True)


if __name__ == "__main__":
    main()
