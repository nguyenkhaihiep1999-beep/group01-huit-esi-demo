"""Scientific figures displayed directly under the balancing notebook cells."""

import matplotlib.pyplot as plt
import numpy as np

from ..config import CLASSES
from .estimators import STRATEGIES


LABELS = ["Baseline", "Balanced\nglobal", "Weights\n4-5 soft", "Weight 5\nx2", "Over-\nsample 5", "Under-\nsample 4"]


def cv_plot(study, results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, result in results.items():
        records = {r["strategy"]: r for r in result["candidates"]}
        for ax, key, title in zip(axes, ["macro_f1", "f1_esi_5"], ["CV Macro F1", "CV ESI 5 F1"]):
            values = [records[s]["cv_mean"][key] for s in STRATEGIES]
            spread = [records[s]["cv_std"][key] for s in STRATEGIES]
            ax.errorbar(range(6), values, yerr=spread, marker="o", capsize=3, label=name, linewidth=1.3)
            ax.set(title=title, ylabel="Mean score +/- fold SD", xlabel="Training balancing strategy",
                   xticks=range(6), xticklabels=LABELS, ylim=(0, 1))
            ax.grid(axis="y", alpha=.2)
            ax.legend(fontsize=8)
    fig.text(.5, .015, "FedMML train: same 3 patient folds; fixed baseline hyperparameters", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(study["out"] / "figures" / "balancing_cv.png", dpi=150, bbox_inches="tight")
    return fig


def validation_plot(study, results):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    x = np.arange(5)
    for ax, (name, result) in zip(axes, results.items()):
        before = [result["baseline_validation_metrics"]["per_class"][str(c)]["f1-score"] for c in CLASSES]
        after = [result["validation_metrics"]["per_class"][str(c)]["f1-score"] for c in CLASSES]
        ax.bar(x - .18, before, width=.36, label="Baseline", color="#8b9eaa")
        ax.bar(x + .18, after, width=.36, label="CV-selected", color="#355366")
        for i, value in enumerate(after):
            ax.text(i + .18, value + .018, f"{value:.3f}", ha="center", fontsize=8)
        ax.set(title=f"{name}\n{result['selected_strategy']}", xlabel="ESI class", ylabel="Validation F1",
               xticks=x, xticklabels=CLASSES, ylim=(0, 1.1))
        ax.legend(fontsize=8, loc="upper right")
    fig.text(.5, .015, "FedMML validation: 15 patients; strategies selected using train CV only", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(study["out"] / "figures" / "balancing_validation_f1.png", dpi=150, bbox_inches="tight")
    return fig


def final_plot(study, report):
    before, after = report["baseline_test_metrics"], report["selected_test_metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    x = np.arange(5)
    for ax, metric, title in zip(axes, ["f1-score", "recall"], ["Test F1", "Test Recall"]):
        a = [before["per_class"][str(c)][metric] for c in CLASSES]
        b = [after["per_class"][str(c)][metric] for c in CLASSES]
        ax.bar(x - .18, a, width=.36, label="Previous baseline", color="#8b9eaa")
        ax.bar(x + .18, b, width=.36, label="Selected on validation", color="#355366")
        ax.set(title=title, xlabel="ESI class", ylabel="Score (0-1)", xticks=x, xticklabels=CLASSES, ylim=(0, 1.1))
        ax.legend(fontsize=8)
    fig.text(.5, .01, "FedMML test benchmark: 23 patients; historically exposed test", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(study["out"] / "figures" / "balancing_test_per_class.png", dpi=150, bbox_inches="tight")
    return fig
