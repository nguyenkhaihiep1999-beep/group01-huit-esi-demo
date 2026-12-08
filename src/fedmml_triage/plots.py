"""Notebook-visible figures with the exact same exported PNGs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from .config import CLASSES
from .io import read_json
from .metrics import metric_table


def class_distribution(frame):
    counts = frame.esi_level.value_counts().reindex(CLASSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar([f"ESI {c}" for c in CLASSES], counts, color="#396888")
    ax.set(title="FedMML: phan bo nhan ESI", xlabel="Muc ESI", ylabel="So luot kham")
    fig.text(0.5, 0.01, "Nguon: CSV FedMML hien co; toan bo du lieu", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, 1))
    return fig


def comparison_plot(metrics, path, split_name="Test"):
    table = metric_table(metrics)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (key, label) in zip(axes, [("macro_f1", "Macro F1"), ("macro_recall", "Macro Recall"), ("roc_auc_macro_ovr", "ROC-AUC macro OvR")]):
        values = table[key]
        palette = ["#496b83", "#6e8190", "#355366", "#234761"]
        ax.bar(values.index, values, color=palette[:len(values)])
        ax.set(title=f"{split_name}: {label}", xlabel="Thuat toan", ylabel="Diem (0-1)", ylim=(0, 1.05))
        ax.tick_params(axis="x", rotation=22)
        for i, value in enumerate(values):
            ax.text(i, value + .015, f"{value:.4f}", ha="center", fontsize=9)
    fig.text(.5, .01, f"Nguon: FedMML, tap {split_name}; {len(metrics)} model da khoa", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def confusion_plot(metrics, path):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.8 * len(metrics), 4.5), squeeze=False)
    axes = axes.ravel()
    for ax, (name, values) in zip(axes, metrics.items()):
        matrix = np.asarray(values["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        ax.set(title=f"Test: {name}", xlabel="ESI du doan", ylabel="ESI thuc te",
               xticks=range(5), xticklabels=CLASSES, yticks=range(5), yticklabels=CLASSES)
        for row in range(5):
            for col in range(5):
                ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                        color="white" if matrix[row, col] > matrix.max() / 2 else "black", fontsize=9)
    fig.text(.5, .01, "Nguon: FedMML test; moi o la so luot kham, khong chuan hoa", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def roc_plot(out):
    out = Path(out)
    names = list(read_json(out / "test_metrics.json")["test_metrics"])
    fig, axes = plt.subplots(1, len(names), figsize=(4.8 * len(names), 4.5), squeeze=False)
    axes = axes.ravel()
    for ax, name in zip(axes, names):
        with np.load(out / f"{name}_test_predictions.npz", allow_pickle=False) as saved:
            y, probabilities = saved["y"], saved["probabilities"]
        for i, level in enumerate(CLASSES):
            fpr, tpr, _ = roc_curve((y == level).astype(int), probabilities[:, i])
            ax.plot(fpr, tpr, label=f"ESI {level}: AUC={auc(fpr, tpr):.3f}", linewidth=1.4)
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=.8)
        ax.set(title=f"Test ROC OvR: {name}", xlabel="False positive rate (0-1)", ylabel="True positive rate (0-1)", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=8, loc="lower right")
    fig.text(.5, .01, "Nguon: FedMML test; moi duong la mot lop ESI so voi cac lop con lai", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(out / "figures" / "roc_curves.png", dpi=150, bbox_inches="tight")
    return fig
