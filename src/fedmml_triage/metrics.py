"""Classification, ordinal, 4-tier physiological, calibration, bootstrap, and cost metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from .config import CLASSES

# Non-equidistant, asymmetric clinical cost matrix C[true_idx, pred_idx].
# Research-only hypothetical weights penalizing severe undertriage more than overtriage.
CLINICAL_COST_MATRIX = np.array(
    [
        [0.0, 10.0, 35.0, 80.0, 120.0],   # True ESI 1
        [2.0,  0.0,  8.0, 35.0,  60.0],   # True ESI 2
        [4.0,  2.0,  0.0,  5.0,  12.0],   # True ESI 3
        [8.0,  5.0,  2.0,  0.0,   1.5],   # True ESI 4
        [12.0, 8.0,  4.0,  1.0,   0.0],   # True ESI 5
    ],
    dtype=float,
)

NAMED_COST_MATRICES = {
    "default": CLINICAL_COST_MATRIX,
    "mild_linear": np.array(
        [
            [0.0,  5.0, 15.0, 30.0, 45.0],
            [1.0,  0.0,  5.0, 15.0, 25.0],
            [2.0,  1.0,  0.0,  3.0,  6.0],
            [4.0,  2.0,  1.0,  0.0,  1.2],
            [6.0,  4.0,  2.0,  1.0,  0.0],
        ],
        dtype=float,
    ),
    "strict_safety": np.array(
        [
            [0.0, 20.0, 60.0, 140.0, 200.0],
            [2.0,  0.0, 14.0,  60.0, 100.0],
            [4.0,  2.0,  0.0,   6.0,  16.0],
            [8.0,  5.0,  2.0,   0.0,   1.5],
            [12.0, 8.0,  4.0,   1.0,   0.0],
        ],
        dtype=float,
    ),
}


def expected_cost_decision(probabilities, cost_matrix=CLINICAL_COST_MATRIX):
    """Bayes optimal ordinal decision: argmin_j sum_i C[i, j] * P(Y = i | x)."""
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != len(CLASSES):
        raise ValueError("Expected probability matrix with 5 columns (ESI 1..5).")
    expected_costs = probs @ np.asarray(cost_matrix, dtype=float)
    return np.asarray(CLASSES)[np.argmin(expected_costs, axis=1)]


def compute_ordinal_metrics(y_true, y_pred, cost_matrix=CLINICAL_COST_MATRIX):
    """Compute order-aware and direction-aware clinical triage metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    total = max(len(y_true), 1)
    abs_err = np.abs(y_true - y_pred)

    undertriage_mask = y_pred > y_true
    overtriage_mask = y_pred < y_true
    severe_mask = y_true <= 2
    severe_count = int(np.sum(severe_mask))
    severe_to_3_5 = int(np.sum(severe_mask & (y_pred >= 3)))
    severe_to_4_5 = int(np.sum(severe_mask & (y_pred >= 4)))

    cost_total = float(np.sum(cm * np.asarray(cost_matrix, dtype=float)))
    mean_cost = cost_total / total

    qwk = float(cohen_kappa_score(y_true, y_pred, labels=CLASSES, weights="quadratic"))
    return {
        "quadratic_weighted_kappa": qwk,
        "ordinal_mae": float(np.mean(abs_err)),
        "off_by_one_accuracy": float(np.mean(abs_err <= 1)),
        "mean_clinical_cost": mean_cost,
        "undertriage_rate": float(np.mean(undertriage_mask)),
        "overtriage_rate": float(np.mean(overtriage_mask)),
        "critical_undertriage_to_3_5": severe_to_3_5,
        "critical_undertriage_to_4_5": severe_to_4_5,
        "critical_total": severe_count,
    }


def compute_four_tier_metrics(y_true, y_pred):
    """Collapse ESI {4, 5} into a single low-acuity physiological tier {1, 2, 3, 4-5}."""
    yt = np.minimum(np.asarray(y_true, dtype=int), 4)
    yp = np.minimum(np.asarray(y_pred, dtype=int), 4)
    labels_4 = (1, 2, 3, 4)
    rep = classification_report(yt, yp, labels=labels_4, output_dict=True, zero_division=0)
    return {
        "four_tier_macro_f1": float(f1_score(yt, yp, labels=labels_4, average="macro", zero_division=0)),
        "four_tier_qwk": float(cohen_kappa_score(yt, yp, labels=labels_4, weights="quadratic")),
        "four_tier_accuracy": float(accuracy_score(yt, yp)),
        "four_tier_per_class": {
            "1": rep["1"],
            "2": rep["2"],
            "3": rep["3"],
            "4_5": rep["4"],
        },
    }


def expected_calibration_error(y_true, probabilities, n_bins=10):
    """Top-label Expected Calibration Error (ECE) using equal-width confidence bins."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    confidences = np.max(probs, axis=1)
    preds = np.asarray(CLASSES)[np.argmax(probs, axis=1)]
    correct = (preds == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(correct[mask]))
            conf = float(np.mean(confidences[mask]))
            ece += (cnt / n) * abs(acc - conf)
            bins.append({"bin_low": float(lo), "bin_high": float(hi), "count": cnt, "accuracy": acc, "confidence": conf})
    return float(ece), bins


def multiclass_brier_score(y_true, probabilities):
    """Multiclass Brier score: mean_i sum_k (p_ik - y_ik)^2."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    onehot = np.eye(len(CLASSES), dtype=float)[y_true - 1]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def holm_bonferroni(p_values):
    """Return Holm-Bonferroni adjusted p-values in the original order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj_sorted[rank] = running_max
    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted
    return [float(x) for x in adj]


def patient_cluster_ci(y_true, y_pred, patient_ids, n_boot=1000, seed=42):
    """Patient-cluster bootstrap 95% CIs for QWK, mean clinical cost, and Macro F1."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    pids = np.asarray(patient_ids)
    unique_pids = np.unique(pids)
    pid_to_idx = {pid: np.where(pids == pid)[0] for pid in unique_pids}
    rng = np.random.RandomState(seed)

    qwks, costs, f1s = [], [], []
    n_clusters = len(unique_pids)
    for _ in range(n_boot):
        sampled = rng.choice(unique_pids, size=n_clusters, replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in sampled])
        yt, yp = y_true[idx], y_pred[idx]
        m = compute_ordinal_metrics(yt, yp)
        qwks.append(m["quadratic_weighted_kappa"])
        costs.append(m["mean_clinical_cost"])
        f1s.append(float(f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0)))

    def _ci(arr):
        a = np.asarray(arr, dtype=float)
        return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]

    return {
        "n_clusters": int(n_clusters),
        "n_boot": int(n_boot),
        "qwk_ci95": _ci(qwks),
        "cost_ci95": _ci(costs),
        "macro_f1_ci95": _ci(f1s),
    }


def paired_cluster_bootstrap(y_true, pred_a, pred_b, patient_ids, n_boot=1000, seed=42):
    """Paired patient-cluster bootstrap comparing model A minus reference model B."""
    y_true = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    pids = np.asarray(patient_ids)
    unique_pids = np.unique(pids)
    pid_to_idx = {pid: np.where(pids == pid)[0] for pid in unique_pids}
    rng = np.random.RandomState(seed)

    dqwk, dcost, dmae = [], [], []
    n_clusters = len(unique_pids)
    for _ in range(n_boot):
        sampled = rng.choice(unique_pids, size=n_clusters, replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in sampled])
        yt = y_true[idx]
        ma = compute_ordinal_metrics(yt, pred_a[idx])
        mb = compute_ordinal_metrics(yt, pred_b[idx])
        dqwk.append(ma["quadratic_weighted_kappa"] - mb["quadratic_weighted_kappa"])
        dcost.append(ma["mean_clinical_cost"] - mb["mean_clinical_cost"])
        dmae.append(ma["ordinal_mae"] - mb["ordinal_mae"])

    def _summarize(diffs, obs_diff):
        a = np.asarray(diffs, dtype=float)
        p_two = float(2.0 * min(np.mean(a <= 0.0), np.mean(a >= 0.0)))
        p_two = min(1.0, max(p_two, 1.0 / (n_boot + 1)))
        return {
            "delta": float(obs_diff),
            "ci95": [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))],
            "p_value": p_two,
        }

    obs_a = compute_ordinal_metrics(y_true, pred_a)
    obs_b = compute_ordinal_metrics(y_true, pred_b)
    return {
        "qwk": _summarize(dqwk, obs_a["quadratic_weighted_kappa"] - obs_b["quadratic_weighted_kappa"]),
        "mean_clinical_cost": _summarize(dcost, obs_a["mean_clinical_cost"] - obs_b["mean_clinical_cost"]),
        "ordinal_mae": _summarize(dmae, obs_a["ordinal_mae"] - obs_b["ordinal_mae"]),
    }


def random_monotone_cost_matrices(n=100, seed=42):
    """Sample n normalized monotone asymmetric clinical cost matrices (undertriage > overtriage)."""
    rng = np.random.RandomState(seed)
    matrices = []
    for _ in range(n):
        c = np.zeros((5, 5), dtype=float)
        # Step severity weights decreasing from ESI 1->2 down to 4->5
        base_steps = np.sort(rng.uniform(1.0, 20.0, size=4))[::-1]
        asym = rng.uniform(1.5, 6.0)
        for i in range(5):
            for j in range(5):
                if i == j:
                    continue
                lo, hi = min(i, j), max(i, j)
                dist = float(np.sum(base_steps[lo:hi])) * (1.0 + 0.35 * (hi - lo - 1))
                if j > i:
                    # Undertriage penalized strictly more, especially for ESI 1-2
                    sev_boost = rng.uniform(1.5, 3.0) if i <= 1 else rng.uniform(1.0, 1.4)
                    c[i, j] = dist * asym * sev_boost
                else:
                    c[i, j] = dist * rng.uniform(0.3, 0.8)
        # Normalize max entry to 1.0 for comparable scale across matrices
        c = c / np.max(c)
        matrices.append(c)
    return matrices


def evaluate_predictions(y, prediction, probabilities):
    y = np.asarray(y, dtype=int)
    prediction = np.asarray(prediction, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(y), len(CLASSES)):
        raise ValueError("Expected one probability for each ESI class in order 1..5")
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Invalid probability distribution")
    if np.any(probabilities < -1e-9) or np.any(probabilities > 1 + 1e-9):
        raise ValueError("Probabilities must lie in [0, 1]")
    probabilities = np.clip(probabilities, 0.0, 1.0)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    if set(np.unique(y)) != set(CLASSES):
        raise ValueError("Macro ROC-AUC requires support for all five classes in this evaluation.")

    report = classification_report(y, prediction, labels=CLASSES, output_dict=True, zero_division=0)
    ordinal = compute_ordinal_metrics(y, prediction)
    four_tier = compute_four_tier_metrics(y, prediction)
    ece, _ = expected_calibration_error(y, probabilities)
    brier = multiclass_brier_score(y, probabilities)
    return {
        "macro_f1": float(f1_score(y, prediction, labels=CLASSES, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, prediction, labels=CLASSES, average="macro", zero_division=0)),
        "roc_auc_macro_ovr": float(roc_auc_score(y, probabilities, labels=CLASSES, multi_class="ovr", average="macro")),
        "accuracy": float(accuracy_score(y, prediction)),
        "recall_esi_1": float(report["1"]["recall"]),
        "recall_esi_2": float(report["2"]["recall"]),
        **ordinal,
        **four_tier,
        "ece": ece,
        "brier_score": brier,
        "per_class": {str(c): report[str(c)] for c in CLASSES},
        "confusion_matrix": confusion_matrix(y, prediction, labels=CLASSES).tolist(),
        "rows": len(y),
    }


def metric_table(metrics):
    cols = [
        "macro_f1",
        "macro_recall",
        "quadratic_weighted_kappa",
        "ordinal_mae",
        "mean_clinical_cost",
        "four_tier_macro_f1",
        "off_by_one_accuracy",
        "roc_auc_macro_ovr",
        "accuracy",
        "recall_esi_1",
        "recall_esi_2",
        "critical_undertriage_to_4_5",
    ]
    rows = []
    for algorithm, values in metrics.items():
        row = {"algorithm": algorithm}
        for key in cols:
            if key in values:
                row[key] = values[key]
        rows.append(row)
    return pd.DataFrame(rows).set_index("algorithm")


def select_winner(metrics):
    """Select using validation metrics only; never pass test metrics to this function."""
    return sorted(
        metrics,
        key=lambda name: (
            -metrics[name]["macro_f1"],
            -metrics[name].get("quadratic_weighted_kappa", 0.0),
            metrics[name].get("mean_clinical_cost", 999.0),
            -metrics[name]["macro_recall"],
            name,
        ),
    )[0]
