"""Real training diagnostics: boosting loss curves, learning curves,
regularization curves, and ordinal vs nominal visual comparisons."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import CLASSES, SEED
from .metrics import evaluate_predictions
from .models import FoldWeightedXGB, make_preprocessor
from .ordinal import CANONICAL_XGB_PARAMS, SequentialOrdinalCascade

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1B365D"
BLUE = "#167AC6"
TEAL = "#0E8A7D"
AMBER = "#D97706"
RED = "#C0392B"
SLATE = "#64748B"


def compute_nominal_xgb_history(X_train, y_train, X_val, y_val, n_estimators=CANONICAL_XGB_PARAMS["n_estimators"]):
    """Fit regularized nominal XGBoost with eval_set to record real mlogloss curves (diagnostic only)."""
    prep = make_preprocessor("XGBoost")
    Xt = prep.fit_transform(X_train)
    Xv = prep.transform(X_val)
    from sklearn.utils.class_weight import compute_sample_weight
    sw = compute_sample_weight("balanced", y_train)
    clf = XGBClassifier(
        objective="multi:softprob",
        num_class=5,
        eval_metric="mlogloss",
        tree_method="hist",
        n_estimators=n_estimators,
        max_depth=5,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=0.1,
        gamma=1.0,
        early_stopping_rounds=25,
        n_jobs=4,
        random_state=SEED,
        verbosity=0,
    )
    clf.fit(Xt, y_train - 1, sample_weight=sw, eval_set=[(Xt, y_train - 1), (Xv, y_val - 1)], verbose=False)
    hist = clf.evals_result()
    return {
        "train_mlogloss": [float(v) for v in hist["validation_0"]["mlogloss"]],
        "val_mlogloss": [float(v) for v in hist["validation_1"]["mlogloss"]],
        "best_iteration": int(getattr(clf, "best_iteration", len(hist["validation_0"]["mlogloss"]) - 1)),
    }


def plot_training_loss_curves(nominal_hist, cascade_hist, out_path):
    """Plot 1+5 panel diagnostic training/validation loss curves on the 220-tree budget."""
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=160)
    axes_flat = axes.ravel()

    ax = axes_flat[0]
    ep = np.arange(1, len(nominal_hist["train_mlogloss"]) + 1)
    ax.plot(ep, nominal_hist["train_mlogloss"], color=BLUE, lw=2.0, label="Train mlogloss")
    ax.plot(ep, nominal_hist["val_mlogloss"], color=AMBER, lw=2.0, ls="--", label="Val mlogloss")
    best_i = nominal_hist["best_iteration"] + 1
    ax.axvline(best_i, color=RED, ls=":", lw=1.4, label=f"Best iter = {best_i}")
    ax.set_title("Baseline Nominal XGBoost (5 lớp độc lập)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Vòng lặp Boosting (n_estimators)")
    ax.set_ylabel("Multi-class LogLoss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    stage_titles = {
        1: "Tầng 1: ESI 1 vs ESI 2–5 (Hồi sức)",
        2: "Tầng 2: ESI 2 vs ESI 3–5 (Nguy cơ cao)",
        3: "Tầng 3: ESI 3 vs ESI 4–5 (Cấp cứu ổn định)",
        4: "Tầng 4: ESI 4 vs ESI 5 (Thuần số — T1)",
    }
    for idx, stage in enumerate((1, 2, 3, 4), start=1):
        ax = axes_flat[idx]
        h = cascade_hist[stage]
        ep = np.arange(1, len(h["train_logloss"]) + 1)
        ax.plot(ep, h["train_logloss"], color=TEAL, lw=2.0, label="Train LogLoss")
        ax.plot(ep, h["val_logloss"], color=RED, lw=2.0, ls="--", label="Val LogLoss")
        bi = h["best_iteration"] + 1
        ax.axvline(bi, color=NAVY, ls=":", lw=1.4, label=f"Early stop = {bi}")
        ax.set_title(stage_titles[stage], fontsize=10.5, fontweight="bold", color=NAVY)
        ax.set_xlabel("Vòng lặp Boosting")
        ax.set_ylabel("Binary LogLoss")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)

    ax = axes_flat[5]
    if "stage4_clinical" in cascade_hist:
        h = cascade_hist["stage4_clinical"]
        ep = np.arange(1, len(h["train_logloss"]) + 1)
        ax.plot(ep, h["train_logloss"], color="#2563EB", lw=2.0, label="Train LogLoss")
        ax.plot(ep, h["val_logloss"], color="#16A34A", lw=2.0, ls="--", label="Val LogLoss")
        bi = h["best_iteration"] + 1
        ax.axvline(bi, color=NAVY, ls=":", lw=1.4, label=f"Early stop = {bi}")
        ax.set_title("Tầng 4 (Cận trên): ESI 4 vs 5 + Lý do khám", fontsize=10.2, fontweight="bold", color=NAVY)
        ax.set_xlabel("Vòng lặp Boosting")
        ax.set_ylabel("Binary LogLoss")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)
    else:
        ax.axis("off")

    fig.suptitle(
        "Biểu đồ Hội tụ Huấn luyện (220 cây · Chẩn đoán riêng với Early Stopping = 25)",
        fontsize=12.8, fontweight="bold", color=NAVY, y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def compute_and_plot_learning_curves(train_df, X_train_enr, y_train, X_val_enr, y_val, out_path):
    """Patient-grouped learning curves (20% -> 100% training patients) for Bias-Variance diagnosis."""
    rng = np.random.RandomState(SEED)
    unique_pids = np.array(sorted(train_df["patient_id"].unique()))
    rng.shuffle(unique_pids)
    fractions = [0.20, 0.35, 0.50, 0.70, 0.85, 1.00]

    curves = {
        "LogisticRegression": {"n_rows": [], "tr_f1": [], "va_f1": [], "tr_qwk": [], "va_qwk": []},
        "XGBoost_Nominal": {"n_rows": [], "tr_f1": [], "va_f1": [], "tr_qwk": [], "va_qwk": []},
        "Sequential_Ordinal_Cascade_T1": {"n_rows": [], "tr_f1": [], "va_f1": [], "tr_qwk": [], "va_qwk": []},
    }

    for frac in fractions:
        k_pats = max(6, int(round(len(unique_pids) * frac)))
        sel_pids = set(unique_pids[:k_pats])
        mask = train_df["patient_id"].isin(sel_pids).to_numpy()
        X_sub = X_train_enr.iloc[mask]
        y_sub = y_train[mask]
        if len(np.unique(y_sub)) < 5:
            continue

        lr_pipe = Pipeline([
            ("prep", make_preprocessor("LogisticRegression")),
            ("clf", LogisticRegression(C=10.0, max_iter=1500, random_state=SEED)),
        ])
        lr_pipe.fit(X_sub, y_sub)
        m_tr = evaluate_predictions(y_sub, lr_pipe.predict(X_sub), lr_pipe.predict_proba(X_sub))
        m_va = evaluate_predictions(y_val, lr_pipe.predict(X_val_enr), lr_pipe.predict_proba(X_val_enr))
        curves["LogisticRegression"]["n_rows"].append(int(len(y_sub)))
        curves["LogisticRegression"]["tr_f1"].append(m_tr["macro_f1"])
        curves["LogisticRegression"]["va_f1"].append(m_va["macro_f1"])
        curves["LogisticRegression"]["tr_qwk"].append(m_tr["quadratic_weighted_kappa"])
        curves["LogisticRegression"]["va_qwk"].append(m_va["quadratic_weighted_kappa"])

        xgb_pipe = Pipeline([
            ("prep", make_preprocessor("XGBoost")),
            ("clf", FoldWeightedXGB(
                n_estimators=180, max_depth=5, learning_rate=0.05, min_child_weight=5,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, reg_alpha=0.1,
                gamma=1.0, weight_mode="balanced", n_jobs=4, random_state=SEED,
            )),
        ])
        xgb_pipe.fit(X_sub, y_sub)
        m_tr = evaluate_predictions(y_sub, xgb_pipe.predict(X_sub), xgb_pipe.predict_proba(X_sub))
        m_va = evaluate_predictions(y_val, xgb_pipe.predict(X_val_enr), xgb_pipe.predict_proba(X_val_enr))
        curves["XGBoost_Nominal"]["n_rows"].append(int(len(y_sub)))
        curves["XGBoost_Nominal"]["tr_f1"].append(m_tr["macro_f1"])
        curves["XGBoost_Nominal"]["va_f1"].append(m_va["macro_f1"])
        curves["XGBoost_Nominal"]["tr_qwk"].append(m_tr["quadratic_weighted_kappa"])
        curves["XGBoost_Nominal"]["va_qwk"].append(m_va["quadratic_weighted_kappa"])

        casc = SequentialOrdinalCascade(feature_mode="t1_with_labs", n_estimators=180, max_depth=4, random_state=SEED)
        casc.fit(X_sub, y_sub)
        m_tr = evaluate_predictions(y_sub, casc.predict(X_sub), casc.predict_proba(X_sub))
        m_va = evaluate_predictions(y_val, casc.predict(X_val_enr), casc.predict_proba(X_val_enr))
        curves["Sequential_Ordinal_Cascade_T1"]["n_rows"].append(int(len(y_sub)))
        curves["Sequential_Ordinal_Cascade_T1"]["tr_f1"].append(m_tr["macro_f1"])
        curves["Sequential_Ordinal_Cascade_T1"]["va_f1"].append(m_va["macro_f1"])
        curves["Sequential_Ordinal_Cascade_T1"]["tr_qwk"].append(m_tr["quadratic_weighted_kappa"])
        curves["Sequential_Ordinal_Cascade_T1"]["va_qwk"].append(m_va["quadratic_weighted_kappa"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    styles = {
        "LogisticRegression": ("LR (Tuyến tính)", SLATE),
        "XGBoost_Nominal": ("XGBoost Nominal (argmax)", AMBER),
        "Sequential_Ordinal_Cascade_T1": ("Ordinal Cascade T1 (τ = 0,5)", BLUE),
    }
    for key, (lbl, col) in styles.items():
        c = curves[key]
        xs = np.array(c["n_rows"]) / 1000.0
        ax1.plot(xs, c["tr_f1"], color=col, ls="--", marker="o", ms=5, alpha=0.7, label=f"{lbl} — Train")
        ax1.plot(xs, c["va_f1"], color=col, ls="-", lw=2.2, marker="s", ms=5.5, label=f"{lbl} — Val")
        ax2.plot(xs, c["tr_qwk"], color=col, ls="--", marker="o", ms=5, alpha=0.7, label=f"{lbl} — Train")
        ax2.plot(xs, c["va_qwk"], color=col, ls="-", lw=2.2, marker="s", ms=5.5, label=f"{lbl} — Val")

    ax1.set_title("(a) Đường học — Macro F1 theo quy mô tập huấn luyện", fontsize=11, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Số lượt khám huấn luyện (nghìn ca, chia theo patient_id)")
    ax1.set_ylabel("Macro F1")
    ax1.set_ylim(0.70, 0.89)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, ncol=1, loc="upper right")

    ax2.set_title("(b) Đường học — Chỉ số thứ bậc QWK theo quy mô tập huấn luyện", fontsize=11, fontweight="bold", color=NAVY)
    ax2.set_xlabel("Số lượt khám huấn luyện (nghìn ca, chia theo patient_id)")
    ax2.set_ylabel("Quadratic Weighted Kappa (QWK)")
    ax2.set_ylim(0.82, 0.94)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, ncol=1, loc="lower right")

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return curves


def compute_and_plot_regularization_curve(X_train_enr, y_train, X_val_enr, y_val, out_path):
    """Validation curve over max_depth (2..8) showing Bias-Variance & Overfit Gap."""
    depths = [2, 3, 4, 5, 6, 8]
    tr_f1, va_f1, tr_qwk, va_qwk = [], [], [], []
    for d in depths:
        m = SequentialOrdinalCascade(feature_mode="t1_with_labs", n_estimators=180, max_depth=d, random_state=SEED)
        m.fit(X_train_enr, y_train)
        mt = evaluate_predictions(y_train, m.predict(X_train_enr), m.predict_proba(X_train_enr))
        mv = evaluate_predictions(y_val, m.predict(X_val_enr), m.predict_proba(X_val_enr))
        tr_f1.append(mt["macro_f1"])
        va_f1.append(mv["macro_f1"])
        tr_qwk.append(mt["quadratic_weighted_kappa"])
        va_qwk.append(mv["quadratic_weighted_kappa"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=160)
    ax1.plot(depths, tr_f1, "o--", color=AMBER, lw=2, label="Train Macro F1")
    ax1.plot(depths, va_f1, "s-", color=BLUE, lw=2.2, label="Val Macro F1")
    ax1.fill_between(depths, va_f1, tr_f1, color=AMBER, alpha=0.12, label="Khoảng cách quá khớp (Gap)")
    ax1.axvline(4, color=TEAL, ls=":", lw=1.6, label="Độ sâu chọn (max_depth = 4)")
    ax1.set_title("(a) Đường kiểm định điều chuẩn theo độ sâu cây", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Độ sâu tối đa (max_depth)")
    ax1.set_ylabel("Macro F1")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5)

    gaps = [t - v for t, v in zip(tr_f1, va_f1)]
    bars = ax2.bar([str(d) for d in depths], [g * 100 for g in gaps], color=[TEAL if d == 4 else SLATE for d in depths])
    for b, g in zip(bars, gaps):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"+{g*100:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_title("(b) Chênh lệch Train − Validation F1 theo max_depth", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_xlabel("max_depth")
    ax2.set_ylabel("Mức chênh lệch (điểm %)")
    ax2.set_ylim(0, max(gaps) * 100 + 1.5)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return {"depths": depths, "train_f1": tr_f1, "val_f1": va_f1, "train_qwk": tr_qwk, "val_qwk": va_qwk, "gaps": gaps}


def plot_nominal_vs_ordinal_comparison(metrics_dict, out_path, title_suffix="Tập Kiểm tra Bệnh nhân–Năm 2023"):
    """4-panel strictly tabular (0% text) comparison: QWK, Clinical Cost, MAE, Undertriage."""
    labels_map = {
        "Nominal_LR": "Nominal\nLR",
        "Nominal_XGB_Base_Argmax": "Nominal XGB\nBase Argmax",
        "Nominal_XGBoost": "Nominal XGB\n(OOF F1)",
        "Ordinal_Cascade_T0": "Cascade T0\n(Không XN)",
        "Ordinal_Cascade_T1": "Cascade T1\n(Tuần tự)",
        "Cumulative_Ordinal_Cost": "Frank-Hall\nPAVA Cost",
    }
    keys = [k for k in labels_map if k in metrics_dict]
    names = [labels_map[k] for k in keys]
    colors = [SLATE, NAVY, AMBER, "#3B82F6", BLUE, TEAL][:len(keys)]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.2), dpi=160)
    specs = [
        (axes[0, 0], "quadratic_weighted_kappa", "(a) Quadratic Weighted Kappa — QWK (cao hơn là tốt)", (0.86, 0.925)),
        (axes[0, 1], "mean_clinical_cost", "(b) Chi phí lâm sàng giả định C_ij (thấp hơn là tốt)", None),
        (axes[1, 0], "ordinal_mae", "(c) Sai số tuyệt đối thứ bậc — Ordinal MAE (thấp hơn là tốt)", None),
        (axes[1, 1], "critical_undertriage_to_3_5", "(d) Số ca nguy kịch ESI 1–2 bị hạ xuống 3–5 (thấp hơn là tốt)", None),
    ]
    for ax, field, title, ylim in specs:
        vals = [metrics_dict[k][field] for k in keys]
        bars = ax.bar(names, vals, color=colors, edgecolor="#1E293B", linewidth=0.5)
        span = (ylim[1] - ylim[0]) if ylim else (max(vals) * 1.18 + 0.02)
        for b, v in zip(bars, vals):
            fmt = f"{int(v)}" if field.startswith("critical") else f"{v:.4f}"
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + span * 0.025, fmt, ha="center", fontsize=8.5, fontweight="bold")
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=NAVY)
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(0, max(vals) * 1.22 + (2 if field.startswith("critical") else 0.02))
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelsize=8.5)

    fig.suptitle(f"Đối chiếu Nhóm Mô hình Thuần bảng số (0% văn bản) — {title_suffix}", fontsize=12.5, fontweight="bold", color=NAVY, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_confusion_matrices_grid(metrics_dict, out_path, title="Ma trận nhầm lẫn nhóm thuần bảng số (Tập 2023 · 4.729 ca, 16 ID)"):
    """Plot side-by-side confusion matrices for 4 representative strictly tabular models."""
    order = [
        ("Nominal_XGBoost", "Nominal XGB (OOF F1)"),
        ("Ordinal_Cascade_T0", "Cascade T0 (Không XN)"),
        ("Ordinal_Cascade_T1", "Cascade T1 (Thuần số)"),
        ("Cumulative_Ordinal_Cost", "Frank-Hall PAVA (Cost)"),
    ]
    selected = [(k, lbl) for k, lbl in order if k in metrics_dict]
    fig, axes = plt.subplots(1, len(selected), figsize=(4.2 * len(selected), 4.0), dpi=160)
    if len(selected) == 1:
        axes = [axes]
    for ax, (key, lbl) in zip(axes, selected):
        cm = np.asarray(metrics_dict[key]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(lbl, fontsize=9.8, fontweight="bold", color=NAVY)
        ax.set_xticks(range(5))
        ax.set_xticklabels([f"{c}" for c in CLASSES])
        ax.set_yticks(range(5))
        ax.set_yticklabels([f"{c}" for c in CLASSES])
        ax.set_xlabel("ESI dự đoán")
        ax.set_ylabel("ESI thực tế")
        thresh = cm.max() * 0.5
        for i in range(5):
            for j in range(5):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "#1E293B", fontsize=8.5, fontweight="bold" if i == j else "normal")
    fig.suptitle(title, fontsize=12, fontweight="bold", color=NAVY, y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_ks_and_noise_stress(ks_results, noise_results, out_path):
    """2-panel figure: (Left) KS-test p-values ESI 4 vs 5; (Right) 5-seed noise robustness."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=160)

    feats = [r["feature"] for r in ks_results]
    pvals = [r["p_value"] for r in ks_results]
    y_pos = np.arange(len(feats))
    ax1.barh(y_pos, pvals, color=BLUE, alpha=0.85)
    ax1.axvline(0.05, color=RED, ls="--", lw=1.8, label="Ngưỡng ý nghĩa p = 0,05")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(feats, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Giá trị p (kiểm định KS giữa ESI 4 và ESI 5)")
    ax1.set_xlim(0, 1.08)
    for i, pv in enumerate(pvals):
        ax1.text(pv + 0.02, i, f"{pv:.2f}", va="center", fontsize=8)
    ax1.set_title("(a) Kiểm định KS trên 12 biến số: toàn bộ p > 0,05 (p_Holm = 1,00)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.legend(fontsize=8.5, loc="lower right")
    ax1.grid(axis="x", alpha=0.25)

    rates = np.array([r["noise_rate"] * 100 for r in noise_results])
    f1s = np.array([r["macro_f1"] for r in noise_results])
    f1_sd = np.array([r.get("macro_f1_std", 0.0) for r in noise_results])
    qwks = np.array([r["quadratic_weighted_kappa"] for r in noise_results])
    qwk_sd = np.array([r.get("qwk_std", 0.0) for r in noise_results])
    f1_5 = np.array([r["f1_esi_5"] for r in noise_results])
    f1_5_sd = np.array([r.get("f1_esi_5_std", 0.0) for r in noise_results])

    ax2.plot(rates, qwks, "s-", color=TEAL, lw=2.2, label="QWK (Thứ bậc · TB ± SD 5 seed)")
    ax2.fill_between(rates, qwks - qwk_sd, qwks + qwk_sd, color=TEAL, alpha=0.18)
    ax2.plot(rates, f1s, "o-", color=BLUE, lw=2.2, label="Macro F1 (5 lớp · TB ± SD 5 seed)")
    ax2.fill_between(rates, f1s - f1_sd, f1s + f1_sd, color=BLUE, alpha=0.18)
    ax2.plot(rates, f1_5, "^--", color=AMBER, lw=2.0, label="F1 riêng ESI 5 (TB ± SD 5 seed)")
    ax2.fill_between(rates, f1_5 - f1_5_sd, f1_5 + f1_5_sd, color=AMBER, alpha=0.18)

    for x, yq, yf, y5 in zip(rates, qwks, f1s, f1_5):
        ax2.text(x, yq + 0.014, f"{yq:.3f}", ha="center", fontsize=7.8, color=TEAL, fontweight="bold")
        ax2.text(x, yf - 0.028, f"{yf:.3f}", ha="center", fontsize=7.8, color=BLUE, fontweight="bold")
        ax2.text(x, y5 - 0.036, f"{y5:.3f}", ha="center", fontsize=7.8, color=AMBER)

    ax2.set_title("(b) Độ bền Tầng 4 khi thiếu/nhiễu lý do khám (0%–50%, 5 seed)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_xlabel("Tỷ lệ thiếu / nhiễu văn bản triệu chứng (%)")
    ax2.set_ylabel("Hiệu năng trên Tập Test 2023")
    ax2.set_ylim(0.50, 1.03)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.2, loc="lower left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
