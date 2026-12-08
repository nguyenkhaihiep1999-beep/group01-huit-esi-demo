"""Extended methodological audits: Nested 3x3 Group CV, Full Factorial T1 & Fair T0,
5 Simple Baselines, Spearman + VIF, PCA/LDA, K-Means, Isotonic Calibration, and 100 Cost Matrices."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import CLASSES, SEED, TARGET
from .data import make_features
from .decision import ValidationDecisionClassifier, tune_class_weights
from .metrics import (
    CLINICAL_COST_MATRIX,
    NAMED_COST_MATRICES,
    compute_ordinal_metrics,
    evaluate_predictions,
    expected_calibration_error,
    expected_cost_decision,
    holm_bonferroni,
    paired_cluster_bootstrap,
    random_monotone_cost_matrices,
)
from .models import FoldWeightedXGB, make_preprocessor
from .ordinal import (
    CANONICAL_XGB_PARAMS,
    CumulativeOrdinalClassifier,
    IsotonicCalibratedClassifier,
    SequentialOrdinalCascade,
    oof_cascade_stage_probs,
    oof_cumulative_probs,
    pava_monotone_increasing,
    tune_cascade_thresholds,
    tune_cost_power,
)
from .stage_features import make_enriched_features

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1B365D"
BLUE = "#167AC6"
TEAL = "#0E8A7D"
AMBER = "#D97706"
RED = "#C0392B"
SLATE = "#64748B"


def _canonical_nominal_xgb(weight_mode="none", random_state=SEED):
    return FoldWeightedXGB(
        n_estimators=CANONICAL_XGB_PARAMS["n_estimators"],
        max_depth=CANONICAL_XGB_PARAMS["max_depth"],
        learning_rate=CANONICAL_XGB_PARAMS["learning_rate"],
        min_child_weight=CANONICAL_XGB_PARAMS["min_child_weight"],
        subsample=CANONICAL_XGB_PARAMS["subsample"],
        colsample_bytree=CANONICAL_XGB_PARAMS["colsample_bytree"],
        reg_lambda=CANONICAL_XGB_PARAMS["reg_lambda"],
        reg_alpha=CANONICAL_XGB_PARAMS["reg_alpha"],
        gamma=CANONICAL_XGB_PARAMS["gamma"],
        weight_mode=weight_mode,
        n_jobs=4,
        random_state=random_state,
    )


def _oof_probs(pipe, X, y, folds):
    oof = np.zeros((len(y), len(CLASSES)), dtype=float)
    for tr_i, va_i in folds:
        m = clone(pipe).fit(X.iloc[tr_i], y[tr_i])
        oof[va_i] = m.predict_proba(X.iloc[va_i])
    return oof


def _tune_nominal_obj_j(y_true, probs):
    """Coordinate search for class multipliers optimizing J = 0.55*F1 + 0.35*QWK - 0.08*Cost."""
    y_true = np.asarray(y_true, dtype=int)
    vals = np.asarray(probs, dtype=float)
    weights = np.ones(5, dtype=float)
    grid = np.exp(np.linspace(np.log(0.5), np.log(2.0), 17))

    def score(w):
        pred = np.asarray(CLASSES)[np.argmax(vals * w, axis=1)]
        cm = np.bincount(5 * (y_true - 1) + (pred - 1), minlength=25).reshape(5, 5)
        denom = cm.sum(axis=0) + cm.sum(axis=1)
        f1 = float(np.mean(np.where(denom > 0, 2.0 * cm.diagonal() / np.maximum(denom, 1), 0.0)))
        om = compute_ordinal_metrics(y_true, pred)
        return 0.55 * f1 + 0.35 * om["quadratic_weighted_kappa"] - 0.08 * om["mean_clinical_cost"]

    best = score(weights)
    for _ in range(3):
        changed = False
        for c in range(5):
            best_w = weights[c]
            for mult in grid:
                trial = weights.copy()
                trial[c] = mult
                sc = score(trial)
                if sc > best + 1e-12:
                    best, best_w, changed = sc, mult, True
            weights[c] = best_w
        if not changed:
            break
    return weights


def run_nested_group_cv(train_df, seed=SEED):
    """3x3 Nested StratifiedGroupKFold CV auditing hyperparameter & OOF threshold selection bias."""
    X = make_features(train_df)
    y = train_df[TARGET].to_numpy(dtype=int)
    groups = train_df["patient_id"].to_numpy()
    outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)

    xgb_bal_f1s, xgb_bal_qwks, xgb_bal_costs = [], [], []
    xgb_unw_f1s, xgb_unw_qwks, xgb_unw_costs = [], [], []
    lr_f1s, lr_qwks, lr_costs = [], [], []
    chosen_lr_c, chosen_xgb_depth = [], []

    for fold_idx, (outer_tr, outer_te) in enumerate(outer.split(X, y, groups=groups)):
        X_tr, y_tr, g_tr = X.iloc[outer_tr], y[outer_tr], groups[outer_tr]
        X_te, y_te = X.iloc[outer_te], y[outer_te]
        inner_folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + fold_idx).split(X_tr, y_tr, groups=g_tr))

        # 1. LR inner selection over C in {0.1, 1.0, 10.0}
        best_c, best_lr_sc, best_lr_oof = 10.0, -1.0, None
        for c_val in (0.1, 1.0, 10.0):
            pipe = Pipeline([
                ("prep", make_preprocessor("LogisticRegression")),
                ("clf", LogisticRegression(C=c_val, max_iter=2000, random_state=seed)),
            ])
            oof = _oof_probs(pipe, X_tr, y_tr, inner_folds)
            w, _ = tune_class_weights(y_tr, oof, source="nested_inner_oof")
            pred_oof = np.asarray(CLASSES)[np.argmax(oof * w, axis=1)]
            sc = evaluate_predictions(y_tr, pred_oof, oof)["macro_f1"]
            if sc > best_lr_sc:
                best_lr_sc, best_c, best_lr_oof = sc, c_val, oof
        chosen_lr_c.append(best_c)
        w_lr, _ = tune_class_weights(y_tr, best_lr_oof, source="nested_inner_oof")
        lr_fit = Pipeline([
            ("prep", make_preprocessor("LogisticRegression")),
            ("clf", LogisticRegression(C=best_c, max_iter=2000, random_state=seed)),
        ]).fit(X_tr, y_tr)
        lr_probs = lr_fit.predict_proba(X_te)
        lr_pred = np.asarray(CLASSES)[np.argmax(lr_probs * w_lr, axis=1)]
        m_lr = evaluate_predictions(y_te, lr_pred, lr_probs)
        lr_f1s.append(m_lr["macro_f1"])
        lr_qwks.append(m_lr["quadratic_weighted_kappa"])
        lr_costs.append(m_lr["mean_clinical_cost"])

        # 2. XGB Balanced OOF inner selection over max_depth in {4, 5}
        best_d, best_x_sc, best_x_oof = 5, -1.0, None
        for depth in (4, 5):
            pipe = Pipeline([
                ("prep", make_preprocessor("XGBoost")),
                ("clf", FoldWeightedXGB(
                    n_estimators=220, max_depth=depth, learning_rate=0.05, min_child_weight=5,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, reg_alpha=0.1,
                    gamma=1.0, weight_mode="balanced", n_jobs=4, random_state=seed,
                )),
            ])
            oof = _oof_probs(pipe, X_tr, y_tr, inner_folds)
            w, _ = tune_class_weights(y_tr, oof, source="nested_inner_oof")
            pred_oof = np.asarray(CLASSES)[np.argmax(oof * w, axis=1)]
            sc = evaluate_predictions(y_tr, pred_oof, oof)["macro_f1"]
            if sc > best_x_sc:
                best_x_sc, best_d, best_x_oof = sc, depth, oof
        chosen_xgb_depth.append(best_d)
        w_xgb, _ = tune_class_weights(y_tr, best_x_oof, source="nested_inner_oof")
        xgb_bal = Pipeline([
            ("prep", make_preprocessor("XGBoost")),
            ("clf", FoldWeightedXGB(
                n_estimators=220, max_depth=best_d, learning_rate=0.05, min_child_weight=5,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, reg_alpha=0.1,
                gamma=1.0, weight_mode="balanced", n_jobs=4, random_state=seed,
            )),
        ]).fit(X_tr, y_tr)
        pb = xgb_bal.predict_proba(X_te)
        mb = evaluate_predictions(y_te, np.asarray(CLASSES)[np.argmax(pb * w_xgb, axis=1)], pb)
        xgb_bal_f1s.append(mb["macro_f1"])
        xgb_bal_qwks.append(mb["quadratic_weighted_kappa"])
        xgb_bal_costs.append(mb["mean_clinical_cost"])

        # 3. XGB Unweighted Argmax (canonical d=4, 220 trees)
        xgb_unw = Pipeline([
            ("prep", make_preprocessor("XGBoost")),
            ("clf", _canonical_nominal_xgb(weight_mode="none", random_state=seed)),
        ]).fit(X_tr, y_tr)
        pu = xgb_unw.predict_proba(X_te)
        mu = evaluate_predictions(y_te, xgb_unw.predict(X_te), pu)
        xgb_unw_f1s.append(mu["macro_f1"])
        xgb_unw_qwks.append(mu["quadratic_weighted_kappa"])
        xgb_unw_costs.append(mu["mean_clinical_cost"])

    def _ms(arr):
        a = np.asarray(arr, dtype=float)
        return {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1)), "folds": [float(x) for x in a]}

    return {
        "protocol": "nested_3x3_stratified_group_cv",
        "rows": int(len(train_df)),
        "patients": int(train_df["patient_id"].nunique()),
        "LogisticRegression_OOF": {
            "macro_f1": _ms(lr_f1s), "qwk": _ms(lr_qwks), "mean_clinical_cost": _ms(lr_costs),
            "selected_C_per_fold": chosen_lr_c,
        },
        "XGBoost_Balanced_OOF": {
            "macro_f1": _ms(xgb_bal_f1s), "qwk": _ms(xgb_bal_qwks), "mean_clinical_cost": _ms(xgb_bal_costs),
            "selected_depth_per_fold": chosen_xgb_depth,
        },
        "XGBoost_Unweighted_Argmax": {
            "macro_f1": _ms(xgb_unw_f1s), "qwk": _ms(xgb_unw_qwks), "mean_clinical_cost": _ms(xgb_unw_costs),
        },
    }


def _fit_cumulative_logit_pava(X_tr, y_tr, X_te):
    """Simple linear ordinal baseline: 4 binary L2 Logistic Regressions + PAVA projection."""
    prep = make_preprocessor("LogisticRegression")
    Xt = prep.fit_transform(X_tr)
    Xte = prep.transform(X_te)
    raw = []
    for k in (1, 2, 3, 4):
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(Xt, (y_tr <= k).astype(int))
        raw.append(clf.predict_proba(Xte)[:, 1])
    cum = pava_monotone_increasing(np.clip(np.column_stack(raw), 1e-7, 1.0 - 1e-7))
    p = np.column_stack([
        cum[:, 0],
        np.maximum(0.0, cum[:, 1] - cum[:, 0]),
        np.maximum(0.0, cum[:, 2] - cum[:, 1]),
        np.maximum(0.0, cum[:, 3] - cum[:, 2]),
        np.maximum(0.0, 1.0 - cum[:, 3]),
    ])
    p = np.clip(p, 1e-9, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def run_factorial_and_baselines(train_df, test_df, temp_models, folds, seed=SEED):
    """Full Factorial T1 + Fair T0 + 5 Simple Baselines + Paired Cluster Bootstrap (Holm)."""
    X_tr_base = make_features(train_df)
    X_te_base = make_features(test_df)
    X_tr_enr = make_enriched_features(train_df, include_complaint=False)
    X_te_enr = make_enriched_features(test_df, include_complaint=False)
    y_tr = train_df[TARGET].to_numpy(dtype=int)
    y_te = test_df[TARGET].to_numpy(dtype=int)
    pids_te = test_df["patient_id"].to_numpy()

    from .ordinal import _build_stage_preprocessor

    results = {}
    preds_store = {}
    probs_store = {}

    # A. Nominal XGBoost on 46 Base features (canonical d=4, 220 trees, unweighted)
    nom_base = Pipeline([("prep", make_preprocessor("XGBoost")), ("clf", _canonical_nominal_xgb("none", seed))])
    oof_nb = _oof_probs(nom_base, X_tr_base, y_tr, folds)
    nom_base.fit(X_tr_base, y_tr)
    p_nb = nom_base.predict_proba(X_te_base)

    w_nb_f1, _ = tune_class_weights(y_tr, oof_nb, source="train_oof_cv")
    w_nb_j = _tune_nominal_obj_j(y_tr, oof_nb)

    for key, pred in [
        ("Nominal_XGB_Base_Argmax", np.asarray(CLASSES)[np.argmax(p_nb, axis=1)]),
        ("Nominal_XGB_Base_OOF_F1", np.asarray(CLASSES)[np.argmax(p_nb * w_nb_f1, axis=1)]),
        ("Nominal_XGB_Base_Obj_J", np.asarray(CLASSES)[np.argmax(p_nb * w_nb_j, axis=1)]),
        ("Nominal_XGB_Base_Cost", expected_cost_decision(p_nb)),
    ]:
        results[key] = evaluate_predictions(y_te, pred, p_nb)
        preds_store[key] = pred
        probs_store[key] = p_nb

    # B. Nominal XGBoost on Enriched (46 + 15 proxy) features (canonical d=4, 220 trees)
    nom_enr = Pipeline([
        ("prep", _build_stage_preprocessor(2, "t1_with_labs")),
        ("clf", _canonical_nominal_xgb("none", seed)),
    ])
    oof_ne = _oof_probs(nom_enr, X_tr_enr, y_tr, folds)
    nom_enr.fit(X_tr_enr, y_tr)
    p_ne = nom_enr.predict_proba(X_te_enr)
    w_ne_j = _tune_nominal_obj_j(y_tr, oof_ne)

    for key, pred in [
        ("Nominal_XGB_Enriched_Argmax", np.asarray(CLASSES)[np.argmax(p_ne, axis=1)]),
        ("Nominal_XGB_Enriched_Obj_J", np.asarray(CLASSES)[np.argmax(p_ne * w_ne_j, axis=1)]),
        ("Nominal_XGB_Enriched_Cost", expected_cost_decision(p_ne)),
    ]:
        results[key] = evaluate_predictions(y_te, pred, p_ne)
        preds_store[key] = pred
        probs_store[key] = p_ne

    # C. Ordinal Cascade & Frank-Hall PAVA on Enriched (already fitted in temp_models)
    casc_t1 = temp_models["Ordinal_Cascade_T1"]
    p_c1 = casc_t1.predict_proba(X_te_enr)
    pred_c1_j = casc_t1.predict(X_te_enr)
    pred_c1_arg = np.asarray(CLASSES)[np.argmax(p_c1, axis=1)]
    results["Ordinal_Cascade_Enr_Argmax"] = evaluate_predictions(y_te, pred_c1_arg, p_c1)
    results["Ordinal_Cascade_Enr_Obj_J"] = evaluate_predictions(y_te, pred_c1_j, p_c1)
    preds_store["Ordinal_Cascade_Enr_Argmax"] = pred_c1_arg
    preds_store["Ordinal_Cascade_Enr_Obj_J"] = pred_c1_j
    probs_store["Ordinal_Cascade_Enr_Obj_J"] = p_c1

    cum_m = temp_models["Cumulative_Ordinal_Cost"]
    p_fh = cum_m.predict_proba(X_te_enr)
    pred_fh_cost = cum_m.predict(X_te_enr)
    pred_fh_arg = np.asarray(CLASSES)[np.argmax(p_fh, axis=1)]
    results["FrankHall_PAVA_Enr_Argmax"] = evaluate_predictions(y_te, pred_fh_arg, p_fh)
    results["FrankHall_PAVA_Enr_Cost"] = evaluate_predictions(y_te, pred_fh_cost, p_fh)
    preds_store["FrankHall_PAVA_Enr_Argmax"] = pred_fh_arg
    preds_store["FrankHall_PAVA_Enr_Cost"] = pred_fh_cost
    probs_store["FrankHall_PAVA_Enr_Cost"] = p_fh

    # D. Fair T0 comparison: Nominal XGB T0 on exact same t0_vitals_only features vs Cascade T0
    nom_t0 = Pipeline([
        ("prep", _build_stage_preprocessor(2, "t0_vitals_only")),
        ("clf", _canonical_nominal_xgb("none", seed)),
    ])
    oof_t0 = _oof_probs(nom_t0, X_tr_enr, y_tr, folds)
    nom_t0.fit(X_tr_enr, y_tr)
    p_nt0 = nom_t0.predict_proba(X_te_enr)
    w_t0_j = _tune_nominal_obj_j(y_tr, oof_t0)
    pred_nt0_j = np.asarray(CLASSES)[np.argmax(p_nt0 * w_t0_j, axis=1)]
    pred_nt0_cost = expected_cost_decision(p_nt0)
    results["Nominal_XGB_T0_Obj_J"] = evaluate_predictions(y_te, pred_nt0_j, p_nt0)
    results["Nominal_XGB_T0_Bayes_Cost"] = evaluate_predictions(y_te, pred_nt0_cost, p_nt0)
    preds_store["Nominal_XGB_T0_Obj_J"] = pred_nt0_j
    preds_store["Nominal_XGB_T0_Bayes_Cost"] = pred_nt0_cost

    casc_t0 = temp_models["Ordinal_Cascade_T0"]
    p_ct0 = casc_t0.predict_proba(X_te_enr)
    pred_ct0_j = casc_t0.predict(X_te_enr)
    pred_ct0_cost = expected_cost_decision(p_ct0)
    results["Ordinal_Cascade_T0_Obj_J"] = evaluate_predictions(y_te, pred_ct0_j, p_ct0)
    results["Ordinal_Cascade_T0_Bayes_Cost"] = evaluate_predictions(y_te, pred_ct0_cost, p_ct0)
    preds_store["Ordinal_Cascade_T0_Obj_J"] = pred_ct0_j
    preds_store["Ordinal_Cascade_T0_Bayes_Cost"] = pred_ct0_cost

    # E. Five Simple Interpretable Baselines
    baselines = {}
    for bname, cols in [
        ("Baseline_1_PainOnly_LR", ["pain_score"]),
        ("Baseline_2_NEWS2Only_LR", ["news2_proxy_score"]),
        ("Baseline_3_Pain_NEWS2_LR", ["pain_score", "news2_proxy_score"]),
    ]:
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ]).fit(X_tr_enr[cols], y_tr)
        pb = pipe.predict_proba(X_te_enr[cols])
        baselines[bname] = evaluate_predictions(y_te, pipe.predict(X_te_enr[cols]), pb)

    for depth in (3, 4):
        dt = Pipeline([
            ("prep", make_preprocessor("RandomForest")),
            ("clf", DecisionTreeClassifier(max_depth=depth, random_state=seed)),
        ]).fit(X_tr_base, y_tr)
        pdt = dt.predict_proba(X_te_base)
        baselines[f"Baseline_4_DecisionTree_d{depth}"] = evaluate_predictions(y_te, dt.predict(X_te_base), pdt)

    p_cl = _fit_cumulative_logit_pava(X_tr_base, y_tr, X_te_base)
    baselines["Baseline_5_CumulativeLogit_PAVA_Argmax"] = evaluate_predictions(
        y_te, np.asarray(CLASSES)[np.argmax(p_cl, axis=1)], p_cl
    )
    baselines["Baseline_5_CumulativeLogit_PAVA_Cost"] = evaluate_predictions(
        y_te, expected_cost_decision(p_cl), p_cl
    )

    # Paired Cluster Bootstrap vs Nominal_XGB_Base_Argmax (for T1) and vs Nominal_XGB_T0_Obj_J (for T0)
    t1_compare_keys = [
        "Nominal_XGB_Base_Cost", "Nominal_XGB_Enriched_Argmax", "Nominal_XGB_Enriched_Obj_J",
        "Nominal_XGB_Enriched_Cost", "Ordinal_Cascade_Enr_Argmax", "Ordinal_Cascade_Enr_Obj_J",
        "FrankHall_PAVA_Enr_Argmax", "FrankHall_PAVA_Enr_Cost",
    ]
    paired_t1 = {}
    p_qwk_list, p_cost_list = [], []
    for k in t1_compare_keys:
        res_b = paired_cluster_bootstrap(y_te, preds_store[k], preds_store["Nominal_XGB_Base_Argmax"], pids_te, n_boot=1000, seed=seed)
        paired_t1[k] = res_b
        p_qwk_list.append(res_b["qwk"]["p_value"])
        p_cost_list.append(res_b["mean_clinical_cost"]["p_value"])
    for k, pq, pc in zip(t1_compare_keys, holm_bonferroni(p_qwk_list), holm_bonferroni(p_cost_list)):
        paired_t1[k]["qwk"]["p_holm"] = pq
        paired_t1[k]["mean_clinical_cost"]["p_holm"] = pc

    t0_compare_keys = ["Nominal_XGB_T0_Bayes_Cost", "Ordinal_Cascade_T0_Obj_J", "Ordinal_Cascade_T0_Bayes_Cost"]
    paired_t0 = {}
    p_q0, p_c0 = [], []
    for k in t0_compare_keys:
        res_b = paired_cluster_bootstrap(y_te, preds_store[k], preds_store["Nominal_XGB_T0_Obj_J"], pids_te, n_boot=1000, seed=seed)
        paired_t0[k] = res_b
        p_q0.append(res_b["qwk"]["p_value"])
        p_c0.append(res_b["mean_clinical_cost"]["p_value"])
    for k, pq, pc in zip(t0_compare_keys, holm_bonferroni(p_q0), holm_bonferroni(p_c0)):
        paired_t0[k]["qwk"]["p_holm"] = pq
        paired_t0[k]["mean_clinical_cost"]["p_holm"] = pc

    return {
        "factorial_metrics": results,
        "simple_baselines": baselines,
        "paired_bootstrap_vs_base_argmax": paired_t1,
        "paired_bootstrap_t0": paired_t0,
        "extra_fitted": {"nom_base": nom_base, "nom_enr": nom_enr, "oof_ne": oof_ne},
        "probs_store": probs_store,
    }


def run_dimred_cluster_calibration(train_df, test_df, temp_models, factorial_out, folds, fig_dir, seed=SEED):
    """Spearman 14x14 + VIF + PCA (95%) + LDA (4D) + K-Means on PCA + Isotonic OOF Calibration."""
    X_tr_base = make_features(train_df)
    X_te_base = make_features(test_df)
    X_tr_enr = make_enriched_features(train_df, include_complaint=False)
    X_te_enr = make_enriched_features(test_df, include_complaint=False)
    y_tr = train_df[TARGET].to_numpy(dtype=int)
    y_te = test_df[TARGET].to_numpy(dtype=int)
    pids_te = test_df["patient_id"].to_numpy()

    # 1. Spearman correlation (13 core clinical vars + ESI = 14x14)
    spearman_cols = [
        "pain_score", "danger_vital_count", "spo2", "heart_rate", "temperature",
        "systolic_bp", "diastolic_bp", "respiratory_rate", "mean_arterial_pressure",
        "shock_index", "troponin", "bnp", "lactate",
    ]
    sp_frame = pd.DataFrame({"esi_level": y_tr})
    for c in spearman_cols:
        sp_frame[c] = X_tr_base[c].to_numpy(dtype=float)
    corr_mat = sp_frame.corr(method="spearman")
    spearman_with_esi = {c: float(corr_mat.loc["esi_level", c]) for c in spearman_cols}

    # 2. VIF on key hemodynamic & vital features
    vif_cols = [
        "systolic_bp", "diastolic_bp", "mean_arterial_pressure", "pulse_pressure",
        "heart_rate", "shock_index", "respiratory_rate", "temperature", "spo2",
        "pain_score", "danger_vital_count",
    ]
    X_vif = SimpleImputer(strategy="median").fit_transform(X_tr_base[vif_cols])
    X_vif = StandardScaler().fit_transform(X_vif)
    vif_scores = {}
    for idx, col in enumerate(vif_cols):
        other = np.delete(X_vif, idx, axis=1)
        y_col = X_vif[:, idx]
        beta, _, _, _ = np.linalg.lstsq(other, y_col, rcond=None)
        pred_col = other @ beta
        ss_res = float(np.sum((y_col - pred_col) ** 2))
        ss_tot = float(np.sum((y_col - np.mean(y_col)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        vif_scores[col] = float(1.0 / max(1.0 - r2, 1e-6))

    # 3. PCA (95% variance) & LDA (4D) classification comparison
    prep_dense = make_preprocessor("LogisticRegression")
    Xt_dense = prep_dense.fit_transform(X_tr_base)
    Xte_dense = prep_dense.transform(X_te_base)

    pca = PCA(n_components=0.95, random_state=seed)
    Xt_pca = pca.fit_transform(Xt_dense)
    Xte_pca = pca.transform(Xte_dense)

    lda = LinearDiscriminantAnalysis(n_components=4)
    Xt_lda = lda.fit_transform(Xt_dense, y_tr)
    Xte_lda = lda.transform(Xte_dense)

    # Adjacent class centroid distances in 4D LDA space
    centroids = {c: np.mean(Xte_lda[y_te == c], axis=0) for c in CLASSES}
    lda_adj_distances = {
        f"{c}_{c+1}": float(np.linalg.norm(centroids[c] - centroids[c + 1]))
        for c in (1, 2, 3, 4)
    }

    dimred_metrics = {}
    for space_name, Z_tr, Z_te in [
        ("Full_46D", Xt_dense, Xte_dense),
        (f"PCA_{Xt_pca.shape[1]}D", Xt_pca, Xte_pca),
        ("LDA_4D", Xt_lda, Xte_lda),
    ]:
        lr = LogisticRegression(C=10.0, max_iter=2000, random_state=seed).fit(Z_tr, y_tr)
        dimred_metrics[f"LR_{space_name}"] = evaluate_predictions(y_te, lr.predict(Z_te), lr.predict_proba(Z_te))

        xgb = _canonical_nominal_xgb("none", seed).fit(Z_tr, y_tr)
        dimred_metrics[f"XGB_Argmax_{space_name}"] = evaluate_predictions(y_te, xgb.predict(Z_te), xgb.predict_proba(Z_te))

    # 4. Unsupervised K-Means on PCA space (all test rows k=2..5 + ESI 4-5 subset k=2)
    kmeans_results = {}
    for k in (2, 3, 4, 5):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xt_pca)
        labels = km.predict(Xte_pca)
        kmeans_results[f"all_k{k}"] = {
            "k": k,
            "silhouette": float(silhouette_score(Xte_pca, labels)),
            "ari": float(adjusted_rand_score(y_te, labels)),
            "nmi": float(normalized_mutual_info_score(y_te, labels)),
        }
    mask_45_tr = np.isin(y_tr, [4, 5])
    mask_45_te = np.isin(y_te, [4, 5])
    km45 = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(Xt_pca[mask_45_tr])
    lab45 = km45.predict(Xte_pca[mask_45_te])
    kmeans_results["esi45_k2"] = {
        "k": 2,
        "rows": int(np.sum(mask_45_te)),
        "silhouette": float(silhouette_score(Xte_pca[mask_45_te], lab45)),
        "ari": float(adjusted_rand_score(y_te[mask_45_te], lab45)),
        "nmi": float(normalized_mutual_info_score(y_te[mask_45_te], lab45)),
    }

    # 5. Probability Calibration Audit (Isotonic OOF on Frank-Hall PAVA & Nominal Enriched)
    cum_m = temp_models["Cumulative_Ordinal_Cost"]
    cum_tmpl = CumulativeOrdinalClassifier(
        feature_mode="t1_with_labs", decision_mode="expected_cost",
        cost_power=cum_m.cost_power, random_state=seed,
    )
    oof_cum = oof_cumulative_probs(cum_tmpl, X_tr_enr, y_tr, folds)
    cal_fh = IsotonicCalibratedClassifier.fit_from_oof(
        cum_m, oof_cum, y_tr, decision_mode="expected_cost", cost_power=cum_m.cost_power
    )
    p_fh_raw = cum_m.predict_proba(X_te_enr)
    p_fh_iso = cal_fh.predict_proba(X_te_enr)
    pred_fh_raw = cum_m.predict(X_te_enr)
    pred_fh_iso = cal_fh.predict(X_te_enr)

    nom_enr = factorial_out["extra_fitted"]["nom_enr"]
    cal_ne = IsotonicCalibratedClassifier.fit_from_oof(
        nom_enr, factorial_out["extra_fitted"]["oof_ne"], y_tr, decision_mode="expected_cost", cost_power=1.0
    )
    p_ne_raw = nom_enr.predict_proba(X_te_enr)
    p_ne_iso = cal_ne.predict_proba(X_te_enr)

    p_nb_raw = factorial_out["probs_store"]["Nominal_XGB_Base_Argmax"]
    p_c1_raw = temp_models["Ordinal_Cascade_T1"].predict_proba(X_te_enr)

    paired_iso_fh = paired_cluster_bootstrap(y_te, pred_fh_iso, pred_fh_raw, pids_te, n_boot=1000, seed=seed)

    calibration_summary = {
        "Nominal_XGB_Base": evaluate_predictions(y_te, np.asarray(CLASSES)[np.argmax(p_nb_raw, axis=1)], p_nb_raw),
        "Nominal_XGB_Enriched_RawCost": evaluate_predictions(y_te, expected_cost_decision(p_ne_raw), p_ne_raw),
        "Nominal_XGB_Enriched_IsoCost": evaluate_predictions(y_te, cal_ne.predict(X_te_enr), p_ne_iso),
        "Ordinal_Cascade_T1_Raw": evaluate_predictions(y_te, temp_models["Ordinal_Cascade_T1"].predict(X_te_enr), p_c1_raw),
        "FrankHall_PAVA_RawCost": evaluate_predictions(y_te, pred_fh_raw, p_fh_raw),
        "FrankHall_PAVA_IsoCost": evaluate_predictions(y_te, pred_fh_iso, p_fh_iso),
        "paired_bootstrap_fh_iso_vs_raw": paired_iso_fh,
    }

    # Plot Figure 07: LDA 2D projection + Reliability Diagram
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    _plot_lda_and_calibration(
        Xte_lda, y_te,
        {
            "Nominal XGB Base": p_nb_raw,
            "Frank-Hall PAVA gốc": p_fh_raw,
            "Frank-Hall + Isotonic OOF": p_fh_iso,
            "Ordinal Cascade T1": p_c1_raw,
        },
        fig_dir / "07_lda_and_calibration.png",
    )

    # Plot Figure 08: Spearman 14x14 heatmap + K-Means on PCA
    _plot_spearman_and_kmeans(corr_mat, kmeans_results, fig_dir / "08_spearman_and_kmeans_pca.png")

    return {
        "spearman_with_esi": spearman_with_esi,
        "vif_scores": vif_scores,
        "pca_n_components_95pct": int(Xt_pca.shape[1]),
        "pca_explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
        "lda_explained_variance_ratio": [float(v) for v in lda.explained_variance_ratio_],
        "lda_adjacent_centroid_distances": lda_adj_distances,
        "dimred_classification": dimred_metrics,
        "kmeans_on_pca": kmeans_results,
        "calibration": calibration_summary,
    }


def _plot_lda_and_calibration(Xte_lda, y_te, probs_map, out_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160)
    rng = np.random.RandomState(SEED)
    palette = {1: "#DC2626", 2: "#EA580C", 3: "#2563EB", 4: "#0D9488", 5: "#7C3AED"}
    for c in CLASSES:
        idx = np.where(y_te == c)[0]
        if len(idx) > 250:
            idx = rng.choice(idx, size=250, replace=False)
        ax1.scatter(Xte_lda[idx, 0], Xte_lda[idx, 1], s=14, alpha=0.62, color=palette[c], label=f"ESI {c}")
    ax1.set_title("(a) Chiếu giảm chiều có giám sát LDA (LD1 vs LD2 — Tập 2023)", fontsize=10.2, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Thành phần phân biệt tuyến tính 1 (LD1)")
    ax1.set_ylabel("Thành phần phân biệt tuyến tính 2 (LD2)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, markerscale=1.4)

    ax2.plot([0.35, 1.0], [0.35, 1.0], "--", color=SLATE, lw=1.5, label="Hiệu chỉnh lý tưởng (y = x)")
    styles = [
        ("Nominal XGB Base", AMBER, "o-"),
        ("Frank-Hall PAVA gốc", BLUE, "s-"),
        ("Frank-Hall + Isotonic OOF", TEAL, "^--"),
        ("Ordinal Cascade T1", RED, "d:"),
    ]
    for name, col, fmt in styles:
        ece, bins = expected_calibration_error(y_te, probs_map[name], n_bins=10)
        xs = [b["confidence"] for b in bins if b["count"] >= 15]
        ys = [b["accuracy"] for b in bins if b["count"] >= 15]
        ax2.plot(xs, ys, fmt, color=col, lw=2.0, ms=5.5, label=f"{name} (ECE={ece:.4f})")
    ax2.set_title("(b) Biểu đồ độ tin cậy xác suất (Reliability Diagram — Tập 2023)", fontsize=10.2, fontweight="bold", color=NAVY)
    ax2.set_xlabel("Xác suất dự đoán trung bình theo khoảng (Mean Confidence)")
    ax2.set_ylabel("Tần suất chính xác thực nghiệm (Empirical Accuracy)")
    ax2.set_xlim(0.35, 1.02)
    ax2.set_ylim(0.35, 1.02)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.2, loc="lower right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_spearman_and_kmeans(corr_mat, kmeans_results, out_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=160, gridspec_kw={"width_ratios": [1.25, 1.0]})
    short = {
        "esi_level": "ESI", "pain_score": "Pain", "danger_vital_count": "DangerV",
        "spo2": "SpO2", "heart_rate": "HR", "temperature": "Temp",
        "systolic_bp": "SBP", "diastolic_bp": "DBP", "respiratory_rate": "RR",
        "mean_arterial_pressure": "MAP", "shock_index": "ShockIdx",
        "troponin": "Trop", "bnp": "BNP", "lactate": "Lactate",
    }
    labels = [short.get(c, c) for c in corr_mat.columns]
    vals = corr_mat.to_numpy(dtype=float)
    im = ax1.imshow(vals, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i == j or i == 0 or j == 0 or abs(vals[i, j]) >= 0.45:
                ax1.text(
                    j, i, f"{vals[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(vals[i, j]) > 0.55 else "#1E293B",
                )
    plt.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    ax1.set_title("(a) Bản đồ nhiệt tương quan hạng Spearman (14 biến trọng tâm & ESI)", fontsize=9.8, fontweight="bold", color=NAVY)

    groups = ["all_k2", "all_k3", "all_k4", "all_k5", "esi45_k2"]
    xlabels = ["Toàn tập\nk=2", "Toàn tập\nk=3", "Toàn tập\nk=4", "Toàn tập\nk=5", "ESI 4–5\nk=2"]
    x = np.arange(len(groups))
    w = 0.25
    sils = [kmeans_results[g]["silhouette"] for g in groups]
    aris = [kmeans_results[g]["ari"] for g in groups]
    nmis = [kmeans_results[g]["nmi"] for g in groups]
    b1 = ax2.bar(x - w, sils, width=w, color=SLATE, label="Silhouette (Nội cụm)")
    b2 = ax2.bar(x, aris, width=w, color=BLUE, label="ARI (Khớp nhãn ESI)")
    b3 = ax2.bar(x + w, nmis, width=w, color=TEAL, label="NMI (Thông tin chung)")
    for bars in (b1, b2, b3):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.5)
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel("Giá trị chỉ số phân cụm (0–1)")
    ax2.set_title("(b) Phân cụm K-Means trên không gian PCA (Tập 2023)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.2)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_cost_matrix_sensitivity(y_true, model_preds, model_probs, n_random=100, seed=SEED):
    """Evaluate sensitivity across 3 named cost matrices and 100 random monotone asymmetric matrices."""
    y_true = np.asarray(y_true, dtype=int)
    named_out = {}
    for mname, cm in NAMED_COST_MATRICES.items():
        named_out[mname] = {
            k: compute_ordinal_metrics(y_true, pred, cost_matrix=cm)["mean_clinical_cost"]
            for k, pred in model_preds.items()
        }

    rand_mats = random_monotone_cost_matrices(n=n_random, seed=seed)
    fixed_costs = {k: [] for k in model_preds}
    reopt_costs = {k: [] for k in model_probs}
    reopt_wins = {k: 0 for k in model_probs}

    for cm in rand_mats:
        for k, pred in model_preds.items():
            fixed_costs[k].append(compute_ordinal_metrics(y_true, pred, cost_matrix=cm)["mean_clinical_cost"])
        step_reopt = {}
        for k, prob in model_probs.items():
            pred_opt = expected_cost_decision(prob, cost_matrix=cm)
            cval = compute_ordinal_metrics(y_true, pred_opt, cost_matrix=cm)["mean_clinical_cost"]
            reopt_costs[k].append(cval)
            step_reopt[k] = cval
        best_k = min(step_reopt, key=lambda name: step_reopt[name])
        reopt_wins[best_k] += 1

    fh_beats_base_fixed = int(np.sum(
        np.asarray(fixed_costs["FrankHall_PAVA"]) < np.asarray(fixed_costs["Nominal_XGB_Base_Argmax"])
    ))

    return {
        "named_cost_matrices": named_out,
        "random_100_fixed_predictions": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
            for k, v in fixed_costs.items()
        },
        "frank_hall_beats_base_argmax_fixed_count": fh_beats_base_fixed,
        "random_100_bayes_reoptimized": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "rank1_wins": int(reopt_wins[k])}
            for k, v in reopt_costs.items()
        },
    }
