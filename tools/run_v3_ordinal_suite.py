"""Run the complete synchronized v3.0 / v2.5.0 Ordinal, Full-Factorial, Nested CV,
PCA/LDA/K-Means, Calibration & Patient-Year 2023 Holdout Suite.

Outputs:
  - data/processed_v2/ (patient-year 2020-2022 train/val + unseen 2023 test)
  - outputs/v3_ordinal/summary_v3.json (all verified metrics & statistical audits)
  - outputs/v3_ordinal/figures/*.png (8 publication-quality diagnostic & audit charts)
  - demo/artifacts/ (8 SHA-256 verified models trained strictly on 2020-2022, 0 orphans)
"""

from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fedmml_triage.advanced_studies import (
    run_cost_matrix_sensitivity,
    run_dimred_cluster_calibration,
    run_factorial_and_baselines,
    run_nested_group_cv,
)
from fedmml_triage.config import CATEGORICAL, CLASSES, CONTINUOUS, PROCESSED, SEED, SOURCE, TARGET, VITALS
from fedmml_triage.data import make_features
from fedmml_triage.decision import FrozenSoftVoting, ValidationDecisionClassifier, tune_class_weights
from fedmml_triage.io import sha256, write_json
from fedmml_triage.metrics import CLINICAL_COST_MATRIX, evaluate_predictions, patient_cluster_ci
from fedmml_triage.models import FoldWeightedXGB, make_preprocessor
from fedmml_triage.ordinal import (
    CANONICAL_XGB_PARAMS,
    CumulativeOrdinalClassifier,
    SequentialOrdinalCascade,
    oof_cascade_stage_probs,
    oof_cumulative_probs,
    tune_cascade_thresholds,
    tune_cost_power,
)
from fedmml_triage.stage_features import make_enriched_features
from fedmml_triage.temporal_audit import (
    prepare_temporal_independent_splits,
    run_complaint_noise_stress_test,
    run_ks_test_esi4_vs_5,
    run_loco_complaint_audit,
    run_multivariate_esi4_vs_5_audit,
)
from fedmml_triage.training_curves import (
    compute_and_plot_learning_curves,
    compute_and_plot_regularization_curve,
    compute_nominal_xgb_history,
    plot_confusion_matrices_grid,
    plot_ks_and_noise_stress,
    plot_nominal_vs_ordinal_comparison,
    plot_training_loss_curves,
)


def _group_folds(df, n_splits=3):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return list(splitter.split(df, df[TARGET], groups=df["patient_id"]))


def _oof_probs(pipe, X, y, folds):
    oof = np.zeros((len(y), len(CLASSES)), dtype=float)
    for tr_i, va_i in folds:
        m = clone(pipe).fit(X.iloc[tr_i], y[tr_i])
        oof[va_i] = m.predict_proba(X.iloc[va_i])
    return oof


def fit_benchmark_suite(train_df, val_df, test_df, suite_name="original", record_histories=False, compute_cluster_cis=False):
    """Train all Nominal & Ordinal models strictly on train_df (with OOF CV), evaluate on val & test."""
    print(f"\n================ SUITE: {suite_name.upper()} ================", flush=True)
    print(f"Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}", flush=True)
    folds = _group_folds(train_df, n_splits=3)

    X_tr_base = make_features(train_df)
    X_va_base = make_features(val_df)
    X_te_base = make_features(test_df)

    X_tr_enr = make_enriched_features(train_df, include_complaint=False)
    X_va_enr = make_enriched_features(val_df, include_complaint=False)
    X_te_enr = make_enriched_features(test_df, include_complaint=False)

    X_tr_clin = make_enriched_features(train_df, include_complaint=True)
    X_va_clin = make_enriched_features(val_df, include_complaint=True)
    X_te_clin = make_enriched_features(test_df, include_complaint=True)

    y_tr = train_df[TARGET].to_numpy(dtype=int)
    y_va = val_df[TARGET].to_numpy(dtype=int)
    y_te = test_df[TARGET].to_numpy(dtype=int)
    pids_te = test_df["patient_id"].to_numpy()

    fitted_models = {}
    val_metrics = {}
    test_metrics = {}
    train_metrics = {}
    cluster_cis = {}
    extra_meta = {"folds": folds}

    # 1. Nominal Logistic Regression (OOF threshold tuned)
    print("[1/7] Training Nominal LogisticRegression...", flush=True)
    lr_pipe = Pipeline([
        ("preprocessor", make_preprocessor("LogisticRegression")),
        ("classifier", LogisticRegression(C=10.0, solver="lbfgs", max_iter=2000, random_state=SEED)),
    ])
    lr_oof = _oof_probs(lr_pipe, X_tr_base, y_tr, folds)
    lr_w, _ = tune_class_weights(y_tr, lr_oof, source="train_oof_cv")
    lr_pipe.fit(X_tr_base, y_tr)
    lr_pipe.steps[-1] = ("classifier", ValidationDecisionClassifier(lr_pipe.named_steps["classifier"], tuple(lr_w)))
    fitted_models["Nominal_LR"] = lr_pipe

    # 2. Nominal Random Forest (OOF threshold tuned)
    print("[2/7] Training Nominal RandomForest...", flush=True)
    rf_pipe = Pipeline([
        ("preprocessor", make_preprocessor("RandomForest")),
        ("classifier", RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_leaf=10, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=4, random_state=SEED,
        )),
    ])
    rf_oof = _oof_probs(rf_pipe, X_tr_base, y_tr, folds)
    rf_w, _ = tune_class_weights(y_tr, rf_oof, source="train_oof_cv")
    rf_pipe.fit(X_tr_base, y_tr)
    rf_pipe.steps[-1] = ("classifier", ValidationDecisionClassifier(rf_pipe.named_steps["classifier"], tuple(rf_w)))
    fitted_models["Nominal_RF"] = rf_pipe

    # 3. Nominal XGBoost (OOF threshold tuned)
    print("[3/7] Training Nominal XGBoost...", flush=True)
    xgb_pipe = Pipeline([
        ("preprocessor", make_preprocessor("XGBoost")),
        ("classifier", FoldWeightedXGB(
            n_estimators=250, max_depth=5, learning_rate=0.05, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, reg_alpha=0.1,
            gamma=1.0, weight_mode="balanced", n_jobs=4, random_state=SEED,
        )),
    ])
    xgb_oof = _oof_probs(xgb_pipe, X_tr_base, y_tr, folds)
    xgb_w, _ = tune_class_weights(y_tr, xgb_oof, source="train_oof_cv")
    xgb_pipe.fit(X_tr_base, y_tr)
    xgb_pipe.steps[-1] = ("classifier", ValidationDecisionClassifier(xgb_pipe.named_steps["classifier"], tuple(xgb_w)))
    fitted_models["Nominal_XGBoost"] = xgb_pipe

    # 3b. Nominal SoftVoting (OOF rf_weight search over {0.25, 0.50, 0.75})
    best_sv = None
    for rf_w_cand in (0.25, 0.50, 0.75):
        cand_oof = rf_w_cand * rf_oof + (1.0 - rf_w_cand) * xgb_oof
        cw, _ = tune_class_weights(y_tr, cand_oof, source="train_oof_cv")
        sc = evaluate_predictions(y_tr, np.asarray(CLASSES)[np.argmax(cand_oof * cw, axis=1)], cand_oof)["macro_f1"]
        if best_sv is None or sc > best_sv[0]:
            best_sv = (sc, rf_w_cand, cw)
    sv_model = FrozenSoftVoting(rf_pipe, xgb_pipe, rf_weight=best_sv[1], class_weights=tuple(best_sv[2]))
    fitted_models["Nominal_SoftVoting"] = sv_model
    extra_meta["SoftVoting_rf_weight"] = best_sv[1]

    n_trees = CANONICAL_XGB_PARAMS["n_estimators"]
    depth = CANONICAL_XGB_PARAMS["max_depth"]

    # 4. Sequential Ordinal Cascade T0 (Admission Vitals ONLY — zero lab leakage)
    print("[4/7] Training SequentialOrdinalCascade T0 (Admission Vitals Only)...", flush=True)
    t0_tmpl = SequentialOrdinalCascade(feature_mode="t0_vitals_only", n_estimators=n_trees, max_depth=depth, random_state=SEED)
    t0_oof_stages = oof_cascade_stage_probs(t0_tmpl, X_tr_enr, y_tr, folds)
    t0_taus, _ = tune_cascade_thresholds(y_tr, t0_oof_stages, objective="ordinal_balanced")
    t0_model = SequentialOrdinalCascade(
        feature_mode="t0_vitals_only", thresholds=tuple(t0_taus), n_estimators=n_trees, max_depth=depth, random_state=SEED
    ).fit(X_tr_enr, y_tr)
    fitted_models["Ordinal_Cascade_T0"] = t0_model
    extra_meta["Ordinal_Cascade_T0_thresholds"] = t0_taus

    # 5. Sequential Ordinal Cascade T1 (Post-Lab Vitals + Labs, ZERO text)
    print("[5/7] Training SequentialOrdinalCascade T1 (Post-Lab Numeric Only)...", flush=True)
    t1_tmpl = SequentialOrdinalCascade(feature_mode="t1_with_labs", n_estimators=n_trees, max_depth=depth, random_state=SEED)
    t1_oof_stages = oof_cascade_stage_probs(t1_tmpl, X_tr_enr, y_tr, folds)
    t1_taus, _ = tune_cascade_thresholds(y_tr, t1_oof_stages, objective="ordinal_balanced")
    if record_histories:
        # Separate diagnostic run on the 220-tree budget with early_stopping_rounds=25 (never alters production model!)
        t1_hist_model = SequentialOrdinalCascade(
            feature_mode="t1_with_labs", thresholds=tuple(t1_taus),
            n_estimators=n_trees, max_depth=depth, early_stopping_rounds=25, random_state=SEED,
        ).fit(X_tr_enr, y_tr, eval_set=(X_va_enr, y_va))
        extra_meta["cascade_t1_history"] = t1_hist_model.training_history_
    t1_model = SequentialOrdinalCascade(
        feature_mode="t1_with_labs", thresholds=tuple(t1_taus), n_estimators=n_trees, max_depth=depth, random_state=SEED
    ).fit(X_tr_enr, y_tr)
    fitted_models["Ordinal_Cascade_T1"] = t1_model
    extra_meta["Ordinal_Cascade_T1_thresholds"] = t1_taus

    # 6. Frank-Hall Cumulative Ordinal (PAVA) + OOF-tuned cost_power
    print("[6/7] Training CumulativeOrdinalClassifier (Frank-Hall PAVA + OOF Cost Power)...", flush=True)
    cum_tmpl = CumulativeOrdinalClassifier(
        feature_mode="t1_with_labs", decision_mode="expected_cost", cost_power=1.0,
        n_estimators=n_trees, max_depth=depth, random_state=SEED,
    )
    cum_oof = oof_cumulative_probs(cum_tmpl, X_tr_enr, y_tr, folds)
    best_gamma, gamma_search = tune_cost_power(y_tr, cum_oof, grid=(0.50, 0.75, 0.85, 1.00))
    cum_model = CumulativeOrdinalClassifier(
        feature_mode="t1_with_labs", decision_mode="expected_cost", cost_power=best_gamma,
        n_estimators=n_trees, max_depth=depth, random_state=SEED,
    ).fit(X_tr_enr, y_tr)
    fitted_models["Cumulative_Ordinal_Cost"] = cum_model
    extra_meta["Cumulative_Ordinal_cost_power"] = best_gamma
    extra_meta["Cumulative_Ordinal_cost_power_search"] = gamma_search

    # 7. Clinical Sequential Cascade Hybrid (Upper-bound Stage-4 intake complaint TF-IDF)
    print("[7/7] Training Clinical Sequential Cascade Hybrid (Upper-bound Stage-4 Complaint)...", flush=True)
    clin_tmpl = SequentialOrdinalCascade(feature_mode="clinical_stage4_t1", n_estimators=n_trees, max_depth=depth, random_state=SEED)
    clin_oof_stages = oof_cascade_stage_probs(clin_tmpl, X_tr_clin, y_tr, folds)
    clin_taus, _ = tune_cascade_thresholds(y_tr, clin_oof_stages, objective="ordinal_balanced")
    if record_histories:
        clin_hist = SequentialOrdinalCascade(
            feature_mode="clinical_stage4_t1", thresholds=tuple(clin_taus),
            n_estimators=n_trees, max_depth=depth, early_stopping_rounds=25, random_state=SEED,
        ).fit(X_tr_clin, y_tr, eval_set=(X_va_clin, y_va))
        extra_meta["cascade_t1_history"]["stage4_clinical"] = clin_hist.training_history_[4]
    clin_model = SequentialOrdinalCascade(
        feature_mode="clinical_stage4_t1", thresholds=tuple(clin_taus), n_estimators=n_trees, max_depth=depth, random_state=SEED
    ).fit(X_tr_clin, y_tr)
    fitted_models["Clinical_Cascade_Hybrid"] = clin_model
    extra_meta["Clinical_Cascade_Hybrid_thresholds"] = clin_taus

    for name, mdl in fitted_models.items():
        if name.startswith("Nominal_"):
            Xtr, Xva, Xte = X_tr_base, X_va_base, X_te_base
        elif name == "Clinical_Cascade_Hybrid":
            Xtr, Xva, Xte = X_tr_clin, X_va_clin, X_te_clin
        else:
            Xtr, Xva, Xte = X_tr_enr, X_va_enr, X_te_enr

        train_metrics[name] = evaluate_predictions(y_tr, mdl.predict(Xtr), mdl.predict_proba(Xtr))
        val_metrics[name] = evaluate_predictions(y_va, mdl.predict(Xva), mdl.predict_proba(Xva))
        te_pred = mdl.predict(Xte)
        te_prob = mdl.predict_proba(Xte)
        test_metrics[name] = evaluate_predictions(y_te, te_pred, te_prob)
        if compute_cluster_cis:
            cluster_cis[name] = patient_cluster_ci(y_te, te_pred, pids_te, n_boot=1000, seed=SEED)
        tm = test_metrics[name]
        print(
            f"  {name:26s} | 4T_F1={tm['four_tier_macro_f1']:.4f} | 5T_F1={tm['macro_f1']:.4f} | "
            f"QWK={tm['quadratic_weighted_kappa']:.4f} | Cost={tm['mean_clinical_cost']:.4f} | "
            f"ESI1_R={tm['recall_esi_1']*100:.1f}% | 1-2->3-5={tm['critical_undertriage_to_3_5']}",
            flush=True,
        )

    extra_meta["cluster_cis"] = cluster_cis
    return fitted_models, train_metrics, val_metrics, test_metrics, extra_meta


def compute_review_margin(model, X_val, y_val, target_coverage=0.80):
    """Compute validation-derived minimum top-2 score margin for review flagging."""
    probs = model.predict_proba(X_val)
    part = np.sort(probs, axis=1)
    margins = part[:, -1] - part[:, -2]
    q = float(np.quantile(margins, max(0.0, 1.0 - target_coverage)))
    thr = round(min(max(q, 0.05), 0.35), 2)
    cov = float(np.mean(margins >= thr))
    sev_cov = float(np.mean(margins[y_val <= 2] >= thr))
    return {
        "minimum_margin": thr,
        "coverage": cov,
        "severe_coverage": sev_cov,
        "selection_split": "validation_2020_2022",
    }


def package_demo_artifacts(
    temp_models,
    temp_val_m,
    temp_test_m,
    orig_test_m,
    temp_train_df,
    temp_val_df,
    v3_summary_path,
    run_id,
    cluster_cis,
):
    """Package all 8 models trained STRICTLY on 2020-2022 into demo/artifacts/ (0 orphans)."""
    target = ROOT / "demo" / "artifacts"
    models_dir = target / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    # Remove EVERY stale/orphan .joblib file before packaging
    for old in models_dir.glob("*.joblib"):
        old.unlink()

    X_va_base = make_features(temp_val_df)
    X_va_enr = make_enriched_features(temp_val_df, include_complaint=False)
    X_va_clin = make_enriched_features(temp_val_df, include_complaint=True)
    y_va = temp_val_df[TARGET].to_numpy(dtype=int)

    # Unified model role assignment matching report Table 4.8:
    # - ordinal_cascade_t1: demo_default_interpretable (4-tier leader + step-by-step ESI 1->5 trace)
    # - cumulative_ordinal_cost: cost_optimal_policy (selected_on_validation=True for asymmetric cost)
    # - ordinal_cascade_clinical: upper_bound_stage4_complaint (separated from tabular-only comparison)
    catalog = [
        ("ordinal_cascade_t1", "Ordinal_Cascade_T1", "Tuần tự ESI 1→5 · Có xét nghiệm (T1)", "SequentialOrdinalCascade", "ordinal_cascade_t1", "demo_default_interpretable", True, False, False, X_va_enr),
        ("ordinal_cascade_t0", "Ordinal_Cascade_T0", "Tuần tự ESI 1→5 · Tiếp nhận T0 (Không XN)", "SequentialOrdinalCascade", "ordinal_cascade_t0", "lab_free_t0", False, False, False, X_va_enr),
        ("cumulative_ordinal_cost", "Cumulative_Ordinal_Cost", "Frank-Hall PAVA · Tối thiểu Chi phí Lâm sàng", "CumulativeOrdinalClassifier", "cumulative_cost_pava", "cost_optimal_policy", True, False, True, X_va_enr),
        ("ordinal_cascade_clinical", "Clinical_Cascade_Hybrid", "Tuần tự ESI 1→5 · Cận trên (+Lý do khám Tầng 4)", "SequentialOrdinalCascade", "clinical_stage4_t1", "upper_bound_stage4_complaint", True, True, False, X_va_clin),
        ("baseline_XGBoost", "Nominal_XGBoost", "XGBoost Nominal (5 lớp độc lập · OOF F1)", "XGBoost", "oof_tuned", "nominal_baseline_oof", True, False, False, X_va_base),
        ("baseline_SoftVoting", "Nominal_SoftVoting", "Soft Voting Nominal · RF + XGBoost", "SoftVoting", "oof_tuned", "nominal_ensemble_oof", True, False, False, X_va_base),
        ("baseline_RandomForest", "Nominal_RF", "Random Forest Nominal (OOF F1)", "RandomForest", "oof_tuned", "nominal_baseline_oof", True, False, False, X_va_base),
        ("baseline_LogisticRegression", "Nominal_LR", "Logistic Regression Nominal (Tuyến tính)", "LogisticRegression", "oof_tuned", "nominal_linear_baseline", True, False, False, X_va_base),
    ]

    runtime_versions = {
        pkg: version(pkg) for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib"]
    }

    registry = {
        "schema_version": 3,
        "demo_version": "2.5.0",
        "dataset": "FedMML",
        "classes": list(CLASSES),
        "selected_model": "ordinal_cascade_t1",
        "cost_optimal_model": "cumulative_ordinal_cost",
        "runtime_versions": runtime_versions,
        "provenance": {
            "baseline_run_id": run_id,
            "legacy_nominal_run_id": "fd81afda6ebcb7ea",
            "packaged_training_split": "data/processed_v2/train_temporal_2020_2022.csv",
            "packaged_models_trained_on": "2020-2022_temporal_split",
            "v3_summary": str(v3_summary_path.relative_to(ROOT).as_posix()),
            "source_sha256": sha256(SOURCE),
            "decision_tuning_source": "train_oof_cv",
            "selected_on_validation": True,
            "selection_policy": "demo_default=ordinal_cascade_t1 (4-tier leader + cascade trace); cost_optimal=cumulative_ordinal_cost (PAVA Bayes cost)",
            "test_not_used_for_selection": True,
            "independent_2023_test_included": True,
            "probability_calibrated": False,
        },
        "test_rows": orig_test_m["Nominal_XGBoost"]["rows"],
        "test_patients": 23,
        "independent_2023_test_rows": temp_test_m["Nominal_XGBoost"]["rows"],
        "independent_2023_test_patients": 16,
        "clinical_cost_matrix": CLINICAL_COST_MATRIX.tolist(),
        "models": {},
        "examples": [],
        "categories": {name: sorted(temp_train_df[name].dropna().unique().tolist()) for name in CATEGORICAL},
        "known_complaints": sorted(temp_train_df["chief_complaint"].dropna().unique().tolist()),
        "training_ranges": {
            name: {"minimum": float(temp_train_df[name].min()), "maximum": float(temp_train_df[name].max())}
            for name in CONTINUOUS
        },
    }

    for model_id, key, label, algo, strategy, role, uses_labs, uses_complaint, selected_cost_opt, X_va_use in catalog:
        mdl = temp_models[key]
        dest = models_dir / f"{model_id}.joblib"
        joblib.dump(mdl, dest)
        review_pol = compute_review_margin(mdl, X_va_use, y_va)
        registry["models"][model_id] = {
            "label": label,
            "algorithm": algo,
            "strategy": strategy,
            "model_role": role,
            "trained_on_split": "train_temporal_2020_2022",
            "is_ordinal": model_id.startswith("ordinal_") or model_id.startswith("cumulative_"),
            "supports_cascade_trace": isinstance(mdl, SequentialOrdinalCascade),
            "selected_on_validation": selected_cost_opt,
            "is_demo_default": model_id == "ordinal_cascade_t1",
            "uses_labs": uses_labs,
            "uses_complaint_stage4": uses_complaint,
            "file": dest.relative_to(target).as_posix(),
            "sha256": sha256(dest),
            "validation_metrics": temp_val_m[key],
            "test_metrics": orig_test_m[key],
            "independent_2023_metrics": temp_test_m[key],
            "independent_2023_cluster_ci95": cluster_cis.get(key),
            "review_policy": review_pol,
        }

    # Build 5 deterministic sample cases from train_temporal_2020_2022
    eligible = (
        temp_train_df[VITALS].notna().all(axis=1)
        & temp_train_df["age"].between(18, 100)
        & (temp_train_df["systolic_bp"] > temp_train_df["diastolic_bp"])
    )
    for level in CLASSES:
        case = temp_train_df.loc[(temp_train_df[TARGET] == level) & eligible].sort_values("encounter_id").iloc[0]
        payload = {}
        for field in CONTINUOUS + CATEGORICAL:
            val = case[field]
            payload[field] = None if pd.isna(val) else (val.item() if hasattr(val, "item") else val)
        payload["arrival_timestamp"] = str(case["arrival_timestamp"])
        payload["chief_complaint"] = str(case["chief_complaint"]) if pd.notna(case["chief_complaint"]) else ""
        registry["examples"].append({
            "id": f"train_esi_{level}",
            "label": f"Ca mẫu ESI {level} — tập train 2020–2022",
            "source_split": "train_temporal_2020_2022",
            "observed_esi": int(level),
            "input": payload,
        })

    reg_path = target / "model_registry.json"
    write_json(reg_path, registry)
    (target / "model_registry.sha256").write_text(sha256(reg_path) + "\n", encoding="utf-8")
    print(f"Packaged {len(registry['models'])} SHA-256 verified 2020-2022 models into {target} (0 orphans)", flush=True)
    return registry


def main():
    t0 = time.perf_counter()
    out_dir = ROOT / "outputs" / "v3_ordinal"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Original Fixed Patient Split
    orig_train = pd.read_csv(PROCESSED / "train.csv", dtype={"patient_id": str})
    orig_val = pd.read_csv(PROCESSED / "validation.csv", dtype={"patient_id": str})
    orig_test = pd.read_csv(PROCESSED / "test.csv", dtype={"patient_id": str})

    # 2. Build Patient-Year Holdout (2020-2022 -> unseen 2023)
    print("=== STEP 1: Preparing Patient-Year Holdout Split (2020-2022 vs 2023) ===", flush=True)
    temp_frames, temp_plan = prepare_temporal_independent_splits()

    # 3. Statistical KS-Test (with Cohen's d & Holm) + Multivariate Audit on 2020-2022 Train
    print("=== STEP 2: Statistical KS-Test & Multivariate Audit (ESI 4 vs 5) ===", flush=True)
    ks_results = run_ks_test_esi4_vs_5(temp_frames["train"])
    write_json(out_dir / "ks_test_esi4_vs_5.json", ks_results)
    multivar_45 = run_multivariate_esi4_vs_5_audit(temp_frames["train"], n_perm=200, seed=SEED)
    print(
        f"  Multivariate 4-vs-5 5-fold Group AUC: LR={multivar_45['lr_5fold_group_auc']:.4f} "
        f"(perm p={multivar_45['cluster_permutation_p_lr']:.4f}) | XGB={multivar_45['xgb_5fold_group_auc']:.4f}",
        flush=True,
    )

    # 4. Train & Evaluate Suite A: Original Patient-Grouped Split (with 220-tree diagnostic histories)
    orig_models, orig_tr_m, orig_va_m, orig_te_m, orig_meta = fit_benchmark_suite(
        orig_train, orig_val, orig_test, suite_name="original_fixed_split", record_histories=True, compute_cluster_cis=False
    )

    # 5. Train & Evaluate Suite B: Patient-Year 2023 Holdout (with Patient-Cluster 95% CIs)
    temp_models, temp_tr_m, temp_va_m, temp_te_m, temp_meta = fit_benchmark_suite(
        temp_frames["train"], temp_frames["validation"], temp_frames["test"],
        suite_name="patient_year_2023_holdout", record_histories=False, compute_cluster_cis=True,
    )

    # 6. Complaint Noise Stress Test (5 seeds) & LOCO Audit on 2023 Test
    print("\n=== STEP 3: 5-Seed Complaint Noise Stress Test & LOCO Audit (2023) ===", flush=True)
    noise_results = run_complaint_noise_stress_test(
        temp_models["Clinical_Cascade_Hybrid"], temp_frames["test"]
    )
    for nr in noise_results:
        print(
            f"  Noise={int(nr['noise_rate']*100):2d}% | Macro F1={nr['macro_f1']:.4f}±{nr['macro_f1_std']:.4f} | "
            f"QWK={nr['quadratic_weighted_kappa']:.4f}±{nr['qwk_std']:.4f} | F1_ESI5={nr['f1_esi_5']:.4f}±{nr['f1_esi_5_std']:.4f}",
            flush=True,
        )
    loco_audit = run_loco_complaint_audit(temp_frames["train"], temp_frames["test"], seed=SEED)
    print(
        f"  LOCO 4-vs-5 Acc={loco_audit['loco_45_accuracy']:.4f}, Rec_ESI5={loco_audit['loco_45_recall_esi_5']:.4f} "
        f"(In-vocab={loco_audit['in_vocab_45_accuracy']:.4f}; All-stage sanity F1={loco_audit['sanity_check_all_stage_text']['macro_f1']:.4f})",
        flush=True,
    )

    # 7. Extended Audits: Nested 3x3 Group CV, Full Factorial + 5 Baselines, DimRed/KMeans/Calibration, 100 Cost Matrices
    print("\n=== STEP 4: Nested 3x3 Group CV, Full Factorial, PCA/LDA/K-Means, Calibration & 100 Cost Matrices ===", flush=True)
    nested_cv = run_nested_group_cv(orig_train, seed=SEED)
    print(
        f"  Nested 3x3 Group CV: XGB_Bal_OOF F1={nested_cv['XGBoost_Balanced_OOF']['macro_f1']['mean']:.4f}±{nested_cv['XGBoost_Balanced_OOF']['macro_f1']['std']:.4f}, "
        f"XGB_Unw QWK={nested_cv['XGBoost_Unweighted_Argmax']['qwk']['mean']:.4f}",
        flush=True,
    )

    factorial_out = run_factorial_and_baselines(
        temp_frames["train"], temp_frames["test"], temp_models, temp_meta["folds"], seed=SEED
    )
    dimred_cal_out = run_dimred_cluster_calibration(
        temp_frames["train"], temp_frames["test"], temp_models, factorial_out, temp_meta["folds"], fig_dir, seed=SEED
    )

    X_te_base_23 = make_features(temp_frames["test"])
    X_te_enr_23 = make_enriched_features(temp_frames["test"], include_complaint=False)
    y_te_23 = temp_frames["test"][TARGET].to_numpy(dtype=int)
    cost_sens_preds = {
        "Nominal_LR": temp_models["Nominal_LR"].predict(X_te_base_23),
        "Nominal_XGB_Base_Argmax": np.asarray(CLASSES)[np.argmax(factorial_out["probs_store"]["Nominal_XGB_Base_Argmax"], axis=1)],
        "Nominal_XGB_OOF_F1": temp_models["Nominal_XGBoost"].predict(X_te_base_23),
        "Ordinal_Cascade_T1": temp_models["Ordinal_Cascade_T1"].predict(X_te_enr_23),
        "FrankHall_PAVA": temp_models["Cumulative_Ordinal_Cost"].predict(X_te_enr_23),
    }
    cost_sens_probs = {
        "Nominal_LR": temp_models["Nominal_LR"].predict_proba(X_te_base_23),
        "Nominal_XGB_Base_Argmax": factorial_out["probs_store"]["Nominal_XGB_Base_Argmax"],
        "Nominal_XGB_OOF_F1": temp_models["Nominal_XGBoost"].predict_proba(X_te_base_23),
        "Ordinal_Cascade_T1": temp_models["Ordinal_Cascade_T1"].predict_proba(X_te_enr_23),
        "FrankHall_PAVA": temp_models["Cumulative_Ordinal_Cost"].predict_proba(X_te_enr_23),
    }
    cost_sensitivity = run_cost_matrix_sensitivity(y_te_23, cost_sens_preds, cost_sens_probs, n_random=100, seed=SEED)
    print(
        f"  100 Random Cost Matrices: FrankHall beats Base Argmax fixed={cost_sensitivity['frank_hall_beats_base_argmax_fixed_count']}/100, "
        f"reopt rank-1 wins={cost_sensitivity['random_100_bayes_reoptimized']['FrankHall_PAVA']['rank1_wins']}/100",
        flush=True,
    )

    # 8. Diagnostic Training Curves (220-tree budget) & Comparison Figures
    print("\n=== STEP 5: Generating Diagnostic & Comparison Figures ===", flush=True)
    X_tr_base = make_features(orig_train)
    X_va_base = make_features(orig_val)
    X_tr_enr = make_enriched_features(orig_train, include_complaint=False)
    X_va_enr = make_enriched_features(orig_val, include_complaint=False)
    y_tr = orig_train[TARGET].to_numpy(dtype=int)
    y_va = orig_val[TARGET].to_numpy(dtype=int)

    nominal_hist = compute_nominal_xgb_history(X_tr_base, y_tr, X_va_base, y_va, n_estimators=CANONICAL_XGB_PARAMS["n_estimators"])
    plot_training_loss_curves(nominal_hist, orig_meta["cascade_t1_history"], fig_dir / "01_training_loss_curves.png")
    lc_data = compute_and_plot_learning_curves(orig_train, X_tr_enr, y_tr, X_va_enr, y_va, fig_dir / "02_learning_curves_sample_size.png")
    reg_data = compute_and_plot_regularization_curve(X_tr_enr, y_tr, X_va_enr, y_va, fig_dir / "03_regularization_validation_curve.png")

    # Combine strictly tabular 2023 metrics (including Nominal_XGB_Base_Argmax) for Figure 04
    tabular_2023_for_plot = {
        **temp_te_m,
        "Nominal_XGB_Base_Argmax": factorial_out["factorial_metrics"]["Nominal_XGB_Base_Argmax"],
    }
    plot_nominal_vs_ordinal_comparison(tabular_2023_for_plot, fig_dir / "04_nominal_vs_ordinal_comparison.png", "Tập Kiểm tra Bệnh nhân–Năm 2023 (Thuần số)")
    plot_confusion_matrices_grid(temp_te_m, fig_dir / "05_independent_2023_confusion_matrices.png")
    plot_ks_and_noise_stress(ks_results, noise_results, fig_dir / "06_complaint_noise_robustness.png")

    # Preserve 00_so_do_tuan_tu_esi_1_5.png if present in figures/ or demo/artifacts/figures/
    demo_figs = ROOT / "demo" / "artifacts" / "figures"
    root_figs = ROOT / "figures"
    demo_figs.mkdir(parents=True, exist_ok=True)
    root_figs.mkdir(parents=True, exist_ok=True)
    if (root_figs / "00_so_do_tuan_tu_esi_1_5.png").is_file() and not (fig_dir / "00_so_do_tuan_tu_esi_1_5.png").is_file():
        shutil.copyfile(root_figs / "00_so_do_tuan_tu_esi_1_5.png", fig_dir / "00_so_do_tuan_tu_esi_1_5.png")
    for png in fig_dir.glob("*.png"):
        shutil.copyfile(png, demo_figs / png.name)
        shutil.copyfile(png, root_figs / png.name)

    run_id = hashlib.sha256(
        json.dumps(
            {
                "source": sha256(SOURCE),
                "temporal": temp_plan["splits"]["test"]["sha256"],
                "v": "2.5.0-pava-2020-2022",
                "canonical": CANONICAL_XGB_PARAMS,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]

    summary = {
        "run_id": run_id,
        "version": "2.5.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "canonical_xgb_params": CANONICAL_XGB_PARAMS,
        "clinical_cost_matrix": CLINICAL_COST_MATRIX.tolist(),
        "temporal_split_plan": temp_plan,
        "ks_test_esi4_vs_5": ks_results,
        "multivariate_esi4_vs_5_audit": multivar_45,
        "complaint_noise_stress_2023": noise_results,
        "loco_complaint_audit_2023": loco_audit,
        "nested_3x3_group_cv": nested_cv,
        "full_factorial_2023": factorial_out["factorial_metrics"],
        "simple_baselines_2023": factorial_out["simple_baselines"],
        "paired_bootstrap_vs_base_argmax_2023": factorial_out["paired_bootstrap_vs_base_argmax"],
        "paired_bootstrap_t0_2023": factorial_out["paired_bootstrap_t0"],
        "dimred_cluster_calibration_2023": dimred_cal_out,
        "cost_matrix_sensitivity_2023": cost_sensitivity,
        "original_split": {
            "train_metrics": orig_tr_m,
            "validation_metrics": orig_va_m,
            "test_metrics": orig_te_m,
            "thresholds": {
                "Ordinal_Cascade_T0": orig_meta["Ordinal_Cascade_T0_thresholds"],
                "Ordinal_Cascade_T1": orig_meta["Ordinal_Cascade_T1_thresholds"],
                "Clinical_Cascade_Hybrid": orig_meta["Clinical_Cascade_Hybrid_thresholds"],
            },
            "cumulative_cost_power": orig_meta["Cumulative_Ordinal_cost_power"],
            "soft_voting_rf_weight": orig_meta["SoftVoting_rf_weight"],
        },
        "independent_2023_split": {
            "train_metrics": temp_tr_m,
            "validation_metrics": temp_va_m,
            "test_metrics": temp_te_m,
            "cluster_ci95": temp_meta["cluster_cis"],
            "thresholds": {
                "Ordinal_Cascade_T0": temp_meta["Ordinal_Cascade_T0_thresholds"],
                "Ordinal_Cascade_T1": temp_meta["Ordinal_Cascade_T1_thresholds"],
                "Clinical_Cascade_Hybrid": temp_meta["Clinical_Cascade_Hybrid_thresholds"],
            },
            "cumulative_cost_power": temp_meta["Cumulative_Ordinal_cost_power"],
            "cumulative_cost_power_search": temp_meta["Cumulative_Ordinal_cost_power_search"],
            "soft_voting_rf_weight": temp_meta["SoftVoting_rf_weight"],
        },
        "training_histories": {
            "budget_n_estimators": CANONICAL_XGB_PARAMS["n_estimators"],
            "nominal_xgb_best_iteration": nominal_hist["best_iteration"],
            "nominal_xgb_final_train_loss": nominal_hist["train_mlogloss"][-1],
            "nominal_xgb_final_val_loss": nominal_hist["val_mlogloss"][-1],
            "cascade_stages": {
                str(k): {
                    "best_iteration": v["best_iteration"],
                    "final_train_logloss": v["train_logloss"][-1],
                    "final_val_logloss": v["val_logloss"][-1],
                }
                for k, v in orig_meta["cascade_t1_history"].items()
            },
        },
        "learning_curves": lc_data,
        "regularization_curve": reg_data,
        "figures": sorted(p.relative_to(ROOT).as_posix() for p in fig_dir.glob("*.png")),
    }
    summary_path = out_dir / "summary_v3.json"
    write_json(summary_path, summary)
    write_json(ROOT / "outputs" / "latest_v3_ordinal.json", {
        "run_id": run_id,
        "version": "2.5.0",
        "summary_file": summary_path.relative_to(ROOT).as_posix(),
        "summary_sha256": sha256(summary_path),
    })

    # 9. Package 8 models trained STRICTLY on 2020-2022 into demo/artifacts/
    print("\n=== STEP 6: Packaging Verified 2020-2022 Models for Streamlit & Web API ===", flush=True)
    package_demo_artifacts(
        temp_models, temp_va_m, temp_te_m, orig_te_m,
        temp_frames["train"], temp_frames["validation"],
        summary_path, run_id, temp_meta["cluster_cis"],
    )

    print(f"\nDONE! Total runtime: {time.perf_counter() - t0:.1f}s | run_id={run_id}", flush=True)


if __name__ == "__main__":
    main()
