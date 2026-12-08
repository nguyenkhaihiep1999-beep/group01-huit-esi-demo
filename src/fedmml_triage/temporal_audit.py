"""Patient-year holdout (2020-2022 vs 2023) and statistical / LOCO / noise audits for ESI 4 vs 5."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import CLASSES, ROOT, SEED, SOURCE, SPLIT_PLAN, TARGET
from .data import clean_data, load_source, make_features
from .io import read_json, sha256, write_json
from .metrics import evaluate_predictions, holm_bonferroni
from .models import make_preprocessor
from .stage_features import make_enriched_features

PROCESSED_V2 = ROOT / "data" / "processed_v2"
TEMPORAL_SPLIT_PLAN = ROOT / "configs" / "temporal_split_plan.json"
TEMPORAL_SEED = 2026


def prepare_temporal_independent_splits(source=SOURCE, out_dir=PROCESSED_V2, plan_path=TEMPORAL_SPLIT_PLAN):
    """Create a patient-year holdout split (2020-2022 dev vs 2023 test).

    Guarantees:
      1. Patient-group isolation: patient_overlap(train, val, test) == 0.
      2. Temporal isolation: train & val strictly in 2020-2022; test strictly in 2023.
    Explicitly records audit caveats (7 patients dropped by year window,
    site_or_country_isolated=False, legacy_split_overlap=True).
    """
    raw = load_source(source)
    clean, _ = clean_data(raw)
    clean = clean.copy()
    years = pd.to_datetime(clean["arrival_timestamp"]).dt.year
    all_ids = set(clean["patient_id"].unique())

    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=TEMPORAL_SEED)
    dev_idx, test_pool_idx = next(outer.split(clean, groups=clean["patient_id"]))
    dev_pool = clean.iloc[dev_idx]
    test_pool = clean.iloc[test_pool_idx]

    dev_early = dev_pool[years.iloc[dev_idx] < 2023].reset_index(drop=True)
    test_2023 = test_pool[years.iloc[test_pool_idx] == 2023].reset_index(drop=True)

    inner = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=TEMPORAL_SEED)
    tr_idx, va_idx = next(inner.split(dev_early, groups=dev_early["patient_id"]))
    train_early = dev_early.iloc[tr_idx].reset_index(drop=True)
    val_early = dev_early.iloc[va_idx].reset_index(drop=True)

    tr_ids = set(train_early["patient_id"])
    va_ids = set(val_early["patient_id"])
    te_ids = set(test_2023["patient_id"])
    dropped_ids = sorted(all_ids - (tr_ids | va_ids | te_ids))

    assert len(tr_ids & va_ids) == 0, "Patient overlap train/val"
    assert len(tr_ids & te_ids) == 0, "Patient overlap train/test"
    assert len(va_ids & te_ids) == 0, "Patient overlap val/test"
    assert pd.to_datetime(train_early["arrival_timestamp"]).max() < pd.Timestamp("2023-01-01")
    assert pd.to_datetime(val_early["arrival_timestamp"]).max() < pd.Timestamp("2023-01-01")
    assert pd.to_datetime(test_2023["arrival_timestamp"]).min() >= pd.Timestamp("2023-01-01")
    for name, frame in [("train", train_early), ("val", val_early), ("test", test_2023)]:
        assert set(frame[TARGET].unique()) == set(CLASSES), f"Missing ESI class in {name}"

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "train": out_dir / "train_temporal_2020_2022.csv",
        "validation": out_dir / "val_temporal_2020_2022.csv",
        "test": out_dir / "test_independent_2023.csv",
    }
    frames = {"train": train_early, "validation": val_early, "test": test_2023}

    summary = {}
    for key, frame in frames.items():
        frame.to_csv(files[key], index=False)
        ts = pd.to_datetime(frame["arrival_timestamp"])
        summary[key] = {
            "file": files[key].relative_to(ROOT).as_posix(),
            "sha256": sha256(files[key]),
            "rows": int(len(frame)),
            "patients": int(frame["patient_id"].nunique()),
            "date_min": str(ts.min()),
            "date_max": str(ts.max()),
            "class_counts": {str(c): int((frame[TARGET] == c).sum()) for c in CLASSES},
        }

    legacy_overlap = {}
    if Path(SPLIT_PLAN).is_file():
        legacy = read_json(SPLIT_PLAN)
        for split_name, ids in legacy.get("patients", {}).items():
            legacy_overlap[split_name] = len(te_ids & set(ids))

    plan = {
        "protocol": "patient_year_holdout_2023",
        "seed": TEMPORAL_SEED,
        "source_sha256": sha256(source),
        "patient_overlap": 0,
        "temporal_overlap": 0,
        "historical_test_exposure": False,
        "site_or_country_isolated": False,
        "legacy_split_overlap": bool(sum(legacy_overlap.values()) > 0),
        "legacy_split_overlap_counts": legacy_overlap,
        "total_source_patients": len(all_ids),
        "retained_patients": len(tr_ids | va_ids | te_ids),
        "dropped_patients_due_to_year_window": dropped_ids,
        "patients": {
            "train": sorted(tr_ids),
            "validation": sorted(va_ids),
            "test": sorted(te_ids),
        },
        "splits": summary,
    }
    write_json(plan_path, plan)
    return frames, plan


def run_ks_test_esi4_vs_5(train_df):
    """Two-sample KS test + Cohen's d + Holm-Bonferroni p-values for ESI 4 vs 5."""
    cols = [
        "age", "systolic_bp", "diastolic_bp", "heart_rate", "respiratory_rate",
        "temperature", "spo2", "pain_score", "wbc", "hemoglobin", "glucose", "lactate",
    ]
    d4 = train_df[train_df[TARGET] == 4]
    d5 = train_df[train_df[TARGET] == 5]
    results = []
    raw_p = []
    for col in cols:
        s4 = d4[col].dropna().to_numpy(dtype=float)
        s5 = d5[col].dropna().to_numpy(dtype=float)
        stat, pval = ks_2samp(s4, s5)
        m4, m5 = float(np.mean(s4)), float(np.mean(s5))
        sd4, sd5 = float(np.std(s4, ddof=1)), float(np.std(s5, ddof=1))
        pooled = np.sqrt(((len(s4) - 1) * sd4**2 + (len(s5) - 1) * sd5**2) / max(len(s4) + len(s5) - 2, 1))
        cohens_d = (m4 - m5) / pooled if pooled > 0 else 0.0
        raw_p.append(float(pval))
        results.append({
            "feature": col,
            "mean_esi4": m4,
            "mean_esi5": m5,
            "std_esi4": float(np.std(s4)),
            "std_esi5": float(np.std(s5)),
            "missing_rate_esi4": float(d4[col].isna().mean()),
            "missing_rate_esi5": float(d5[col].isna().mean()),
            "ks_statistic": float(stat),
            "cohens_d": float(cohens_d),
            "p_value": float(pval),
            "distinguishable_at_0_05": bool(pval < 0.05),
        })
    p_holm = holm_bonferroni(raw_p)
    for row, ph in zip(results, p_holm):
        row["p_holm"] = float(ph)
        row["distinguishable_at_0_05_holm"] = bool(ph < 0.05)
    return results


def run_multivariate_esi4_vs_5_audit(train_df, n_perm=200, seed=SEED):
    """5-fold StratifiedGroupKFold multivariate ROC-AUC (LR & XGB) + within-patient permutation p."""
    sub = train_df[train_df[TARGET].isin([4, 5])].reset_index(drop=True)
    X = make_features(sub)
    y = (sub[TARGET].to_numpy(dtype=int) == 5).astype(int)
    groups = sub["patient_id"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(splitter.split(X, y, groups=groups))

    oof_lr = np.zeros(len(y), dtype=float)
    oof_xgb = np.zeros(len(y), dtype=float)
    for tr_i, va_i in folds:
        lr = Pipeline([
            ("prep", make_preprocessor("LogisticRegression")),
            ("clf", LogisticRegression(C=1.0, max_iter=1500, random_state=seed)),
        ])
        lr.fit(X.iloc[tr_i], y[tr_i])
        oof_lr[va_i] = lr.predict_proba(X.iloc[va_i])[:, 1]

        xgb = Pipeline([
            ("prep", make_preprocessor("XGBoost")),
            ("clf", XGBClassifier(
                n_estimators=120, max_depth=3, learning_rate=0.05, min_child_weight=10,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                tree_method="hist", eval_metric="logloss", n_jobs=4, random_state=seed, verbosity=0,
            )),
        ])
        xgb.fit(X.iloc[tr_i], y[tr_i])
        oof_xgb[va_i] = xgb.predict_proba(X.iloc[va_i])[:, 1]

    auc_lr = float(roc_auc_score(y, oof_lr))
    auc_xgb = float(roc_auc_score(y, oof_xgb))

    # Within-patient label permutation test against observed LR OOF predictions
    rng = np.random.RandomState(seed)
    pid_indices = [np.where(groups == pid)[0] for pid in np.unique(groups)]
    exceed = 0
    for _ in range(n_perm):
        y_perm = y.copy()
        for idx in pid_indices:
            y_perm[idx] = rng.permutation(y_perm[idx])
        if roc_auc_score(y_perm, oof_lr) >= auc_lr:
            exceed += 1
    perm_p = float((exceed + 1) / (n_perm + 1))

    prior_5 = float(np.mean(y))
    return {
        "rows_esi4_5": int(len(sub)),
        "patients_esi4_5": int(sub["patient_id"].nunique()),
        "esi5_prior_in_45": prior_5,
        "lr_5fold_group_auc": auc_lr,
        "xgb_5fold_group_auc": auc_xgb,
        "cluster_permutation_p_lr": perm_p,
        "n_permutations": int(n_perm),
        "random_routing_f1_esi5_at_q_0_21": float(2.0 * prior_5 * 0.21 / (prior_5 + 0.21)),
    }


def run_complaint_noise_stress_test(
    clinical_model,
    test_df,
    noise_rates=(0.0, 0.1, 0.2, 0.3, 0.5),
    seeds=(42, 43, 44, 45, 46),
):
    """Multi-seed stress-test of Stage-4 complaint classifier under missing/noisy intake text."""
    y_test = test_df[TARGET].to_numpy(dtype=int)
    results = []
    for rate in noise_rates:
        run_seeds = [seeds[0]] if rate == 0.0 else list(seeds)
        per_seed = []
        for s in run_seeds:
            rng = np.random.RandomState(s)
            perturbed = test_df.copy()
            if rate > 0:
                n = len(perturbed)
                mask = rng.rand(n) < rate
                n_mask = int(mask.sum())
                idx_mask = np.where(mask)[0]
                half = n_mask // 2
                perturbed.iloc[idx_mask[:half], perturbed.columns.get_loc("chief_complaint")] = ""
                if n_mask - half > 0:
                    shuffled = rng.permutation(perturbed["chief_complaint"].fillna("").to_numpy())[: n_mask - half]
                    perturbed.iloc[idx_mask[half:], perturbed.columns.get_loc("chief_complaint")] = shuffled

            X_pert = make_enriched_features(perturbed, include_complaint=True)
            preds = clinical_model.predict(X_pert)
            probs = clinical_model.predict_proba(X_pert)
            m = evaluate_predictions(y_test, preds, probs)
            per_seed.append(m)

        def _agg(fn):
            vals = [fn(m) for m in per_seed]
            return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

        f1_m, f1_s = _agg(lambda m: m["macro_f1"])
        qwk_m, qwk_s = _agg(lambda m: m["quadratic_weighted_kappa"])
        acc_m, acc_s = _agg(lambda m: m["accuracy"])
        f14_m, f14_s = _agg(lambda m: m["per_class"]["4"]["f1-score"])
        f15_m, f15_s = _agg(lambda m: m["per_class"]["5"]["f1-score"])
        cost_m, cost_s = _agg(lambda m: m["mean_clinical_cost"])
        r1_m, _ = _agg(lambda m: m["recall_esi_1"])

        results.append({
            "noise_rate": float(rate),
            "n_seeds": len(run_seeds),
            "macro_f1": f1_m,
            "macro_f1_std": f1_s,
            "quadratic_weighted_kappa": qwk_m,
            "qwk_std": qwk_s,
            "accuracy": acc_m,
            "accuracy_std": acc_s,
            "f1_esi_4": f14_m,
            "f1_esi_4_std": f14_s,
            "f1_esi_5": f15_m,
            "f1_esi_5_std": f15_s,
            "recall_esi_1": r1_m,
            "mean_clinical_cost": cost_m,
            "mean_clinical_cost_std": cost_s,
            "critical_undertriage_to_4_5": int(max(m["critical_undertriage_to_4_5"] for m in per_seed)),
            "critical_undertriage_to_3_5": int(max(m["critical_undertriage_to_3_5"] for m in per_seed)),
        })
    return results


def run_loco_complaint_audit(train_df, test_df, seed=SEED):
    """Leave-One-Complaint-Out (LOCO) audit on ESI 4 vs 5 + full-text 5-class leakage sanity check."""
    # 1. Sanity check: 5-class text-only / all-stage text model -> proves 100% synthetic lookup
    vec_all = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    X_tr_txt = vec_all.fit_transform(train_df["chief_complaint"].fillna("").astype(str))
    X_te_txt = vec_all.transform(test_df["chief_complaint"].fillna("").astype(str))
    clf_all = LogisticRegression(C=10.0, max_iter=1000, random_state=seed).fit(X_tr_txt, train_df[TARGET])
    pred_all = clf_all.predict(X_te_txt)
    prob_all = clf_all.predict_proba(X_te_txt)
    sanity = evaluate_predictions(test_df[TARGET].to_numpy(dtype=int), pred_all, prob_all)

    # 2. LOCO on ESI 4 vs 5: hold out each distinct complaint string and measure out-of-vocab accuracy
    sub_tr = train_df[train_df[TARGET].isin([4, 5])].reset_index(drop=True)
    sub_te = test_df[test_df[TARGET].isin([4, 5])].reset_index(drop=True)
    complaints = sorted(sub_tr["chief_complaint"].dropna().unique().tolist())

    # In-vocabulary 4-vs-5 accuracy
    vec_45 = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    clf_in = LogisticRegression(C=10.0, max_iter=1000, random_state=seed)
    clf_in.fit(vec_45.fit_transform(sub_tr["chief_complaint"].fillna("")), sub_tr[TARGET])
    in_vocab_acc = float(accuracy_score(sub_te[TARGET], clf_in.predict(vec_45.transform(sub_te["chief_complaint"].fillna("")))))

    y_loco_true, y_loco_pred = [], []
    per_complaint = []
    for held in complaints:
        tr_m = sub_tr["chief_complaint"] != held
        te_m = sub_te["chief_complaint"] == held
        if int(te_m.sum()) == 0:
            continue
        vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        Xtr = vec.fit_transform(sub_tr.loc[tr_m, "chief_complaint"].fillna(""))
        ytr = sub_tr.loc[tr_m, TARGET].to_numpy(dtype=int)
        Xte = vec.transform(sub_te.loc[te_m, "chief_complaint"].fillna(""))
        yte = sub_te.loc[te_m, TARGET].to_numpy(dtype=int)
        clf = LogisticRegression(C=10.0, max_iter=1000, random_state=seed).fit(Xtr, ytr)
        yp = clf.predict(Xte)
        y_loco_true.append(yte)
        y_loco_pred.append(yp)
        per_complaint.append({
            "held_out_complaint": held,
            "true_esi": int(yte[0]),
            "test_rows": int(len(yte)),
            "accuracy": float(accuracy_score(yte, yp)),
        })

    yt_all = np.concatenate(y_loco_true)
    yp_all = np.concatenate(y_loco_pred)
    return {
        "unique_complaints_total": int(train_df["chief_complaint"].nunique()),
        "sanity_check_all_stage_text": {
            "macro_f1": sanity["macro_f1"],
            "quadratic_weighted_kappa": sanity["quadratic_weighted_kappa"],
            "f1_esi_5": sanity["per_class"]["5"]["f1-score"],
            "mean_clinical_cost": sanity["mean_clinical_cost"],
        },
        "in_vocab_45_accuracy": in_vocab_acc,
        "loco_45_accuracy": float(accuracy_score(yt_all, yp_all)),
        "loco_45_recall_esi_5": float(recall_score(yt_all, yp_all, labels=[4, 5], pos_label=5, zero_division=0)),
        "per_complaint": per_complaint,
    }
