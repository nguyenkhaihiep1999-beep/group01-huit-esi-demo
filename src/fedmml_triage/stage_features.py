"""Row-wise clinical acuity features and stage-specific ESI 1->5 feature contracts.

All engineered features in this module are strictly row-wise (no cross-row statistics),
ensuring zero data leakage before train/validation/test splitting or CV folding.
"""

import numpy as np
import pandas as pd

from .config import CATEGORICAL, CONTINUOUS, LABS, LOG_LABS, TEMPORAL, VITALS
from .data import make_features

# Clinical acuity feature groups derived strictly from admission vitals (T0).
ACUITY_INDICES = [
    "news2_proxy_score",
    "qsofa_proxy_score",
    "vital_deviation_l2",
]

ACUITY_FLAGS = [
    "hypoxia_severe_flag",
    "hypoxia_moderate_flag",
    "hypotension_flag",
    "hypertension_crisis_flag",
    "tachycardia_severe_flag",
    "bradycardia_flag",
    "tachypnea_flag",
    "fever_or_hypothermia_flag",
    "severe_pain_flag",
    "moderate_pain_flag",
]

LAB_DERIVED = [
    "lab_abnormality_count",
    "critical_lab_flag",
]

# Critical labs relevant to immediate resuscitation / emergent acuity (T1 only)
ACUTE_LABS = ["lactate", "troponin", "bnp", "hemoglobin", "inr", "wbc", "creatinine", "glucose"]

# Known triage chief-complaint reference categories (from AHRQ ESI v4 resource mapping)
INTAKE_COMPLAINT_COL = "chief_complaint"


def _news2_proxy(df):
    """Simplified NEWS2 early-warning score computed strictly from observed vitals."""
    score = np.zeros(len(df), dtype=float)

    rr = df["respiratory_rate"].to_numpy(dtype=float)
    score += np.where(np.isfinite(rr) & ((rr <= 8) | (rr >= 25)), 3.0, 0.0)
    score += np.where(np.isfinite(rr) & (rr >= 21) & (rr <= 24), 2.0, 0.0)
    score += np.where(np.isfinite(rr) & (rr >= 9) & (rr <= 11), 1.0, 0.0)

    spo2 = df["spo2"].to_numpy(dtype=float)
    score += np.where(np.isfinite(spo2) & (spo2 <= 91), 3.0, 0.0)
    score += np.where(np.isfinite(spo2) & (spo2 > 91) & (spo2 <= 93), 2.0, 0.0)
    score += np.where(np.isfinite(spo2) & (spo2 > 93) & (spo2 <= 95), 1.0, 0.0)

    sbp = df["systolic_bp"].to_numpy(dtype=float)
    score += np.where(np.isfinite(sbp) & ((sbp <= 90) | (sbp >= 220)), 3.0, 0.0)
    score += np.where(np.isfinite(sbp) & (sbp > 90) & (sbp <= 100), 2.0, 0.0)
    score += np.where(np.isfinite(sbp) & (sbp > 100) & (sbp <= 110), 1.0, 0.0)

    hr = df["heart_rate"].to_numpy(dtype=float)
    score += np.where(np.isfinite(hr) & ((hr <= 40) | (hr >= 131)), 3.0, 0.0)
    score += np.where(np.isfinite(hr) & (hr >= 111) & (hr <= 130), 2.0, 0.0)
    score += np.where(np.isfinite(hr) & (((hr >= 41) & (hr <= 50)) | ((hr >= 91) & (hr <= 110))), 1.0, 0.0)

    temp = df["temperature"].to_numpy(dtype=float)
    score += np.where(np.isfinite(temp) & (temp <= 35.0), 3.0, 0.0)
    score += np.where(np.isfinite(temp) & (temp >= 39.1), 2.0, 0.0)
    score += np.where(
        np.isfinite(temp) & (((temp > 35.0) & (temp <= 36.0)) | ((temp >= 38.1) & (temp < 39.1))),
        1.0,
        0.0,
    )
    return score


def _vital_deviation_l2(df):
    """Distance from normal resting physiological reference (captures 2-tailed extremes)."""
    refs = [
        ("systolic_bp", 120.0, 15.0),
        ("diastolic_bp", 78.0, 10.0),
        ("heart_rate", 75.0, 12.0),
        ("respiratory_rate", 16.0, 3.0),
        ("temperature", 37.0, 0.5),
        ("spo2", 98.0, 1.5),
    ]
    sq_sum = np.zeros(len(df), dtype=float)
    count = np.zeros(len(df), dtype=float)
    for col, mean_ref, scale_ref in refs:
        vals = df[col].to_numpy(dtype=float)
        valid = np.isfinite(vals)
        z = np.where(valid, (vals - mean_ref) / scale_ref, 0.0)
        sq_sum += z ** 2
        count += valid.astype(float)
    return np.where(count > 0, np.sqrt(sq_sum / np.maximum(count, 1.0)), np.nan)


def _lab_abnormality(df):
    """Count abnormal lab values using standard textbook reference cutoffs."""
    checks = [
        (df["wbc"] > 11.0) | (df["wbc"] < 4.0),
        df["hemoglobin"] < 10.5,
        df["platelet_count"] < 150.0,
        (df["sodium"] < 135.0) | (df["sodium"] > 145.0),
        (df["potassium"] < 3.5) | (df["potassium"] > 5.1),
        df["creatinine"] > 1.3,
        (df["glucose"] > 180.0) | (df["glucose"] < 60.0),
        df["troponin"] > 0.04,
        df["bnp"] > 100.0,
        df["lactate"] > 2.0,
        df["inr"] > 1.3,
    ]
    abnormal = pd.concat(checks, axis=1).fillna(False).sum(axis=1).astype(float)
    critical = (
        (df["lactate"] > 3.0).fillna(False)
        | (df["troponin"] > 0.2).fillna(False)
        | (df["bnp"] > 300.0).fillna(False)
        | (df["hemoglobin"] < 8.5).fillna(False)
        | (df["inr"] > 1.8).fillna(False)
    ).astype(float)
    return abnormal, critical


def make_enriched_features(df, include_complaint=False):
    """Build baseline 38 features plus clinical acuity indices for ordinal stages.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or cleaned encounter dataframe.
    include_complaint : bool
        If True, retain ONLY the intake `chief_complaint` column (strictly for
        Stage-4 ESI 4 vs 5 clinical triage mode; never used in Stages 1..3 and
        never including `clinical_notes` or target labels).
    """
    base = make_features(df).copy()

    sbp = base["systolic_bp"]
    hr = base["heart_rate"]
    rr = base["respiratory_rate"]
    temp = base["temperature"]
    spo2 = base["spo2"]
    pain = base["pain_score"]

    base["news2_proxy_score"] = _news2_proxy(base)
    base["qsofa_proxy_score"] = (
        rr.ge(22).fillna(False).astype(float) + sbp.le(100).fillna(False).astype(float)
    )
    base["vital_deviation_l2"] = _vital_deviation_l2(base)

    base["hypoxia_severe_flag"] = spo2.lt(90).fillna(False).astype(float)
    base["hypoxia_moderate_flag"] = spo2.lt(94).fillna(False).astype(float)
    base["hypotension_flag"] = sbp.lt(90).fillna(False).astype(float)
    base["hypertension_crisis_flag"] = sbp.gt(180).fillna(False).astype(float)
    base["tachycardia_severe_flag"] = hr.gt(120).fillna(False).astype(float)
    base["bradycardia_flag"] = hr.lt(50).fillna(False).astype(float)
    base["tachypnea_flag"] = rr.gt(22).fillna(False).astype(float)
    base["fever_or_hypothermia_flag"] = (temp.gt(38.0) | temp.lt(36.0)).fillna(False).astype(float)
    base["severe_pain_flag"] = pain.ge(7).fillna(False).astype(float)
    base["moderate_pain_flag"] = pain.ge(4).fillna(False).astype(float)

    lab_abn, lab_crit = _lab_abnormality(base)
    base["lab_abnormality_count"] = lab_abn
    base["critical_lab_flag"] = lab_crit

    if include_complaint:
        if INTAKE_COMPLAINT_COL in df.columns:
            txt = df[INTAKE_COMPLAINT_COL].fillna("").astype(str).str.strip()
        else:
            txt = pd.Series("", index=df.index, dtype=object)
        base[INTAKE_COMPLAINT_COL] = txt.values

    return base


def get_stage_feature_groups(stage, feature_mode="t1_with_labs"):
    """Return explicit feature column lists tailored to each ESI decision stage.

    Stage 1 (ESI 1 vs 2-5): Immediate life-threatening vital instability.
    Stage 2 (ESI 2 vs 3-5): High-risk acuity, severe pain, physiological distress.
    Stage 3 (ESI 3 vs 4-5): Moderate acuity & multi-resource lab/vital profile.
    Stage 4 (ESI 4 vs 5):   Low-acuity baseline + optional intake chief_complaint
                            (AHRQ ESI v4 Decision Point C: 1 vs 0 resources).
    """
    use_labs = feature_mode in ("t1_with_labs", "clinical_stage4_t1")
    use_stage4_text = feature_mode in ("clinical_stage4_t0", "clinical_stage4_t1")

    phys_ratios = ["shock_index", "mean_arterial_pressure", "pulse_pressure"]

    if stage == 1:
        cont = ["age"] + VITALS + (["hemoglobin", "inr"] if use_labs else [])
        log_cols = (["lactate", "troponin", "bnp", "wbc", "creatinine", "glucose"] if use_labs else [])
        derived = phys_ratios + ["vital_deviation_l2"]
        counts = ["news2_proxy_score", "qsofa_proxy_score", "danger_vital_count", "missing_vitals_count"] + (
            ["lab_abnormality_count", "critical_lab_flag"] if use_labs else []
        )
        flags = [
            "hypoxia_severe_flag", "hypotension_flag", "hypertension_crisis_flag",
            "tachycardia_severe_flag", "bradycardia_flag", "tachypnea_flag",
            "fever_or_hypothermia_flag", "severe_pain_flag", "spo2_missing",
        ] + (["troponin_missing", "bnp_missing"] if use_labs else [])
        temporal = []
        cats = ["sex"]
        text_col = None

    elif stage == 2:
        cont = ["age"] + VITALS + ([c for c in LABS if c not in LOG_LABS] if use_labs else [])
        log_cols = (list(LOG_LABS) if use_labs else [])
        derived = phys_ratios + ["vital_deviation_l2"]
        counts = ["news2_proxy_score", "qsofa_proxy_score", "danger_vital_count", "missing_vitals_count"] + (
            ["missing_labs_count", "lab_abnormality_count", "critical_lab_flag"] if use_labs else []
        )
        flags = list(ACUITY_FLAGS) + ["spo2_missing"] + (["troponin_missing", "bnp_missing"] if use_labs else [])
        temporal = list(TEMPORAL)
        cats = list(CATEGORICAL)
        text_col = None

    elif stage == 3:
        cont = ["age"] + VITALS + ([c for c in LABS if c not in LOG_LABS] if use_labs else [])
        log_cols = (list(LOG_LABS) if use_labs else [])
        derived = phys_ratios + ["vital_deviation_l2"]
        counts = ["news2_proxy_score", "danger_vital_count", "missing_vitals_count"] + (
            ["missing_labs_count", "lab_abnormality_count"] if use_labs else []
        )
        flags = ["hypoxia_moderate_flag", "fever_or_hypothermia_flag", "severe_pain_flag", "moderate_pain_flag", "spo2_missing"]
        temporal = list(TEMPORAL)
        cats = list(CATEGORICAL)
        text_col = None

    elif stage == 4:
        cont = ["age"] + VITALS + ([c for c in LABS if c not in LOG_LABS] if use_labs else [])
        log_cols = (list(LOG_LABS) if use_labs else [])
        derived = phys_ratios + ["vital_deviation_l2"]
        counts = ["missing_vitals_count"] + (["missing_labs_count", "lab_abnormality_count"] if use_labs else [])
        flags = ["moderate_pain_flag", "spo2_missing"]
        temporal = list(TEMPORAL)
        cats = list(CATEGORICAL)
        text_col = INTAKE_COMPLAINT_COL if use_stage4_text else None

    else:
        raise ValueError(f"Invalid ESI cascade stage: {stage}. Expected 1..4.")

    return {
        "continuous": cont,
        "log_labs": log_cols,
        "derived": derived,
        "counts": counts,
        "flags": flags,
        "temporal": temporal,
        "categorical": cats,
        "text": text_col,
    }


STAGE_DESCRIPTIONS = {
    1: {
        "name": "Tầng 1: Kiểm tra ESI 1 (Hồi sức ngay) vs ESI 2–5",
        "clinical_question": "Bệnh nhân có nguy kịch đe dọa tính mạng ngay lập tức không?",
        "focus": "SpO2 tụt nặng (<90%), huyết áp tụt/tăng kịch phát, mạch/thở cực đoan, NEWS2, qSOFA, độ lệch sinh hiệu L2, điểm đau cực đại.",
    },
    2: {
        "name": "Tầng 2: Kiểm tra ESI 2 (Nguy cơ cao) vs ESI 3–5",
        "clinical_question": "Bệnh nhân có tình trạng nguy cơ cao, đau nặng hoặc sinh hiệu vùng nguy hiểm không?",
        "focus": "Tổ hợp sinh hiệu nguy cơ cao, đau ≥7/10, sốt/hạ thân nhiệt, nhịp nhanh/thở nhanh, Shock Index, chỉ số cận lâm sàng cấp (T1).",
    },
    3: {
        "name": "Tầng 3: Kiểm tra ESI 3 (Cấp cứu ổn định) vs ESI 4–5",
        "clinical_question": "Bệnh nhân có bất thường mức trung bình và cần từ 2 nguồn lực y tế trở lên không?",
        "focus": "Sinh hiệu lệch nhẹ–vừa, đau trung bình (4–6/10), bất thường xét nghiệm (T1) và đặc điểm tiếp nhận.",
    },
    4: {
        "name": "Tầng 4: Phân tách ESI 4 (Ít khẩn cấp, 1 nguồn lực) vs ESI 5 (Không khẩn cấp, 0 nguồn lực)",
        "clinical_question": "Khi sinh hiệu đã hoàn toàn ổn định, ca khám cần 1 nguồn lực (ESI 4) hay 0 nguồn lực (ESI 5)?",
        "focus": "Sinh hiệu ổn định + Lý do khám tiếp nhận (TF-IDF ở chế độ Lâm sàng chuẩn AHRQ ESI v4).",
    },
}
