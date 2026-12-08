"""Order-aware classification models for ESI 1->5 emergency triage.

Implements two principled ordinal architectures contrasting with standard nominal
multi-class (`multi:softprob`):
  1. SequentialOrdinalCascade: 4-stage hierarchical cascade matching the AHRQ ESI v4/v5
     sequential screening workflow (check ESI 1 -> ESI 2 -> ESI 3 -> ESI 4 vs 5),
     with stage-specific physiological feature contracts and Chain-Rule probabilities.
  2. CumulativeOrdinalClassifier: Frank & Hall (2001) cumulative binary decomposition
     P(Y <= k | x) for k = 1..4 with Pool Adjacent Violators Algorithm (PAVA) L2
     monotone projection and Bayes minimum expected clinical cost decision making.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import CLASSES, SEED
from .metrics import CLINICAL_COST_MATRIX, compute_ordinal_metrics, expected_cost_decision
from .models import TrainQuantileClipper
from .stage_features import STAGE_DESCRIPTIONS, get_stage_feature_groups

# Canonical regularized XGBoost hyperparameters unified across production models
# and full-factorial ablations (no validation peeking during fit).
CANONICAL_XGB_PARAMS = {
    "n_estimators": 220,
    "max_depth": 4,
    "learning_rate": 0.05,
    "min_child_weight": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
    "reg_alpha": 0.2,
    "gamma": 0.5,
    "early_stopping_rounds": None,
}


def pava_monotone_increasing(matrix):
    """Exact Pool Adjacent Violators Algorithm (PAVA) row-wise L2 monotone projection.

    Projects each row v = [v_1, ..., v_m] onto the monotone cone
    v_1 <= v_2 <= ... <= v_m (unique Euclidean L2 projection, Barlow et al., 1972).
    """
    arr = np.asarray(matrix, dtype=float)
    single = arr.ndim == 1
    if single:
        arr = arr.reshape(1, -1)
    out = np.empty_like(arr, dtype=float)
    n_rows, m = arr.shape
    for i in range(n_rows):
        row = arr[i]
        # Stack of blocks: [weighted_sum, count]
        sums = []
        counts = []
        for val in row:
            sums.append(float(val))
            counts.append(1)
            while len(sums) >= 2 and (sums[-2] / counts[-2]) > (sums[-1] / counts[-1]):
                s_last = sums.pop()
                c_last = counts.pop()
                sums[-1] += s_last
                counts[-1] += c_last
        pos = 0
        for s, c in zip(sums, counts):
            mean_val = s / c
            out[i, pos : pos + c] = mean_val
            pos += c
    return out[0] if single else out


def _build_stage_preprocessor(stage, feature_mode="t1_with_labs"):
    """Build fold-fitted ColumnTransformer for a specific ESI ordinal stage."""
    spec = get_stage_feature_groups(stage, feature_mode)
    transformers = []

    if spec["continuous"]:
        transformers.append((
            "continuous",
            Pipeline([("clip", TrainQuantileClipper()), ("scale", StandardScaler())]),
            spec["continuous"],
        ))
    if spec["log_labs"]:
        transformers.append((
            "log_labs",
            Pipeline([
                ("clip", TrainQuantileClipper()),
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]),
            spec["log_labs"],
        ))
    if spec["derived"]:
        transformers.append((
            "derived",
            Pipeline([("clip", TrainQuantileClipper()), ("scale", StandardScaler())]),
            spec["derived"],
        ))
    if spec["counts"]:
        transformers.append(("counts", "passthrough", spec["counts"]))
    if spec["flags"]:
        transformers.append(("flags", "passthrough", spec["flags"]))
    if spec["temporal"]:
        transformers.append((
            "temporal",
            SimpleImputer(strategy="median", keep_empty_features=True),
            spec["temporal"],
        ))
    if spec["categorical"]:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            spec["categorical"],
        ))
    if spec["text"]:
        transformers.append((
            "complaint_tfidf",
            TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=2, max_features=200),
            spec["text"],
        ))

    return ColumnTransformer(transformers, remainder="drop")


def _stage_xgb_params(
    stage,
    random_state=SEED,
    n_estimators=CANONICAL_XGB_PARAMS["n_estimators"],
    learning_rate=CANONICAL_XGB_PARAMS["learning_rate"],
    max_depth=CANONICAL_XGB_PARAMS["max_depth"],
):
    """Regularized binary XGBoost configuration per stage to prevent overfitting."""
    depth = max_depth if stage != 4 else min(max_depth, 4)
    return dict(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_estimators=n_estimators,
        max_depth=depth,
        learning_rate=learning_rate,
        min_child_weight=CANONICAL_XGB_PARAMS["min_child_weight"] if stage < 4 else 10,
        subsample=CANONICAL_XGB_PARAMS["subsample"],
        colsample_bytree=CANONICAL_XGB_PARAMS["colsample_bytree"],
        reg_lambda=CANONICAL_XGB_PARAMS["reg_lambda"],
        reg_alpha=CANONICAL_XGB_PARAMS["reg_alpha"],
        gamma=CANONICAL_XGB_PARAMS["gamma"],
        n_jobs=4,
        random_state=random_state + stage,
        verbosity=0,
    )


def _chain_rule_probabilities(stage_probs):
    """Convert conditional stage probabilities q1..q4 into valid 5-class probabilities."""
    q1, q2, q3, q4 = [np.clip(np.asarray(q, dtype=float), 1e-7, 1.0 - 1e-7) for q in stage_probs]
    s1 = 1.0 - q1
    s2 = s1 * (1.0 - q2)
    s3 = s2 * (1.0 - q3)
    p = np.column_stack([q1, s1 * q2, s2 * q3, s3 * q4, s3 * (1.0 - q4)])
    p = np.clip(p, 0.0, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def cascade_predict_from_stage_probs(stage_probs, thresholds):
    """Sequential decision rule: check ESI 1 -> ESI 2 -> ESI 3 -> ESI 4 -> ESI 5."""
    q1, q2, q3, q4 = [np.asarray(q, dtype=float) for q in stage_probs]
    t1, t2, t3, t4 = [float(t) for t in thresholds]
    n = len(q1)
    pred = np.full(n, 5, dtype=int)
    decided = np.zeros(n, dtype=bool)

    m1 = q1 >= t1
    pred[m1] = 1
    decided |= m1

    m2 = (~decided) & (q2 >= t2)
    pred[m2] = 2
    decided |= m2

    m3 = (~decided) & (q3 >= t3)
    pred[m3] = 3
    decided |= m3

    m4 = (~decided) & (q4 >= t4)
    pred[m4] = 4
    return pred


def tune_cascade_thresholds(y_true, stage_probs, objective="ordinal_balanced"):
    """Coordinate search for sequential thresholds tau_1..tau_4 strictly on Train OOF."""
    y_true = np.asarray(y_true, dtype=int)
    thresholds = np.array([0.50, 0.50, 0.50, 0.50], dtype=float)
    grid = np.linspace(0.15, 0.85, 29)

    def eval_obj(taus):
        pred = cascade_predict_from_stage_probs(stage_probs, taus)
        cm = np.bincount(5 * (y_true - 1) + (pred - 1), minlength=25).reshape(5, 5)
        denom = cm.sum(axis=0) + cm.sum(axis=1)
        f1s = np.where(denom > 0, 2.0 * cm.diagonal() / np.maximum(denom, 1), 0.0)
        macro_f1 = float(np.mean(f1s))
        mean_cost = float(np.sum(cm * CLINICAL_COST_MATRIX)) / max(len(y_true), 1)
        if objective == "cost_sensitive":
            return -mean_cost + 0.15 * macro_f1
        ord_m = compute_ordinal_metrics(y_true, pred)
        return 0.55 * macro_f1 + 0.35 * ord_m["quadratic_weighted_kappa"] - 0.08 * mean_cost

    best_score = eval_obj(thresholds)
    for _ in range(3):
        improved = False
        for k in range(4):
            best_t = thresholds[k]
            for cand in grid:
                trial = thresholds.copy()
                trial[k] = cand
                sc = eval_obj(trial)
                if sc > best_score + 1e-9:
                    best_score = sc
                    best_t = cand
                    improved = True
            thresholds[k] = best_t
        if not improved:
            break
    return thresholds.tolist(), float(best_score)


def tune_cost_power(y_true, oof_probs, grid=(0.50, 0.75, 0.85, 1.00)):
    """Select Bayes cost compression exponent gamma strictly on Train OOF CV."""
    y_true = np.asarray(y_true, dtype=int)
    best_gamma = 1.0
    best_obj = -np.inf
    details = []
    for gamma in grid:
        cm_adj = np.power(CLINICAL_COST_MATRIX, float(gamma))
        pred = expected_cost_decision(oof_probs, cost_matrix=cm_adj)
        m = compute_ordinal_metrics(y_true, pred)
        # Minimize default clinical cost while preserving high QWK
        score = -m["mean_clinical_cost"] + 0.10 * m["quadratic_weighted_kappa"]
        details.append({
            "cost_power": float(gamma),
            "oof_mean_clinical_cost": m["mean_clinical_cost"],
            "oof_qwk": m["quadratic_weighted_kappa"],
            "score": float(score),
        })
        if score > best_obj + 1e-12:
            best_obj = score
            best_gamma = float(gamma)
    return best_gamma, details


class SequentialOrdinalCascade(ClassifierMixin, BaseEstimator):
    """4-stage sequential emergency triage classifier (ESI 1 -> 2 -> 3 -> 4 -> 5).

    Each stage k is trained strictly on encounters reaching stage k (Y >= k) using
    stage-specific features, solving the conditional binary decision:
      Stage 1: Y == 1 vs Y >= 2  (Immediate resuscitation)
      Stage 2: Y == 2 vs Y >= 3  (High-risk emergent)
      Stage 3: Y == 3 vs Y >= 4  (Urgent, >=2 resources)
      Stage 4: Y == 4 vs Y == 5  (1 resource vs 0 resources)
    """

    def __init__(
        self,
        feature_mode="t1_with_labs",
        thresholds=(0.5, 0.5, 0.5, 0.5),
        decision_mode="sequential",
        n_estimators=CANONICAL_XGB_PARAMS["n_estimators"],
        max_depth=CANONICAL_XGB_PARAMS["max_depth"],
        learning_rate=CANONICAL_XGB_PARAMS["learning_rate"],
        early_stopping_rounds=None,
        random_state=SEED,
    ):
        self.feature_mode = feature_mode
        self.thresholds = thresholds
        self.decision_mode = decision_mode
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def fit(self, X, y, eval_set=None):
        y = np.asarray(y, dtype=int)
        self.classes_ = np.asarray(CLASSES)
        self.stages_ = {}
        self.training_history_ = {}
        self.stage_feature_counts_ = {}

        X_val_all, y_val_all = (eval_set if eval_set is not None else (None, None))
        if y_val_all is not None:
            y_val_all = np.asarray(y_val_all, dtype=int)

        for stage in (1, 2, 3, 4):
            mask = y >= stage
            X_sub = X.iloc[mask]
            y_bin = (y[mask] == stage).astype(int)

            pos = int(np.sum(y_bin == 1))
            neg = int(np.sum(y_bin == 0))
            spw = float(neg / max(pos, 1)) if stage in (1, 2, 4) else 1.0
            if stage == 1:
                spw = min(spw, 12.0)
            elif stage == 4:
                spw = min(spw, 1.0)

            prep = _build_stage_preprocessor(stage, self.feature_mode)
            Xt = prep.fit_transform(X_sub)
            self.stage_feature_counts_[stage] = int(Xt.shape[1])

            params = _stage_xgb_params(
                stage,
                random_state=self.random_state,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
            )
            if stage == 4:
                sample_w = np.where(y_bin == 0, float(pos / max(neg, 1)), 1.0)
                params["scale_pos_weight"] = 1.0
            else:
                sample_w = None
                params["scale_pos_weight"] = spw

            if self.early_stopping_rounds and X_val_all is not None:
                params["early_stopping_rounds"] = self.early_stopping_rounds

            clf = XGBClassifier(**params)
            if X_val_all is not None:
                vmask = y_val_all >= stage
                Xv = prep.transform(X_val_all.iloc[vmask])
                yv_bin = (y_val_all[vmask] == stage).astype(int)
                clf.fit(
                    Xt,
                    y_bin,
                    sample_weight=sample_w,
                    eval_set=[(Xt, y_bin), (Xv, yv_bin)],
                    verbose=False,
                )
                hist = clf.evals_result()
                self.training_history_[stage] = {
                    "train_logloss": [float(v) for v in hist["validation_0"]["logloss"]],
                    "val_logloss": [float(v) for v in hist["validation_1"]["logloss"]],
                    "best_iteration": int(getattr(clf, "best_iteration", len(hist["validation_0"]["logloss"]) - 1)),
                }
            else:
                clf.fit(Xt, y_bin, sample_weight=sample_w, verbose=False)

            self.stages_[stage] = (prep, clf)

        return self

    def predict_stage_probabilities(self, X):
        """Return list [q1, q2, q3, q4] of conditional probabilities at each stage."""
        probs = []
        for stage in (1, 2, 3, 4):
            prep, clf = self.stages_[stage]
            Xt = prep.transform(X)
            q = clf.predict_proba(Xt)[:, 1]
            probs.append(q)
        return probs

    def predict_proba(self, X):
        return _chain_rule_probabilities(self.predict_stage_probabilities(X))

    def predict(self, X):
        if self.decision_mode == "expected_cost":
            return expected_cost_decision(self.predict_proba(X))
        if self.decision_mode == "argmax":
            return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        return cascade_predict_from_stage_probs(self.predict_stage_probabilities(X), self.thresholds)

    def trace_single(self, X_row):
        """Return transparent step-by-step ESI 1 -> 5 sequential audit for 1 patient."""
        stage_probs = [float(q[0]) for q in self.predict_stage_probabilities(X_row)]
        probs_5 = self.predict_proba(X_row)[0]
        final_esi = int(self.predict(X_row)[0])

        row_dict = X_row.iloc[0].to_dict()
        steps = []
        stopped = False
        for idx, stage in enumerate((1, 2, 3, 4)):
            q = stage_probs[idx]
            tau = float(self.thresholds[idx])
            matched = (not stopped) and (q >= tau)
            if stopped:
                status = "skipped"
                verdict = f"Không cần xét (đã chốt ESI {final_esi} ở tầng trước)"
            elif matched:
                status = "matched"
                verdict = f"KHỚP ESI {stage} (P = {q*100:.1f}% >= ngưỡng {tau*100:.1f}%) -> DỪNG & CHỐT ESI {stage}"
                stopped = True
            elif stage < 4:
                status = "passed"
                verdict = f"Không khớp ESI {stage} (P = {q*100:.1f}% < ngưỡng {tau*100:.1f}%) -> Chuyển sang Tầng {stage+1}"
            else:
                status = "fallback_esi5"
                verdict = f"Không khớp ESI 4 (P = {q*100:.1f}% < ngưỡng {tau*100:.1f}%) -> CHỐT ESI 5"
                stopped = True

            signals = _summarize_stage_signals(stage, row_dict, self.feature_mode)
            steps.append({
                "stage": stage,
                "name": STAGE_DESCRIPTIONS[stage]["name"],
                "clinical_question": STAGE_DESCRIPTIONS[stage]["clinical_question"],
                "probability": q,
                "threshold": tau,
                "status": status,
                "verdict": verdict,
                "feature_count": self.stage_feature_counts_.get(stage, 0),
                "signals": signals,
            })

        return {
            "predicted_esi": final_esi,
            "probabilities": {str(c): float(probs_5[i]) for i, c in enumerate(CLASSES)},
            "expected_clinical_costs": {
                str(c): float(np.dot(probs_5, CLINICAL_COST_MATRIX[:, i]))
                for i, c in enumerate(CLASSES)
            },
            "steps": steps,
        }


def _summarize_stage_signals(stage, row, feature_mode):
    """Extract concise human-readable physiological/clinical signals observed at a stage."""
    signals = []

    def _valid(key):
        v = row.get(key)
        return v is not None and not (isinstance(v, float) and np.isnan(v))

    if stage == 1:
        if _valid("spo2"):
            signals.append(f"SpO2 = {row['spo2']:.1f}%{' (Nguy kịch <90%)' if row['spo2'] < 90 else ''}")
        if _valid("systolic_bp") and _valid("diastolic_bp"):
            signals.append(f"Huyết áp = {row['systolic_bp']:.0f}/{row['diastolic_bp']:.0f} mmHg")
        if _valid("heart_rate"):
            signals.append(f"Mạch = {row['heart_rate']:.0f} l/p")
        if _valid("news2_proxy_score"):
            signals.append(f"Điểm cảnh báo NEWS2 = {row['news2_proxy_score']:.0f}")
        if _valid("pain_score"):
            signals.append(f"Điểm đau = {row['pain_score']:.0f}/10")
    elif stage == 2:
        if _valid("pain_score"):
            signals.append(f"Điểm đau = {row['pain_score']:.0f}/10")
        if _valid("respiratory_rate"):
            signals.append(f"Nhịp thở = {row['respiratory_rate']:.0f} l/p")
        if _valid("temperature"):
            signals.append(f"Nhiệt độ = {row['temperature']:.1f}°C")
        if _valid("shock_index"):
            signals.append(f"Shock Index = {row['shock_index']:.2f}")
        if _valid("danger_vital_count"):
            signals.append(f"Số sinh hiệu vùng nguy hiểm = {row['danger_vital_count']:.0f}")
    elif stage == 3:
        if _valid("vital_deviation_l2"):
            signals.append(f"Độ lệch sinh hiệu L2 = {row['vital_deviation_l2']:.2f}")
        if _valid("pain_score"):
            signals.append(f"Điểm đau = {row['pain_score']:.0f}/10")
        if "t1" in feature_mode and _valid("lab_abnormality_count"):
            signals.append(f"Số xét nghiệm bất thường = {row['lab_abnormality_count']:.0f}")
    elif stage == 4:
        if "clinical_stage4" in feature_mode and row.get("chief_complaint"):
            signals.append(f"Lý do khám tiếp nhận: \"{row['chief_complaint']}\"")
        else:
            signals.append("Không có văn bản lý do khám (chỉ dựa trên sinh hiệu ổn định)")
        if _valid("pain_score"):
            signals.append(f"Điểm đau = {row['pain_score']:.0f}/10")
    return signals


class CumulativeOrdinalClassifier(ClassifierMixin, BaseEstimator):
    """Frank & Hall (2001) cumulative ordinal classifier with PAVA & asymmetric cost decision.

    Fits K - 1 = 4 binary classifiers estimating cumulative probabilities:
        f_k(x) = P(Y <= k | x),  k in {1, 2, 3, 4}
    Enforces monotonicity 0 < f_1 <= f_2 <= f_3 <= f_4 < 1 via exact PAVA L2 projection,
    recovers class probabilities p_k = f_k - f_{k-1}, and supports Bayes minimum expected
    clinical cost decision under C[i, j]**cost_power.
    """

    def __init__(
        self,
        feature_mode="t1_with_labs",
        decision_mode="expected_cost",
        cost_power=1.0,
        n_estimators=CANONICAL_XGB_PARAMS["n_estimators"],
        max_depth=CANONICAL_XGB_PARAMS["max_depth"],
        learning_rate=CANONICAL_XGB_PARAMS["learning_rate"],
        early_stopping_rounds=None,
        random_state=SEED,
    ):
        self.feature_mode = feature_mode
        self.decision_mode = decision_mode
        self.cost_power = cost_power
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def fit(self, X, y, eval_set=None):
        y = np.asarray(y, dtype=int)
        self.classes_ = np.asarray(CLASSES)
        self.prep_ = _build_stage_preprocessor(2, self.feature_mode)
        Xt = self.prep_.fit_transform(X)

        X_val, y_val = (eval_set if eval_set is not None else (None, None))
        Xv = self.prep_.transform(X_val) if X_val is not None else None
        if y_val is not None:
            y_val = np.asarray(y_val, dtype=int)

        self.models_ = {}
        self.training_history_ = {}
        for k in (1, 2, 3, 4):
            yk = (y <= k).astype(int)
            params = _stage_xgb_params(
                k,
                random_state=self.random_state + 100,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
            )
            params["scale_pos_weight"] = 1.0
            if self.early_stopping_rounds and Xv is not None:
                params["early_stopping_rounds"] = self.early_stopping_rounds
            clf = XGBClassifier(**params)
            if Xv is not None:
                yvk = (y_val <= k).astype(int)
                clf.fit(Xt, yk, eval_set=[(Xt, yk), (Xv, yvk)], verbose=False)
                hist = clf.evals_result()
                self.training_history_[k] = {
                    "train_logloss": [float(v) for v in hist["validation_0"]["logloss"]],
                    "val_logloss": [float(v) for v in hist["validation_1"]["logloss"]],
                }
            else:
                clf.fit(Xt, yk, verbose=False)
            self.models_[k] = clf
        return self

    def predict_cumulative(self, X):
        Xt = self.prep_.transform(X)
        raw = np.column_stack([self.models_[k].predict_proba(Xt)[:, 1] for k in (1, 2, 3, 4)])
        clipped = np.clip(raw, 1e-7, 1.0 - 1e-7)
        # Exact PAVA L2 monotone projection: 0 < f_1 <= f_2 <= f_3 <= f_4 < 1
        return pava_monotone_increasing(clipped)

    def predict_proba(self, X):
        cum = self.predict_cumulative(X)
        p1 = cum[:, 0]
        p2 = np.maximum(0.0, cum[:, 1] - cum[:, 0])
        p3 = np.maximum(0.0, cum[:, 2] - cum[:, 1])
        p4 = np.maximum(0.0, cum[:, 3] - cum[:, 2])
        p5 = np.maximum(0.0, 1.0 - cum[:, 3])
        probs = np.column_stack([p1, p2, p3, p4, p5])
        probs = np.clip(probs, 1e-9, 1.0)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, X):
        probs = self.predict_proba(X)
        if self.decision_mode == "expected_cost":
            cm_adj = np.power(CLINICAL_COST_MATRIX, self.cost_power)
            return expected_cost_decision(probs, cost_matrix=cm_adj)
        return self.classes_[np.argmax(probs, axis=1)]


class IsotonicCalibratedClassifier(ClassifierMixin, BaseEstimator):
    """Per-class OOF Isotonic Calibration (Zadrozny & Elkan, 2002) over a fitted base model."""

    def __init__(self, base_estimator, calibrators, decision_mode="expected_cost", cost_power=1.0):
        self.base_estimator = base_estimator
        self.calibrators = calibrators
        self.decision_mode = decision_mode
        self.cost_power = cost_power

    @property
    def classes_(self):
        return np.asarray(CLASSES)

    def __sklearn_is_fitted__(self):
        return True

    @classmethod
    def fit_from_oof(cls, fitted_base, oof_probs, y_true, decision_mode="expected_cost", cost_power=1.0):
        y_true = np.asarray(y_true, dtype=int)
        oof = np.asarray(oof_probs, dtype=float)
        cals = []
        for idx, c in enumerate(CLASSES):
            iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
            iso.fit(oof[:, idx], (y_true == c).astype(float))
            cals.append(iso)
        return cls(fitted_base, cals, decision_mode=decision_mode, cost_power=cost_power)

    def predict_proba(self, X):
        raw = self.base_estimator.predict_proba(X)
        cal = np.column_stack([iso.predict(raw[:, idx]) for idx, iso in enumerate(self.calibrators)])
        cal = np.clip(cal, 1e-9, 1.0)
        return cal / cal.sum(axis=1, keepdims=True)

    def predict(self, X):
        probs = self.predict_proba(X)
        if self.decision_mode == "expected_cost":
            cm_adj = np.power(CLINICAL_COST_MATRIX, self.cost_power)
            return expected_cost_decision(probs, cost_matrix=cm_adj)
        return self.classes_[np.argmax(probs, axis=1)]


def oof_cascade_stage_probs(estimator_template, X, y, folds):
    """Generate out-of-fold conditional stage probabilities strictly inside train folds."""
    n = len(y)
    oof_stages = [np.full(n, np.nan, dtype=float) for _ in range(4)]
    for fit_idx, val_idx in folds:
        m = clone(estimator_template).fit(X.iloc[fit_idx], y[fit_idx])
        qs = m.predict_stage_probabilities(X.iloc[val_idx])
        for k in range(4):
            oof_stages[k][val_idx] = qs[k]
    return oof_stages


def oof_cumulative_probs(estimator_template, X, y, folds):
    """Generate out-of-fold 5-class probabilities for CumulativeOrdinalClassifier strictly inside train folds."""
    n = len(y)
    oof = np.full((n, len(CLASSES)), np.nan, dtype=float)
    for fit_idx, val_idx in folds:
        m = clone(estimator_template).fit(X.iloc[fit_idx], y[fit_idx])
        oof[val_idx] = m.predict_proba(X.iloc[val_idx])
    return oof
