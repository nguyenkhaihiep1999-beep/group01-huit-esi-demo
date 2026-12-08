"""Audit the lab-free study using train/validation only."""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.inference import read_registry
from fedmml_triage.config import LABS, TARGET
from fedmml_triage.data import make_features
from fedmml_triage.io import read_json, sha256
from fedmml_triage.metrics import evaluate_predictions
from evaluate_demo_updates import LAB_DEPENDENT, eligible, margin_policy, undertriage


def main():
    receipt = read_json(ROOT / "outputs/latest_demo_review.json")
    out = ROOT / receipt["directory"]
    assert sha256(out / "report.json") == receipt["report_sha256"]
    assert sha256(out / "protocol.json") == receipt["protocol_sha256"]
    report = read_json(out / "report.json")
    identity = report["identity"]
    assert identity == read_json(out / "protocol.json")
    assert sha256(ROOT / "tools/evaluate_demo_updates.py") == identity["script_sha256"]
    for name in ["train", "validation"]:
        assert sha256(ROOT / f"data/processed/{name}.csv") == identity[f"{name}_sha256"]
    train = pd.read_csv(ROOT / "data/processed/train.csv")
    validation = pd.read_csv(ROOT / "data/processed/validation.csv")
    assert not set(train.patient_id) & set(validation.patient_id)
    usable = validation.loc[eligible(validation)]
    X_train, X_val = make_features(train), make_features(usable)
    y_val = usable[TARGET].to_numpy()
    registry = read_registry()
    for key, record in report["candidates"].items():
        assert sha256(out / record["artifact"]["file"]) == record["artifact"]["sha256"]
        fitted = joblib.load(out / record["artifact"]["file"])
        for branch_name, branch_transformer, branch_cols in fitted.named_steps["preprocessor"].transformers_:
            if branch_transformer != "drop" and isinstance(branch_cols, list):
                assert not set(branch_cols) & LAB_DEPENDENT, f"Lab column leaked into {branch_name}: {branch_cols}"
        _, steps, columns = next(item for item in fitted.named_steps["preprocessor"].transformers_ if item[0] == "continuous")
        values = X_train[columns].to_numpy(dtype=float)
        clipper = steps.named_steps["outlier"]
        expected = np.nanquantile(values, [clipper.lower, clipper.upper], axis=0)
        np.testing.assert_allclose(clipper.lower_, expected[0], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(clipper.upper_, expected[1], atol=1e-12, rtol=1e-12)
        if "imputer" in steps.named_steps:
            medians = np.nanmedian(np.clip(values, clipper.lower_, clipper.upper_), axis=0)
            np.testing.assert_allclose(steps.named_steps["imputer"].statistics_, medians, atol=1e-12, rtol=1e-12)
        with np.load(out / f"{key}_no_labs_validation.npz") as data:
            np.testing.assert_array_equal(data["y_true"], y_val)
            np.testing.assert_allclose(data["probabilities"], fitted.predict_proba(X_val), atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(data["y_pred"], fitted.predict(X_val))
            metrics = {**evaluate_predictions(data["y_true"], data["y_pred"], data["probabilities"]),
                       **undertriage(data["y_true"], data["y_pred"])}
            assert metrics == record["validation_metrics"]
        print(f"PASS {key}: train-only preprocessing, model hashes, validation predictions and lab-free audit")
    for key, expected_hash in identity["model_hashes"].items():
        source = ROOT / "demo/artifacts" / registry["models"][key]["file"]
        assert sha256(source) == expected_hash
        frozen = joblib.load(source)
        actual = margin_policy(y_val, frozen.predict(X_val), frozen.predict_proba(X_val))
        assert actual["minimum_margin"] == report["review_policies"][key]["minimum_margin"]
        assert actual["coverage"] == report["review_policies"][key]["coverage"]
        print(f"PASS review margin: {key}")
    reference = report["masked_reference"]
    eligible_keys = [
        key for key, item in report["candidates"].items()
        if (item["validation_metrics"]["severe_undertriage_rate"] <= reference["severe_undertriage_rate"]
            and item["validation_metrics"]["macro_f1"] >= reference["macro_f1"] - 0.005
            and all(item["validation_metrics"]["per_class"][str(c)]["recall"] >= reference["per_class"][str(c)]["recall"] - 0.01 for c in [1, 2]))
    ]
    pool = eligible_keys if eligible_keys else list(report["candidates"])
    selected = min(pool, key=lambda key: (
        report["candidates"][key]["validation_metrics"]["severe_undertriage_rate"],
        -report["candidates"][key]["validation_metrics"]["macro_f1"],
        -report["candidates"][key]["validation_metrics"]["macro_recall"], key))
    assert selected == report["selected_template"]
    selected_model = joblib.load(out / report["selected_candidate"]["artifact"]["file"])
    actual = margin_policy(y_val, selected_model.predict(X_val), selected_model.predict_proba(X_val))
    assert actual["minimum_margin"] == report["review_policies"]["triage_without_labs"]["minimum_margin"]
    assert not report["test_opened"] and not report["new_independent_test_available"]
    print("PASS: validation-only selection and all review thresholds; historical test not opened")


if __name__ == "__main__":
    main()
