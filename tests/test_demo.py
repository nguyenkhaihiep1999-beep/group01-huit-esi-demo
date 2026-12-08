"""Demo inference, Streamlit UI, batch scoring and safety-guard tests."""

from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.inference import ARTIFACTS, predict_case, read_registry, validate_input
from fedmml_triage.config import BOUNDS, LABS, VITALS


def test_all_packaged_models_return_valid_probabilities_and_ordinal_traces():
    registry = read_registry()
    payload = registry["examples"][0]["input"]
    assert len(registry["models"]) == 8
    for model_id, rec in registry["models"].items():
        result = predict_case(payload, model_id)
        scores = list(result["scores"].values())
        assert np.isfinite(scores).all()
        assert sum(scores) == pytest.approx(1.0, abs=1e-5)
        assert result["predicted_esi"] in (1, 2, 3, 4, 5)
        assert result["expected_clinical_costs"]
        if rec.get("supports_cascade_trace"):
            assert result["cascade_trace"] is not None
            assert len(result["cascade_trace"]["steps"]) == 4


def test_missing_labs_use_the_saved_pipeline_and_scores_remain_finite():
    registry = read_registry()
    payload = dict(registry["examples"][0]["input"])
    payload.update({name: "" for name in LABS})
    result = predict_case(payload, registry["selected_model"])
    assert set(LABS) <= set(result["missing_fields"])
    assert np.isfinite(list(result["scores"].values())).all()
    assert sum(result["scores"].values()) == pytest.approx(1.0)
    assert result["probability_calibrated"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("esi_level", 5),
        ("clinical_notes", "target"),
        ("age", -1),
        ("age", 0),
        ("age", 17),
        ("age", 101),
        ("spo2", float("inf")),
        ("site_id", 2.5),
        ("arrival_timestamp", "2026-01-01T12:00:00+07:00"),
    ],
)
def test_invalid_or_forbidden_raw_inputs_are_rejected(field, value):
    registry = read_registry()
    payload = {**registry["examples"][0]["input"], field: value}
    with pytest.raises(ValueError):
        validate_input(payload)


def test_demo_rejects_absent_vitals_even_when_labs_are_present():
    payload = dict(read_registry()["examples"][0]["input"])
    payload.update({field: "" for field in VITALS})
    with pytest.raises(ValueError, match="đủ sáu sinh hiệu"):
        validate_input(payload)


def test_corruption_is_rejected_even_after_a_pipeline_was_cached(tmp_path):
    registry = read_registry()
    key = registry["selected_model"]
    for name in ["model_registry.json", "model_registry.sha256"]:
        shutil.copyfile(ARTIFACTS / name, tmp_path / name)
    model_path = tmp_path / registry["models"][key]["file"]
    model_path.parent.mkdir()
    shutil.copyfile(ARTIFACTS / registry["models"][key]["file"], model_path)
    predict_case(registry["examples"][0]["input"], key, tmp_path)
    with model_path.open("ab") as stream:
        stream.write(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        predict_case(registry["examples"][0]["input"], key, tmp_path)


def test_app_sample_prediction_and_changed_case_do_not_show_stale_results():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=30).run()
    assert not at.exception
    at.button(key="predict_example").click().run()
    assert not at.exception
    assert any(m.label == "ESI dự đoán" for m in at.metric)
    at.selectbox(key="example_id").set_value("train_esi_5").run()
    assert not any(m.label == "ESI dự đoán" for m in at.metric)
    at.button(key="predict_example").click().run()
    assert not at.exception
    expected = predict_case(read_registry()["examples"][4]["input"], read_registry()["selected_model"])
    assert [m.value for m in at.metric if m.label == "ESI dự đoán"] == [f"ESI {expected['predicted_esi']}"]


def test_app_manual_validation_reports_an_error_and_accepts_missing_labs():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=30).run()
    at.radio(key="input_mode").set_value("Nhập thủ công").run()
    assert not at.exception
    at.button(key="fill_manual_example").click().run()
    at.text_input(key="age").set_value("0")
    at.button(key="predict_manual").click().run()
    assert len(at.error) == 1
    assert not any(m.label == "ESI dự đoán" for m in at.metric)
    at.text_input(key="age").set_value("40")
    at.button(key="predict_manual").click().run()
    assert not at.exception and not at.error
    assert any(m.label == "ESI dự đoán" for m in at.metric)
    for field in VITALS:
        at.text_input(key=field).set_value("")
    at.button(key="predict_manual").click().run()
    assert len(at.error) == 1
    assert not any(m.label == "ESI dự đoán" for m in at.metric)


def test_app_toggle_comparison_recomputes_and_displays_table():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=30).run()
    at.checkbox(key="compare_models").uncheck().run()
    at.button(key="predict_example").click().run()
    assert not at.exception
    assert not any("So sánh trên cùng một ca" in m.value for m in at.markdown)

    at.checkbox(key="compare_models").check().run()
    assert not at.exception
    assert any("So sánh trên cùng một ca" in m.value for m in at.markdown)
    cmp_dfs = [df for df in at.dataframe if "ESI dự đoán" in getattr(df.value, "columns", [])]
    assert len(cmp_dfs) == 1
    assert len(cmp_dfs[0].value) == len(read_registry()["models"])


@pytest.mark.parametrize("predicted_esi", [1, 2, 3, 4, 5])
def test_emergency_report_uses_predicted_esi_and_clears_when_case_changes(monkeypatch, predicted_esi):
    from demo import inference

    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

    def predict_for_ui(payload, model_id):
        return {
            "model_id": model_id,
            "model_label": model_id,
            "predicted_esi": predicted_esi,
            "scores": {str(c): float(c == predicted_esi) for c in range(1, 6)},
            "missing_fields": [],
            "probability_calibrated": False,
        }

    monkeypatch.setattr(inference, "predict_case", predict_for_ui)
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=30).run()
    at.button(key="predict_example").click().run()
    assert not at.exception
    report = at.session_state["prediction"]["emergency_report"]
    displayed = [m.value for m in at.markdown if "Khuyến nghị theo ESI dự đoán" in m.value]
    if predicted_esi in [1, 2]:
        assert report["esi_level"] == predicted_esi
        assert len(displayed) == 1
    else:
        assert report is None
        assert not displayed
    at.selectbox(key="example_id").set_value("train_esi_3").run()
    assert not any("Khuyến nghị theo ESI dự đoán" in m.value for m in at.markdown)


@pytest.mark.parametrize("field", ["systolic_bp", "diastolic_bp", "heart_rate", "respiratory_rate", "temperature", "spo2"])
def test_each_core_vital_is_required(field):
    payload = {**read_registry()["examples"][2]["input"], field: ""}
    with pytest.raises(ValueError, match="đủ sáu sinh hiệu"):
        validate_input(payload)


@pytest.mark.parametrize("systolic,diastolic", [(64, 111), (80, 80)])
def test_inconsistent_blood_pressure_is_rejected(systolic, diastolic):
    payload = {**read_registry()["examples"][2]["input"], "systolic_bp": systolic, "diastolic_bp": diastolic}
    with pytest.raises(ValueError, match="tâm thu phải lớn hơn"):
        validate_input(payload)


def test_t0_lab_free_model_ignores_lab_values():
    payload = dict(read_registry()["examples"][2]["input"])
    empty = predict_case({**payload, **{field: "" for field in LABS}}, "ordinal_cascade_t0")
    altered = predict_case({**payload, **{field: sum(BOUNDS[field]) / 2 for field in LABS}}, "ordinal_cascade_t0")
    np.testing.assert_allclose(list(empty["scores"].values()), list(altered["scores"].values()), atol=1e-12)
    assert empty["predicted_esi"] == altered["predicted_esi"]
    assert not set(LABS) & set(empty["missing_fields"])
    assert set(LABS) <= set(empty["ignored_fields"])


def test_review_flags_close_scores_and_missing_labs():
    from demo.policy import assess_prediction

    result = {"scores": {"1": 0.0, "2": 0.0, "3": 0.01, "4": 0.51, "5": 0.48}, "missing_fields": []}
    record = {"uses_labs": False, "review_policy": {"minimum_margin": 0.04}}
    review = assess_prediction(result, record)
    assert review["status"] == "review_required"
    assert [value["esi_level"] for value in review["top_two"]] == [4, 5]


def test_manual_edit_after_sample_fill_clears_sample_labs_and_offers_t0():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
    at.radio(key="input_mode").set_value("Nhập thủ công").run()
    at.button(key="use_lab_free_model").click().run()
    assert at.selectbox(key="model_id").value == "ordinal_cascade_t0"
    at.button(key="fill_manual_example").click().run()
    assert any(at.text_input(key=field).value for field in LABS)
    at.text_input(key="heart_rate").set_value("101").run()
    assert all(at.text_input(key=field).value == "" for field in LABS)


def test_batch_template_and_forbidden_stripping():
    from demo.batch import read_batch_csv, score_batch, template_csv

    registry = read_registry()
    frame = read_batch_csv(template_csv(registry))
    assert len(frame) == len(registry["examples"])
    for model_id in registry["models"]:
        table, summary = score_batch(frame, model_id)
        assert summary["succeeded_rows"] == len(registry["examples"])
        assert summary["failed_rows"] == 0

    good = {
        **registry["examples"][0]["input"],
        "encounter_id": "ENC_OK",
        "patient_id": "SIM_1",
        "chief_complaint": "Chest pain",
        "clinical_notes": "leak",
        "esi_level": 1,
        "extra_note": "ignored",
    }
    bad = {
        **registry["examples"][1]["input"],
        "encounter_id": "ENC_BAD",
        "systolic_bp": 60,
        "diastolic_bp": 110,
    }
    csv_bytes = pd.DataFrame([good, bad]).to_csv(index=False, sep=";").encode("utf-8-sig")
    table, summary = score_batch(read_batch_csv(csv_bytes), "baseline_XGBoost")
    assert summary["succeeded_rows"] == 1 and summary["failed_rows"] == 1
    assert set(summary["stripped_columns"]) == {"encounter_id", "patient_id", "chief_complaint", "clinical_notes", "esi_level"}
    assert summary["ignored_columns"] == ["extra_note"]
