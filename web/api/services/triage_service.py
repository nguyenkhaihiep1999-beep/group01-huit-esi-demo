"""Read-only inference, ordinal audit and experiment summary services."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from demo.batch import MAX_BATCH_BYTES, read_batch_csv, score_rows
from demo.inference import ARTIFACTS, INPUT_FIELDS, _load_verified, predict_case, read_registry, verify_model
from demo.policy import CORE_VITALS, LAB_FIELDS, VITAL_NAMES, assess_prediction
from demo.reporting import emergency_report
from fedmml_triage.config import BOUNDS, CATEGORICAL, CLASSES, CONTINUOUS, FORBIDDEN, LABS, MODEL_FEATURES, VITALS

FIELD_LABELS = {
    "age": "Tuổi",
    "sex": "Giới tính",
    "country": "Quốc gia",
    "site_id": "Cơ sở",
    "arrival_timestamp": "Thời điểm tiếp nhận",
    "chief_complaint": "Lý do khám tiếp nhận (Tầng 4)",
    "systolic_bp": "Huyết áp tâm thu (mmHg)",
    "diastolic_bp": "Huyết áp tâm trương (mmHg)",
    "heart_rate": "Nhịp tim (lần/phút)",
    "respiratory_rate": "Nhịp thở (lần/phút)",
    "temperature": "Nhiệt độ (°C)",
    "spo2": "SpO₂ (%)",
    "pain_score": "Điểm đau (0–10)",
    "wbc": "WBC",
    "hemoglobin": "Hemoglobin",
    "platelet_count": "Tiểu cầu",
    "sodium": "Natri",
    "potassium": "Kali",
    "creatinine": "Creatinine",
    "glucose": "Glucose",
    "troponin": "Troponin",
    "bnp": "BNP",
    "lactate": "Lactate",
    "inr": "INR",
}

MAX_BATCH_ROWS = 500


def _read_optional_json(rel_path: str) -> Optional[dict[str, Any]]:
    path = ROOT / rel_path
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def format_validation_error(exc: Exception) -> str:
    message = str(exc)
    for field, label in FIELD_LABELS.items():
        if message.startswith(field + ":"):
            message = label + message[len(field):]
            break
    return message.replace("giá trị hợp lệ của schema nằm trong", "vui lòng nhập giá trị trong khoảng")


def model_display_name(model_id: str, fallback: str) -> str:
    return fallback


def verify_startup(artifacts: Path = ARTIFACTS) -> dict[str, Any]:
    registry = read_registry(artifacts)
    verified_models = []
    for model_id in registry["models"]:
        path, record = verify_model(registry, model_id, artifacts)
        # Smoke-load verified pipeline at startup to fail-fast on pickle/runtime mismatch.
        _load_verified(str(path), record["sha256"])
        verified_models.append({
            "model_id": model_id,
            "label": record["label"],
            "algorithm": record["algorithm"],
            "model_role": record.get("model_role", ""),
            "is_ordinal": bool(record.get("is_ordinal", False)),
            "uses_labs": bool(record.get("uses_labs", True)),
            "uses_complaint_stage4": bool(record.get("uses_complaint_stage4", False)),
            "selected_on_validation": bool(record.get("selected_on_validation", False)),
            "is_demo_default": bool(record.get("is_demo_default", model_id == registry["selected_model"])),
            "file": record["file"],
            "sha256": record["sha256"],
            "size_bytes": path.stat().st_size,
            "verified": True,
        })
    return {
        "status": "ok",
        "demo_version": registry.get("demo_version", "2.5.0"),
        "dataset": registry["dataset"],
        "selected_model": registry["selected_model"],
        "cost_optimal_model": registry.get("cost_optimal_model"),
        "runtime_versions": registry["runtime_versions"],
        "provenance": registry["provenance"],
        "models_verified_count": len(verified_models),
        "startup_sha256_ok": True,
        "verified_models": verified_models,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def get_registry_payload(artifacts: Path = ARTIFACTS) -> dict[str, Any]:
    registry = read_registry(artifacts)
    models = {}
    for model_id, record in registry["models"].items():
        models[model_id] = {
            "model_id": model_id,
            "label": record["label"],
            "algorithm": record["algorithm"],
            "strategy": record["strategy"],
            "is_ordinal": bool(record.get("is_ordinal", False)),
            "supports_cascade_trace": bool(record.get("supports_cascade_trace", False)),
            "uses_labs": bool(record.get("uses_labs", True)),
            "uses_complaint_stage4": bool(record.get("uses_complaint_stage4", False)),
            "selected_on_validation": bool(record.get("selected_on_validation", False)),
            "sha256": record["sha256"],
            "file": record["file"],
            "has_test_metrics": record.get("test_metrics") is not None,
            "review_policy": record.get("review_policy"),
        }
    return {
        "demo_version": registry.get("demo_version", "3.0-ordinal"),
        "dataset": registry["dataset"],
        "classes": registry["classes"],
        "selected_model": registry["selected_model"],
        "runtime_versions": registry["runtime_versions"],
        "provenance": registry["provenance"],
        "test_rows": registry["test_rows"],
        "test_patients": registry["test_patients"],
        "independent_2023_test_rows": registry.get("independent_2023_test_rows"),
        "independent_2023_test_patients": registry.get("independent_2023_test_patients"),
        "models": models,
        "examples": registry["examples"],
        "categories": registry["categories"],
        "known_complaints": registry.get("known_complaints", []),
        "training_ranges": registry["training_ranges"],
        "schema": {
            "core_vitals": list(CORE_VITALS),
            "vitals": list(VITALS),
            "labs": list(LABS),
            "categorical": list(CATEGORICAL),
            "input_fields": list(INPUT_FIELDS),
            "model_features": list(MODEL_FEATURES),
            "model_feature_count": len(MODEL_FEATURES),
            "encoded_feature_count": 46,
            "forbidden_columns": list(FORBIDDEN),
            "bounds": {k: list(v) for k, v in BOUNDS.items()},
            "field_labels": FIELD_LABELS,
            "vital_names": VITAL_NAMES,
        },
    }


def predict_single(model_id: str, payload: dict[str, Any], artifacts: Path = ARTIFACTS) -> dict[str, Any]:
    registry = read_registry(artifacts)
    if model_id not in registry["models"]:
        raise ValueError("Mô hình không có trong gói demo.")
    result = predict_case(payload, model_id, artifacts)
    record = registry["models"][model_id]
    review = assess_prediction(result, record)
    report = emergency_report(result["predicted_esi"])
    return {
        "model_id": result["model_id"],
        "model_label": record["label"],
        "is_ordinal": bool(record.get("is_ordinal", False)),
        "uses_labs": bool(record.get("uses_labs", True)),
        "uses_complaint_stage4": bool(record.get("uses_complaint_stage4", False)),
        "predicted_esi": result["predicted_esi"],
        "scores": result["scores"],
        "expected_clinical_costs": result.get("expected_clinical_costs", {}),
        "cascade_trace": result.get("cascade_trace"),
        "missing_fields": result["missing_fields"],
        "ignored_fields": result["ignored_fields"],
        "out_of_training_range_fields": result["out_of_training_range_fields"],
        "probability_calibrated": result["probability_calibrated"],
        "review": review,
        "emergency_report": report,
        "payload": dict(payload),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "demo_version": registry.get("demo_version", "3.0-ordinal"),
    }


def predict_compare(primary_model_id: str, payload: dict[str, Any], artifacts: Path = ARTIFACTS) -> dict[str, Any]:
    registry = read_registry(artifacts)
    if primary_model_id not in registry["models"]:
        raise ValueError("Mô hình chính không có trong gói demo.")
    keys = list(registry["models"])
    primary = predict_single(primary_model_id, payload, artifacts)
    comparisons = [primary if key == primary_model_id else predict_single(key, payload, artifacts) for key in keys]
    counts = Counter(item["predicted_esi"] for item in comparisons)
    consensus_esi, agreement_count = min(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    return {
        "primary": primary,
        "comparisons": comparisons,
        "consensus": {
            "consensus_esi": int(consensus_esi),
            "agreement_count": int(agreement_count),
            "total_models": len(comparisons),
            "unanimous": agreement_count == len(comparisons),
        },
        "created_at_utc": primary["created_at_utc"],
        "demo_version": primary["demo_version"],
    }


def _severe_breakdown(cm: list[list[int]]) -> dict[str, int]:
    severe_rows = int(sum(sum(row) for row in cm[:2]))
    severe_to_3_5 = int(sum(sum(row[2:]) for row in cm[:2]))
    severe_to_4_5 = int(sum(sum(row[3:]) for row in cm[:2]))
    return {
        "severe_rows": severe_rows,
        "severe_to_3_5": severe_to_3_5,
        "severe_to_4_5": severe_to_4_5,
    }


def get_experiments_summary(artifacts: Path = ARTIFACTS) -> dict[str, Any]:
    registry = read_registry(artifacts)
    v3_summary = _read_optional_json("outputs/v3_ordinal/summary_v3.json")
    latest_stab = _read_optional_json("outputs/latest_stability.json")
    stab = _read_optional_json(f"{latest_stab['directory']}/summary.json") if latest_stab else None
    latest_spec = _read_optional_json("outputs/latest_specialist_45.json")
    raw_spec = _read_optional_json(f"{latest_spec['directory']}/report.json") if latest_spec else None
    latest_lab = _read_optional_json("outputs/latest_demo_review.json")
    raw_lab = _read_optional_json(f"{latest_lab['directory']}/report.json") if latest_lab else None
    prep = _read_optional_json("outputs/reports/preprocessing.json")

    spec = None
    if raw_spec:
        bvm = raw_spec.get("base_validation_metrics", {})
        bpc = bvm.get("per_class", {})
        cands = {}
        for cname, cdata in raw_spec.get("candidates", {}).items():
            cvm = cdata.get("validation_metrics", {})
            cpc = cvm.get("per_class", {})
            b45 = cdata.get("binary_45_validation", {})
            cands[cname] = {
                "binary_roc_auc_val": float(b45.get("binary_roc_auc", 0.5)),
                "val_macro_f1": float(cvm.get("macro_f1", 0.0)),
                "val_f1_esi_4": float(cpc.get("4", {}).get("f1-score", 0.0)),
                "val_f1_esi_5": float(cpc.get("5", {}).get("f1-score", 0.0)),
                "val_recall_esi_5": float(cpc.get("5", {}).get("recall", 0.0)),
                "eligible_for_promotion": bool(cdata.get("eligible_for_promotion", False)),
            }
        spec = {
            "study_id": raw_spec.get("study_id"),
            "base_binary_45_auc_validation": float(raw_spec.get("base_binary_45_auc_validation", 0.5)),
            "base_validation_metrics": {
                "macro_f1": float(bvm.get("macro_f1", 0.0)),
                "f1_esi_4": float(bpc.get("4", {}).get("f1-score", 0.0)),
                "f1_esi_5": float(bpc.get("5", {}).get("f1-score", 0.0)),
                "recall_esi_5": float(bpc.get("5", {}).get("recall", 0.0)),
            },
            "candidates": cands,
            "promoted_on_validation": bool(raw_spec.get("promoted_on_validation", False)),
        }

    lab_free = None
    if raw_lab:
        sel = raw_lab.get("selected_candidate", {})
        sel_vm = sel.get("validation_metrics", {})
        sel_cm = sel_vm.get("confusion_matrix", [[0] * 5 for _ in range(5)])
        lab_free = {
            "study_id": raw_lab.get("study_id"),
            "validation_rows": int(raw_lab.get("validation_rows", 0)),
            "all_validation_rows": int(raw_lab.get("all_validation_rows", 0)),
            "excluded_validation_rows": int(raw_lab.get("excluded_validation_rows", 0)),
            "selected_template": raw_lab.get("selected_template"),
            "masked_reference": raw_lab.get("masked_reference", {}),
            "promoted_model": {
                "label": f"{sel.get('algorithm', 'XGBoost')} không xét nghiệm",
                "validation_metrics": sel_vm,
                "severe_audit": _severe_breakdown(sel_cm),
            },
            "candidates": raw_lab.get("candidates", {}),
        }

    historical_models = []
    for model_id, record in registry["models"].items():
        if record.get("test_metrics") is None:
            continue
        cm = record["test_metrics"]["confusion_matrix"]
        historical_models.append({
            "model_id": model_id,
            "label": record["label"],
            "algorithm": record["algorithm"],
            "is_ordinal": bool(record.get("is_ordinal", False)),
            "selected_on_validation": bool(record.get("selected_on_validation", False)),
            "sha256": record["sha256"],
            "test_metrics": record["test_metrics"],
            "independent_2023_metrics": record.get("independent_2023_metrics"),
            "validation_metrics": record["validation_metrics"],
            "severe_audit": _severe_breakdown(cm),
        })

    return {
        "demo_version": registry.get("demo_version", "3.0-ordinal"),
        "provenance": registry["provenance"],
        "test_rows": registry["test_rows"],
        "test_patients": registry["test_patients"],
        "independent_2023_test_rows": registry.get("independent_2023_test_rows"),
        "independent_2023_test_patients": registry.get("independent_2023_test_patients"),
        "splits": prep["splits"] if prep else None,
        "historical_models": historical_models,
        "v3_ordinal_summary": v3_summary,
        "lab_free_study": lab_free,
        "stability_study": stab,
        "specialist_45_study": spec,
    }


def predict_batch_csv(csv_bytes: bytes, model_id: str, artifacts: Path = ARTIFACTS, max_rows: int = MAX_BATCH_ROWS) -> dict[str, Any]:
    registry = read_registry(artifacts)
    if model_id not in registry["models"]:
        raise ValueError("Mô hình không có trong gói demo.")
    frame = read_batch_csv(csv_bytes, max_rows=max_rows, max_bytes=MAX_BATCH_BYTES)
    items, meta = score_rows(frame, model_id, artifacts)
    record = meta["record"]

    rows = []
    esi_dist = {str(c): 0 for c in CLASSES}
    succeeded = failed = review_required = 0
    for item in items:
        if not item["ok"]:
            failed += 1
            rows.append({
                "row_index": item["position"] + 1,
                "ok": False,
                "error": format_validation_error(ValueError(item["error"])),
                "predicted_esi": None,
                "scores": None,
                "review_status": None,
                "review_reasons": [],
                "decision_rule_shifted": None,
                "emergency_priority": None,
                "missing_fields": [],
            })
            continue
        result, review, report = item["result"], item["review"], item["report"]
        succeeded += 1
        esi_dist[str(result["predicted_esi"])] += 1
        if review["status"] == "review_required":
            review_required += 1
        rows.append({
            "row_index": item["position"] + 1,
            "ok": True,
            "error": None,
            "predicted_esi": result["predicted_esi"],
            "scores": result["scores"],
            "review_status": review["status"],
            "review_reasons": review["reasons"],
            "decision_rule_shifted": review["decision_rule_shifted"],
            "emergency_priority": report["priority"] if report else None,
            "missing_fields": result["missing_fields"],
        })

    return {
        "model_id": model_id,
        "model_label": record["label"],
        "uses_labs": bool(record.get("uses_labs", True)),
        "total_rows": len(frame),
        "succeeded_rows": succeeded,
        "failed_rows": failed,
        "review_required_rows": review_required,
        "esi_distribution": esi_dist,
        "stripped_forbidden_columns": sorted(meta["stripped_columns"]),
        "ignored_extra_columns": sorted(meta["ignored_columns"]),
        "rows": rows,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "demo_version": registry.get("demo_version", "3.0-ordinal"),
    }
