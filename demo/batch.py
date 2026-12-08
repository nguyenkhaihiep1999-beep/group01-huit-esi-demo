"""Batch (CSV) scoring for Streamlit and Web API using checksum-verified pipelines."""

import io
import math

import numpy as np
import pandas as pd

from demo.inference import (
    ARTIFACTS,
    INPUT_FIELDS,
    _load_verified,
    build_features_for_model,
    read_registry,
    validate_input,
    verify_model,
)
from demo.policy import LAB_FIELDS, assess_prediction
from demo.reporting import emergency_report
from fedmml_triage.config import CLASSES, FORBIDDEN, TARGET
from fedmml_triage.stage_features import INTAKE_COMPLAINT_COL

MAX_BATCH_ROWS = 500
MAX_BATCH_BYTES = 5 * 1024 * 1024
ID_COLUMN = "encounter_id"
REQUIRED_COLUMNS = (
    "age", "systolic_bp", "diastolic_bp", "heart_rate",
    "respiratory_rate", "temperature", "spo2", "arrival_timestamp",
)
ALWAYS_STRIPPED = sorted(set(FORBIDDEN) - {"arrival_timestamp", INTAKE_COMPLAINT_COL})


def _cell(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value.item() if hasattr(value, "item") else value


def _parse_reference_esi(value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isfinite(number) and number.is_integer() and int(number) in CLASSES:
        return int(number)
    return None


def read_batch_csv(data, max_rows=MAX_BATCH_ROWS, max_bytes=MAX_BATCH_BYTES):
    if data is None or not bytes(data).strip():
        raise ValueError("Tệp CSV rỗng; vui lòng chọn tệp có ít nhất 1 dòng dữ liệu.")
    if len(data) > max_bytes:
        raise ValueError(f"Tệp quá lớn (tối đa {max_bytes // (1024 * 1024)} MB).")
    try:
        preview = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding="utf-8-sig", header=None, nrows=2)
        if not preview.empty:
            raw_cols = [str(col).strip() for col in preview.iloc[0].tolist()]
            duplicates = sorted({col for col in raw_cols if raw_cols.count(col) > 1})
            if duplicates:
                raise ValueError("Tệp CSV có cột bị trùng tên: " + ", ".join(duplicates) + ".")
        frame = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding="utf-8-sig")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Không thể đọc tệp CSV: {exc}") from None
    frame.columns = [str(col).strip() for col in frame.columns]
    if frame.empty:
        raise ValueError("Tệp CSV không có dòng dữ liệu nào.")
    if len(frame) > max_rows:
        raise ValueError(f"Mỗi lần chấm tối đa {max_rows} dòng (tệp hiện có {len(frame)} dòng).")
    missing_required = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing_required:
        raise ValueError("Tệp CSV thiếu cột bắt buộc: " + ", ".join(missing_required) + ". Hãy dùng tệp mẫu để đối chiếu tên cột.")
    return frame


def score_rows(frame, model_id, artifacts=ARTIFACTS):
    registry = read_registry(artifacts)
    path, record = verify_model(registry, model_id, artifacts)
    model = _load_verified(str(path), record["sha256"])
    uses_complaint = bool(record.get("uses_complaint_stage4", False))
    ignored = list(LAB_FIELDS) if not record.get("uses_labs", True) else []
    ranges = registry.get("training_ranges", {})

    allowed_inputs = [c for c in INPUT_FIELDS if uses_complaint or c != INTAKE_COMPLAINT_COL]
    stripped_set = set(ALWAYS_STRIPPED)
    if not uses_complaint:
        stripped_set.add(INTAKE_COMPLAINT_COL)

    input_cols = [col for col in frame.columns if col in allowed_inputs]
    stripped = [col for col in frame.columns if col in stripped_set]
    extra = [col for col in frame.columns if col not in allowed_inputs and col not in stripped_set]
    has_reference = TARGET in frame.columns

    items, valid_frames, valid_positions, missing_by_pos = [], [], [], {}
    for position, (_, series) in enumerate(frame.iterrows()):
        item = {
            "position": position,
            "ok": False,
            "error": None,
            "encounter_id": _cell(series[ID_COLUMN]) if ID_COLUMN in frame.columns else None,
            "reference_esi": _parse_reference_esi(_cell(series[TARGET])) if has_reference else None,
        }
        payload = {col: _cell(series[col]) for col in input_cols}
        if payload.get("arrival_timestamp") is not None:
            payload["arrival_timestamp"] = str(payload["arrival_timestamp"])
        if payload.get("site_id") is not None and isinstance(payload["site_id"], str):
            payload["site_id"] = payload["site_id"].strip() or None
        try:
            valid, missing = validate_input(payload)
        except ValueError as exc:
            item["error"] = str(exc)
            items.append(item)
            continue
        item["ok"] = True
        items.append(item)
        valid_frames.append(valid)
        valid_positions.append(position)
        missing_by_pos[position] = [field for field in missing if field not in ignored]

    if valid_frames:
        batch_df = pd.concat(valid_frames, ignore_index=True)
        features = build_features_for_model(batch_df, record)
        probabilities = np.asarray(model.predict_proba(features), dtype=float)
        predicted = np.asarray(model.predict(features)).astype(int)
        if (
            probabilities.shape != (len(valid_frames), len(CLASSES))
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < -1e-9)
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-4)
        ):
            raise ValueError("Điểm đầu ra mô hình không hợp lệ.")
        probabilities = np.clip(probabilities, 0.0, 1.0)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        if not set(predicted.tolist()).issubset(CLASSES):
            raise ValueError("Mô hình trả nhãn ESI ngoài phạm vi 1–5.")
        for i, position in enumerate(valid_positions):
            raw = valid_frames[i].iloc[0]
            outside = [
                field
                for field, bounds in ranges.items()
                if field not in ignored
                and not pd.isna(raw[field])
                and not bounds["minimum"] <= raw[field] <= bounds["maximum"]
            ]
            result = {
                "predicted_esi": int(predicted[i]),
                "scores": {str(c): float(probabilities[i, j]) for j, c in enumerate(CLASSES)},
                "missing_fields": missing_by_pos[position],
                "out_of_training_range_fields": outside,
            }
            items[position].update({
                "result": result,
                "review": assess_prediction(result, record),
                "report": emergency_report(result["predicted_esi"]),
            })

    meta = {
        "registry": registry,
        "record": record,
        "stripped_columns": stripped,
        "ignored_columns": extra,
        "has_reference": has_reference,
    }
    return items, meta


def score_batch(frame, model_id, artifacts=ARTIFACTS):
    items, meta = score_rows(frame, model_id, artifacts)
    stripped, extra, has_reference = meta["stripped_columns"], meta["ignored_columns"], meta["has_reference"]

    rows = []
    for item in items:
        row = {"Dòng": item["position"] + 1}
        if ID_COLUMN in frame.columns:
            row["Mã lượt khám"] = item["encounter_id"]
        if has_reference:
            row["Nhãn tham khảo"] = item["reference_esi"]
        row.update({"ok": item["ok"], "Lỗi": item["error"]})
        if item["ok"]:
            result, review, report = item["result"], item["review"], item["report"]
            row.update({
                "ESI dự đoán": result["predicted_esi"],
                **{f"ESI {c} (%)": round(result["scores"][str(c)] * 100, 2) for c in CLASSES},
                "Trạng thái": review["label"],
                "Lý do xem xét": " ".join(review["reasons"]),
                "Ưu tiên": report["priority"] if report else "",
            })
        rows.append(row)

    table = pd.DataFrame(rows)
    for int_col in ("ESI dự đoán", "Nhãn tham khảo"):
        if int_col in table.columns:
            table[int_col] = pd.array(table[int_col], dtype="Int64")
    ok = table["ok"] if not table.empty else pd.Series(dtype=bool)
    scored = table[ok] if not table.empty else table
    distribution = {c: int((scored["ESI dự đoán"] == c).sum()) if "ESI dự đoán" in scored.columns else 0 for c in CLASSES}
    summary = {
        "model_id": model_id,
        "total_rows": len(table),
        "succeeded_rows": int(ok.sum()),
        "failed_rows": int((~ok).sum()) if len(ok) else 0,
        "review_required_rows": int((scored["Trạng thái"] == "Chưa đủ cơ sở kết luận").sum()) if "Trạng thái" in scored.columns else 0,
        "esi_distribution": distribution,
        "stripped_columns": stripped,
        "ignored_columns": extra,
        "has_reference": has_reference,
        "reference_matches": None,
        "reference_rows": 0,
    }
    if has_reference and len(scored) and "ESI dự đoán" in scored.columns:
        labelled = scored[scored["Nhãn tham khảo"].notna()]
        summary["reference_rows"] = int(len(labelled))
        summary["reference_matches"] = int((labelled["Nhãn tham khảo"] == labelled["ESI dự đoán"]).sum())
    return table.drop(columns=["ok"]), summary


def template_csv(registry):
    rows = [case["input"] for case in registry["examples"]]
    frame = pd.DataFrame(rows)
    ordered = [col for col in INPUT_FIELDS if col in frame.columns]
    return frame[ordered].to_csv(index=False).encode("utf-8-sig")
