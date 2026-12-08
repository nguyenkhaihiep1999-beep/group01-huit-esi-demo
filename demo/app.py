"""Streamlit application for FedMML ESI 1-5 Ordinal & Nominal Emergency Triage."""

from datetime import datetime, timezone
import hashlib
from html import escape
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))
from demo.batch import MAX_BATCH_ROWS, read_batch_csv, score_batch, template_csv
from demo.inference import ARTIFACTS, predict_case, read_registry
from demo.policy import assess_prediction
from demo.reporting import emergency_report

st.set_page_config(page_title="Phân loại ESI 1–5 · FedMML", page_icon=None, layout="wide")
styles_path = Path(__file__).with_name("styles.css")
if styles_path.is_file():
    st.html(f"<style>{styles_path.read_text(encoding='utf-8')}</style>")

VITAL_LABELS = {
    "systolic_bp": "Huyết áp tâm thu (mmHg)",
    "diastolic_bp": "Huyết áp tâm trương (mmHg)",
    "heart_rate": "Nhịp tim (lần/phút)",
    "respiratory_rate": "Nhịp thở (lần/phút)",
    "temperature": "Nhiệt độ (°C)",
    "spo2": "SpO₂ (%)",
    "pain_score": "Điểm đau (0–10)",
}
LAB_LABELS = {
    "wbc": "WBC", "hemoglobin": "Hemoglobin", "platelet_count": "Tiểu cầu", "sodium": "Natri",
    "potassium": "Kali", "creatinine": "Creatinine", "glucose": "Glucose", "troponin": "Troponin",
    "bnp": "BNP", "lactate": "Lactate", "inr": "INR",
}
FIELD_LABELS = {
    "age": "Tuổi", "sex": "Giới tính", "country": "Quốc gia", "site_id": "Cơ sở",
    "arrival_timestamp": "Thời điểm tiếp nhận", "chief_complaint": "Lý do khám tiếp nhận (Tầng 4)",
    **VITAL_LABELS, **LAB_LABELS,
}
LAB_FREE_MODEL_ID = "ordinal_cascade_t0"


def display_value(value):
    if value is None or value == "":
        return "Chưa có"
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def show_case_summary(payload):
    age = escape(display_value(payload.get("age")))
    sex = {"F": "Nữ", "M": "Nam"}.get(payload.get("sex"), display_value(payload.get("sex")))
    complaint = payload.get("chief_complaint") or ""
    extra = f" · Lý do khám: {escape(complaint)}" if complaint else ""
    st.html(f'<p class="case-person">{age} tuổi <span>· {escape(sex)} · {escape(display_value(payload.get("country")))}{extra}</span></p>')
    values = [
        ("Huyết áp", f"{display_value(payload.get('systolic_bp'))} / {display_value(payload.get('diastolic_bp'))}", "mmHg"),
        ("Nhịp tim", display_value(payload.get("heart_rate")), "lần/phút"),
        ("Nhiệt độ", display_value(payload.get("temperature")), "°C"),
        ("SpO₂", display_value(payload.get("spo2")), "%"),
    ]
    tiles = "".join(
        f'<div class="case-vital"><span>{escape(label)}</span><strong>{escape(value)}</strong><small>{escape(unit)}</small></div>'
        for label, value, unit in values
    )
    st.html(f'<div class="case-vitals">{tiles}</div>')


def show_scores(result, classes):
    rows = []
    for label in classes:
        score = result["scores"][str(label)] * 100
        selected = " selected" if label == result["predicted_esi"] else ""
        rows.append(
            f'<div class="score-row{selected}"><span>ESI {label}</span>'
            f'<div class="score-track"><div class="score-fill" style="width:{score:.4f}%"></div></div>'
            f'<span class="score-value">{score:.2f}%</span></div>'
        )
    st.html('<div class="score-list">' + "".join(rows) + "</div>")


def show_cascade_trace(trace):
    st.markdown("#### Luồng Kiểm tra Tuần tự Có Thứ Tự (ESI 1 → ESI 2 → ESI 3 → ESI 4 → ESI 5)")
    st.caption("Hồ sơ bệnh nhân được kiểm tra lần lượt từ tầng ưu tiên cao nhất (ESI 1) xuống thấp nhất (ESI 5) theo bộ đặc trưng riêng từng tầng.")
    for step in trace["steps"]:
        status = step["status"]
        sig_txt = " | ".join(step.get("signals", []))
        if status == "skipped":
            st.caption(f"Tầng {step['stage']} — {step['verdict']}")
            continue
        msg = f"**{step['name']}**\n\n{step['verdict']}"
        if sig_txt:
            msg += f"\n\n*Tín hiệu quan sát ({step['feature_count']} đặc trưng):* {sig_txt}"
        if status == "matched":
            st.success(msg)
        elif status == "fallback_esi5":
            st.info(msg)
        else:
            st.warning(msg)


try:
    registry = read_registry()
except (OSError, ValueError) as exc:
    st.error(f"Chưa thể mở mô hình: {exc}")
    st.stop()


def model_name(key):
    return registry["models"][key]["label"]


with st.sidebar:
    st.html('<div class="sidebar-brand"><span class="group-brand">GROUP01 HUIT</span>FedMML<span>Phân loại Cấp cứu ESI 1–5</span></div>')
    keys = list(registry["models"])
    model_id = st.selectbox(
        "Mô hình suy luận",
        keys,
        index=keys.index(registry["selected_model"]),
        format_func=model_name,
        key="model_id",
    )
    compare = st.checkbox("So sánh các mô hình", value=True, key="compare_models")
    sel_rec = registry["models"][model_id]
    if sel_rec.get("uses_complaint_stage4"):
        st.caption(
            "Nhánh phân tích cận trên (chỉ mở `chief_complaint` ở Tầng 4): trên FedMML 28 chuỗi lý do khám "
            "ánh xạ 1-đối-1 theo nhãn (LOCO ngoài từ vựng chỉ đạt ~54%); không đại diện tổng quát hóa bệnh viện thật."
        )
    elif sel_rec.get("is_ordinal"):
        st.caption("Kiến trúc Học Thứ Tự (Ordinal · 0% văn bản): bảo toàn thứ bậc ESI 1→5 và ma trận chi phí lâm sàng bất đối xứng.")
    else:
        st.caption("Mô hình Đối chứng phân loại đa lớp độc lập (Nominal OOF CV · 0% văn bản).")
    st.divider()
    st.markdown("**Thông tin dữ liệu & kiểm định**")
    st.caption(
        f"87.234 ca tổng hợp · 96 ID mô phỏng\n\n"
        f"8 mô hình đóng gói huấn luyện trên giai đoạn **2020–2022** (58 ID · 45.354 ca)\n\n"
        f"Test bệnh nhân–năm 2023: {registry.get('independent_2023_test_rows', 4729):,} ca "
        f"({registry.get('independent_2023_test_patients', 16)} ID, 0 trùng ID & năm)"
    )

st.html('<div class="page-kicker">FedMML <span>/</span> Phân loại Ưu tiên Cấp cứu Có Thứ Tự (ESI 1–5)</div>')
st.title("Hệ thống Phân loại Ưu tiên Cấp cứu ESI 1–5")
st.html(
    '<p class="research-note">Dữ liệu FedMML hoàn toàn tổng hợp, phục vụ nghiên cứu và học thuật; '
    'không thay thế quyết định lâm sàng của bác sĩ hoặc điều dưỡng tiếp nhận.</p>'
)

tab_pred, tab_curves, tab_results = st.tabs([
    "Dự đoán ESI",
    "Biểu đồ Huấn luyện & Kiểm định",
    "Kết quả Thực nghiệm (Test 2023 & Test Gốc)",
])


def clear_prediction():
    st.session_state.pop("prediction", None)
    st.session_state.pop("batch_result", None)


def perform_prediction(payload, example=None):
    try:
        primary = predict_case(payload, model_id)
        comparisons = [primary if k == model_id else predict_case(payload, k) for k in keys] if compare else [primary]
        st.session_state["prediction"] = {
            "primary": primary,
            "comparisons": comparisons,
            "payload": dict(payload),
            "example": example,
            "input_mode": st.session_state.get("input_mode"),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "demo_version": registry.get("demo_version"),
        }
    except (OSError, ValueError) as exc:
        st.session_state.pop("prediction", None)
        message = str(exc)
        for field, label in FIELD_LABELS.items():
            if message.startswith(field + ":"):
                message = label + message[len(field):]
                break
        st.error(message.replace("giá trị hợp lệ của schema nằm trong", "vui lòng nhập giá trị trong khoảng"))


def fill_manual_example():
    clear_prediction()
    case = next(c for c in registry["examples"] if c["id"] == st.session_state["manual_example_id"])
    for field, value in case["input"].items():
        if field == "arrival_timestamp":
            arrived = datetime.fromisoformat(value)
            st.session_state["arrival_date"] = arrived.date()
            st.session_state["arrival_time"] = arrived.time()
        elif field in ["sex", "country", "site_id", "chief_complaint"]:
            st.session_state[field] = value
        else:
            st.session_state[field] = "" if value is None else str(value)
    st.session_state["manual_sample_origin"] = case["id"]
    st.session_state.pop("manual_labs_cleared", None)


def manual_input_changed():
    clear_prediction()
    if st.session_state.pop("manual_sample_origin", None):
        for field in LAB_LABELS:
            st.session_state[field] = ""
        st.session_state["manual_labs_cleared"] = True


def use_lab_free_model():
    clear_prediction()
    st.session_state["model_id"] = LAB_FREE_MODEL_ID


def clear_manual_inputs():
    clear_prediction()
    st.session_state.pop("manual_sample_origin", None)
    st.session_state.pop("manual_labs_cleared", None)
    for field in ["age", *VITAL_LABELS, *LAB_LABELS]:
        st.session_state[field] = ""
    for field in ["sex", "country", "site_id"]:
        st.session_state[field] = None
    st.session_state["chief_complaint"] = ""
    now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
    st.session_state["arrival_date"] = now.date()
    st.session_state["arrival_time"] = now.time().replace(second=0, microsecond=0, tzinfo=None)


with tab_pred:
    mode = st.radio(
        "Nguồn đầu vào",
        ["Ca mẫu FedMML", "Nhập thủ công", "Tải tệp CSV"],
        horizontal=True,
        key="input_mode",
        label_visibility="collapsed",
    )
    payload = None
    example_id = None

    if mode == "Tải tệp CSV":
        with st.container(border=True, key="batch_panel"):
            st.markdown("### Chấm nhiều ca từ tệp CSV")
            st.caption(f"Tối đa {MAX_BATCH_ROWS} dòng mỗi lần. Mỗi dòng được kiểm tra theo quy tắc đầu vào chuẩn.")
            st.download_button(
                "Tải tệp CSV mẫu (5 ca)",
                template_csv(registry),
                file_name="fedmml_mau_5_ca.csv",
                mime="text/csv",
                key="download_batch_template",
            )
            uploaded = st.file_uploader("Chọn tệp CSV", type=["csv"], key="batch_file", on_change=clear_prediction)
            uploaded_bytes = uploaded.getvalue() if uploaded is not None else None
            uploaded_digest = hashlib.sha256(uploaded_bytes).hexdigest() if uploaded_bytes is not None else None
            if st.button("Chấm tệp CSV", type="primary", key="predict_batch", disabled=uploaded is None) and uploaded_bytes:
                try:
                    tbl, summ = score_batch(read_batch_csv(uploaded_bytes), model_id)
                    st.session_state["batch_result"] = {
                        "table": tbl, "summary": summ, "file_name": uploaded.name,
                        "file_sha256": uploaded_digest, "model_id": model_id,
                    }
                except (OSError, ValueError) as exc:
                    st.session_state.pop("batch_result", None)
                    st.error(str(exc))
        batch = st.session_state.get("batch_result")
        if batch and (batch["model_id"] != model_id or batch.get("file_sha256") != uploaded_digest):
            st.session_state.pop("batch_result", None)
            batch = None
        if batch:
            s = batch["summary"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Tổng dòng", s["total_rows"])
            c2.metric("Chấm được", s["succeeded_rows"])
            c3.metric("Lỗi", s["failed_rows"])
            c4.metric("Cần xem xét", s["review_required_rows"])
            st.dataframe(batch["table"], hide_index=True, width="stretch")

    elif mode == "Ca mẫu FedMML":
        with st.container(border=True, key="input_panel"):
            st.markdown("### Ca khám mẫu")
            examples = {c["id"]: c for c in registry["examples"]}
            example_id = st.selectbox(
                "Chọn ca mẫu",
                list(examples),
                format_func=lambda k: f"Ca {list(examples).index(k)+1:02d} · nhãn tham khảo ESI {examples[k]['observed_esi']}",
                key="example_id",
            )
            case = examples[example_id]
            show_case_summary(case["input"])
            if st.button("Dự đoán ca mẫu", type="primary", key="predict_example"):
                perform_prediction(case["input"], case)

    else:
        with st.container(border=True, key="manual_case"):
            st.markdown("### Thông tin ca khám")
            st.caption("Tuổi 18–100 và đủ sáu sinh hiệu đo được. Điểm đau có thể để trống.")
            example_ids = [c["id"] for c in registry["examples"]]
            st.selectbox(
                "Ca minh họa để điền",
                example_ids,
                format_func=lambda k: f"Ca {example_ids.index(k)+1:02d} · dữ liệu tổng hợp ESI {example_ids.index(k)+1}",
                key="manual_example_id",
            )
            load_col, clear_col = st.columns(2)
            load_col.button("Điền ca minh họa", key="fill_manual_example", on_click=fill_manual_example)
            clear_col.button("Xóa dữ liệu", key="clear_manual_inputs", on_click=clear_manual_inputs)
            if (
                not st.session_state.get("manual_sample_origin")
                and registry["models"][model_id].get("uses_labs", True)
                and LAB_FREE_MODEL_ID in registry["models"]
            ):
                st.info("Nhập thủ công chưa có xét nghiệm; có thể chuyển nhanh sang mô hình Tiếp nhận T0 (chỉ sinh hiệu).")
                st.button("Dùng mô hình không xét nghiệm", key="use_lab_free_model", on_click=use_lab_free_model)
            cols = st.columns(4)
            payload = {
                "age": cols[0].text_input("Tuổi (năm)", key="age", on_change=manual_input_changed),
                "sex": cols[1].selectbox("Giới tính", registry["categories"]["sex"], index=None, placeholder="Chưa chọn", key="sex", on_change=manual_input_changed),
                "country": cols[2].selectbox("Quốc gia", registry["categories"]["country"], index=None, placeholder="Chưa chọn", key="country", on_change=manual_input_changed),
                "site_id": cols[3].selectbox("Cơ sở", registry["categories"]["site_id"], index=None, placeholder="Chưa chọn", key="site_id", on_change=manual_input_changed),
            }
            now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
            st.session_state.setdefault("arrival_date", now.date())
            st.session_state.setdefault("arrival_time", now.time().replace(second=0, microsecond=0, tzinfo=None))
            d1, d2, d3 = st.columns([1, 1, 2])
            ad = d1.date_input("Ngày tiếp nhận", key="arrival_date", on_change=manual_input_changed)
            at = d2.time_input("Giờ tiếp nhận", key="arrival_time", on_change=manual_input_changed)
            payload["arrival_timestamp"] = datetime.combine(ad, at).isoformat() if ad and at else None
            complaints = [""] + registry.get("known_complaints", [])
            payload["chief_complaint"] = d3.selectbox(
                "Lý do khám tiếp nhận (chỉ dùng tại Tầng 4 của mô hình Lâm sàng)",
                complaints,
                key="chief_complaint",
                on_change=manual_input_changed,
            )
            st.markdown("#### Dấu hiệu sinh tồn")
            vcols = st.columns(4)
            for i, (f, lbl) in enumerate(VITAL_LABELS.items()):
                payload[f] = vcols[i % 4].text_input(lbl, key=f, on_change=manual_input_changed)
            with st.expander("Bổ sung xét nghiệm (chỉ xem khi điền từ ca mẫu)"):
                lcols = st.columns(3)
                for i, (f, lbl) in enumerate(LAB_LABELS.items()):
                    payload[f] = lcols[i % 3].text_input(lbl, key=f, disabled=True)
            if st.button("Xem dự đoán", type="primary", key="predict_manual"):
                perform_prediction(payload)

    if mode != "Tải tệp CSV":
        st.session_state.pop("batch_result", None)
    saved = st.session_state.get("prediction")
    current_case_id = example_id if mode == "Ca mẫu FedMML" else None
    if saved and (
        saved["primary"]["model_id"] != model_id
        or saved.get("demo_version") != registry.get("demo_version")
        or saved.get("input_mode") != mode
        or (mode == "Nhập thủ công" and saved.get("payload") != payload)
        or (mode == "Ca mẫu FedMML" and (not saved.get("example") or saved["example"]["id"] != current_case_id))
    ):
        st.session_state.pop("prediction", None)
        saved = None

    if saved:
        res = saved["primary"]
        saved["emergency_report"] = emergency_report(res["predicted_esi"])
        saved["review"] = assess_prediction(res, registry["models"][res["model_id"]])
        with st.container(border=True, key="prediction_result"):
            st.markdown("### Kết quả dự đoán")
            created = datetime.fromisoformat(saved["created_at_utc"]).astimezone(ZoneInfo("Asia/Ho_Chi_Minh"))
            st.caption(f"Lần dự đoán: {created:%d/%m/%Y %H:%M:%S} (GMT+7)")
            show_case_summary(saved["payload"])
            review = saved["review"]
            if review["status"] == "review_required":
                st.warning(review["label"] + ": " + " ".join(review["reasons"]))
            else:
                st.caption(review["label"] + " · chưa có xác nhận lâm sàng.")
            left, right = st.columns([1, 1.6], gap="large")
            with left:
                st.metric("ESI dự đoán", f"ESI {res['predicted_esi']}")
                st.caption(model_name(res["model_id"]))
                if saved.get("example"):
                    st.write(f"Nhãn tham khảo: **ESI {saved['example']['observed_esi']}**")
            with right:
                st.markdown("**Phân phối xác suất theo 5 mức ESI**")
                show_scores(res, registry["classes"])
                if res.get("expected_clinical_costs"):
                    cost_df = pd.DataFrame([
                        {"Mức dự đoán": f"ESI {c}", "Chi phí kỳ vọng C_ij": round(res["expected_clinical_costs"][str(c)], 2)}
                        for c in registry["classes"]
                    ])
                    st.caption("Chi phí lâm sàng kỳ vọng theo ma trận phạt bất đối xứng (thấp hơn là an toàn hơn):")
                    st.dataframe(cost_df, hide_index=True, width="stretch")
            report = saved["emergency_report"]
            if report:
                with st.container(key=f"emergency_report_esi_{report['esi_level']}"):
                    st.markdown(f"**Khuyến nghị theo ESI dự đoán · {report['priority']}:** {report['recommendation']}")
            else:
                st.caption("Dự đoán ESI 3–5 không được dùng để loại trừ tình huống cấp cứu.")
            if res.get("cascade_trace"):
                st.divider()
                show_cascade_trace(res["cascade_trace"])
        if compare:
            if len(saved.get("comparisons", [])) != len(keys):
                saved["comparisons"] = [
                    saved["primary"] if k == saved["primary"]["model_id"] else predict_case(saved["payload"], k)
                    for k in keys
                ]
                st.session_state["prediction"] = saved
            if len(saved.get("comparisons", [])) > 1:
                st.markdown("#### So sánh trên cùng một ca")
                comp_rows = [
                    {
                        "Mô hình": model_name(item["model_id"]),
                        "ESI dự đoán": item["predicted_esi"],
                        **{f"ESI {c} (%)": round(item["scores"][str(c)] * 100, 2) for c in registry["classes"]},
                    }
                    for item in saved["comparisons"]
                ]
                st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

with tab_curves:
    st.markdown("### Biểu đồ Kiến trúc Tuần tự, Hội tụ Huấn luyện & Kiểm định Độ bền")
    fig_root = ARTIFACTS / "figures"
    charts = [
        ("00_so_do_tuan_tu_esi_1_5.png", "Sơ đồ Kiến trúc Phân loại Tuần tự 4 Tầng (Sequential Ordinal Cascade ESI 1 → 5)"),
        ("01_training_loss_curves.png", "Biểu đồ Hội tụ Huấn luyện (220 cây · Chẩn đoán riêng Early Stopping = 25)"),
        ("02_learning_curves_sample_size.png", "Đường học (Learning Curve) theo quy mô dữ liệu huấn luyện (Macro F1 & QWK)"),
        ("03_regularization_validation_curve.png", "Đường kiểm định điều chuẩn theo độ sâu cây (max_depth) & Overfit Gap"),
        ("04_nominal_vs_ordinal_comparison.png", "Đối chiếu Nhóm Mô hình Thuần bảng số (0% văn bản) trên Tập 2023"),
        ("05_independent_2023_confusion_matrices.png", "Ma trận nhầm lẫn Nhóm Thuần bảng số trên Tập Bệnh nhân–Năm 2023"),
        ("06_complaint_noise_robustness.png", "Kiểm định thống kê KS-test (ESI 4 vs 5) & Độ bền nhiễu Tầng 4 (5 seed, 0%–50%)"),
        ("07_lda_and_calibration.png", "Chiếu giảm chiều LDA (LD1–LD2) & Biểu đồ độ tin cậy Hiệu chỉnh xác suất (ECE)"),
        ("08_spearman_and_kmeans_pca.png", "Tương quan hạng Spearman 14 biến & Phân cụm không giám sát K-Means trên PCA"),
    ]
    for fname, cap in charts:
        p = fig_root / fname
        if p.is_file():
            st.markdown(f"#### {cap}")
            st.image(str(p), width="stretch")

with tab_results:
    st.markdown("### Bảng Đối chiếu Chính thức giữa Các Mô hình")
    split_choice = st.radio(
        "Chọn tập kiểm tra",
        ["Tập Test Bệnh nhân–Năm 2023 (4.729 ca · 16 ID)", "Tập Test cố định gốc (13.061 ca · 23 ID)"],
        horizontal=True,
    )
    metric_key = "independent_2023_metrics" if "2023" in split_choice else "test_metrics"
    st.caption(
        "Tách bạch nhóm **Thuần bảng số (0% văn bản)** với nhánh **Cận trên (+Lý do khám Tầng 4)** "
        "(do 28 chuỗi `chief_complaint` trong FedMML ánh xạ 1-đối-1 theo nhãn)."
    )
    rows = []
    for k, rec in registry["models"].items():
        m = rec[metric_key]
        rows.append({
            "Mô hình": rec["label"],
            "Nhóm": "Cận trên (+Text T4)" if rec.get("uses_complaint_stage4") else ("Ordinal (0% text)" if rec.get("is_ordinal") else "Nominal (0% text)"),
            "QWK (↑)": round(m["quadratic_weighted_kappa"], 4),
            "Chi phí LS (↓)": round(m["mean_clinical_cost"], 4),
            "4-Tier F1": round(m.get("four_tier_macro_f1", 0.0), 4),
            "5-Tier F1": round(m["macro_f1"], 4),
            "MAE (↓)": round(m["ordinal_mae"], 4),
            "Recall ESI 1": f"{m['recall_esi_1']*100:.2f}%",
            "1–2 → 3–5": m["critical_undertriage_to_3_5"],
            "1–2 → 4–5": m["critical_undertriage_to_4_5"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
