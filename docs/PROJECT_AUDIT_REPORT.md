# Báo cáo Kiểm toán & Rà soát Bất thường Dự án — FedMML ESI 1–5 (GROUP01)

- **Ngày kiểm toán:** 04/12/2026
- **Phạm vi kiểm tra:** Dữ liệu gốc & tập chia (`data/`, `configs/`), mã nguồn lõi ML (`src/fedmml_triage/`), 8 mô hình đóng gói (`demo/artifacts/`), ứng dụng Streamlit (`demo/`), ứng dụng Web Fullstack (`web/api/`, `web/ui/`), kịch bản đóng gói/kiểm chứng (`tools/`, `run_*.ps1`, `Dockerfile`), notebooks (`notebooks/`), tài liệu và báo cáo/slide (`docs/`).

---

## Tóm tắt điều hành (Executive Summary)

### Điểm tốt đã xác minh
- Toàn bộ checksum SHA-256 của dữ liệu nguồn (`data/raw/fedmml_ed_triage_dataset.csv`), các tập chia (`data/processed/`, `data/processed_v2/`), `model_lock.json`, `evaluation_receipt.json`, `model_registry.json` và 8 mô hình đăng ký đều **khớp 100%**.
- Không phát hiện đường dẫn tuyệt đối cứng (hardcoded absolute path) hay lộ khóa bí mật/credential trong mã nguồn.
- Bộ dữ liệu sạch: không có dòng trùng lặp, không có xung đột `encounter_id`, tách nhóm `patient_id` giữa train/val/test có `overlap = 0`.

### Nguyên nhân gốc rễ của phần lớn bất thường
Dự án đang ở trạng thái **nâng cấp dở dang giữa hai phiên bản**:
- **Bản v2.2 (19–25/11/2026):** Chạy trên **Python 3.11** với `scikit-learn==1.9.0`, `xgboost==3.2.0`, `numpy==2.4.6`, `pandas==3.0.5` (`run_id = fd81afda6ebcb7ea`).
- **Bản v3.0 Ordinal (03/12/2026):** Chạy trên **Python 3.9** với `scikit-learn==1.6.1`, `xgboost==2.1.4`, `numpy==2.0.2`, `pandas==2.3.3` (`run_id = d192352c3e8b9c11`).

Sự pha trộn giữa hai phiên bản này gây ra **lỗi crash 100% khi suy luận trên môi trường yêu cầu**, lỗi đóng gói Docker/ZIP, nhiều lỗi hiển thị sai trên giao diện Web React, số liệu đối nghịch giữa các báo cáo, và một số vấn đề phương pháp luận ML cần làm rõ trước hội đồng.

### Bảng tổng hợp mức độ nghiêm trọng

| Mức độ | Nhóm vấn đề | Số lượng | Tác động chính |
|---|---|---:|---|
| **P0 — Nghiêm trọng (Blocker)** | Xung đột phiên bản thư viện & Crash nạp mô hình | 2 | Toàn bộ 8/8 mô hình lỗi `AttributeError` khi suy luận; Docker/ZIP đóng gói bị gãy |
| **P1 — Cao (Phương pháp ML)** | Target leakage 100% ở `chief_complaint`, lệch mô hình đóng gói vs Test 2023, hardcode `selected_model` | 6 | Dễ bị phản biện khoa học đánh lỗi phương pháp luận / tính trung thực thực nghiệm |
| **P2 — Trung bình (Web/API)** | Hiển thị sai *"Chế độ không xét nghiệm"*, thiếu field API, trùng tên biểu đồ, mâu thuẫn `AuditPage` | 6 | Sai lệch hiển thị trực tiếp khi demo ứng dụng Web |
| **P3 — Thấp–Trung bình (Tài liệu & Rác)** | Lệch số liệu v2 vs v3, tài liệu/slide lỗi thời, 3 file Word chồng chéo, file `.joblib` mồ côi & `.pyc` thừa | 4 | Gây nhầm lẫn giữa báo cáo, slide, notebook và sản phẩm chạy thật |

---

## 1. Lỗi Nghiêm trọng — Không thể chạy & Đóng gói bị gãy (P0)

### 1.1. Toàn bộ 8/8 mô hình `.joblib` bị CRASH khi nạp bằng đúng phiên bản thư viện dự án ghim
- **Vị trí:**
  - `demo/artifacts/model_registry.json` (dòng 13–20)
  - `demo/requirements.txt` (dòng 1–8)
  - `web/api/requirements.txt` (dòng 1–8)
  - `requirements.txt` (dòng 1–15)
  - `web/api/services/triage_service.py` (dòng 72–101)
  - `web/api/routes/predict.py` (dòng 17–52)
- **Hiện tượng:**
  - 8 file `.joblib` v3 trong `demo/artifacts/models/` được pickle bởi **`scikit-learn 1.6.1`, `xgboost 2.1.4`, `numpy 2.0.2`, `pandas 2.3.3`**.
  - Tuy nhiên `demo/requirements.txt` và `web/api/requirements.txt` lại ghim cứng phiên bản của v2.2: **`scikit-learn==1.9.0`, `xgboost==3.2.0`, `numpy==2.4.6`, `pandas==3.0.5`**. File `requirements.txt` gốc dùng `scikit-learn>=1.5.0` nên khi `pip install` mới trên Python 3.11+ cũng tự cài bản `1.8+`/`1.9.0`.
  - **Kết quả kiểm chứng thực tế:** Khi nạp bất kỳ mô hình nào trong 8/8 mô hình trên Python 3.12 (`scikit-learn 1.8.0`, `xgboost 3.2.0`), tất cả đều crash với cùng lỗi:
    ```text
    AttributeError: Can't get attribute '_RemainderColsList' on <module 'sklearn.compose._column_transformer'>
    ```
    (`_RemainderColsList` là lớp nội bộ cũ của `ColumnTransformer` đã bị gỡ khỏi `scikit-learn` bản mới).
  - **Rủi ro che giấu lỗi:** `verify_startup()` ở `/api/v1/health` chỉ kiểm tra SHA-256 trên bytes tệp mà không gọi `joblib.load()`, nên giao diện vẫn hiện xanh *"8/8 mô hình khớp SHA-256"*. Ngay khi người dùng bấm **Dự đoán**, API không bắt `AttributeError` và trả về **HTTP 500**.
  - Trên máy hiện tại, `python` mặc định (3.11.0) đang thiếu `xgboost` và `streamlit`, khiến `pytest` và `tools/verify_project.py` fail ngay bước import.

### 1.2. `Dockerfile`, script đóng gói và script kiểm chứng bị gãy sau khi nâng cấp v3
- **`web/api/Dockerfile` (dòng 17–24) và `tools/package_demo.py` (dòng 49–50):**
  - Chỉ copy các module của v2 (`config.py`, `io.py`, `data.py`, `decision.py`, `models.py`, `balancing/`).
  - **Thiếu 3 module bắt buộc của v3:** `src/fedmml_triage/metrics.py`, `src/fedmml_triage/ordinal.py`, `src/fedmml_triage/stage_features.py` (được `demo/inference.py` import trực tiếp ở dòng 18–20).
  - `Dockerfile` cũng thiếu `outputs/v3_ordinal/summary_v3.json` và `outputs/latest_demo_review.json`.
  - Hậu quả: Docker image hoặc gói phát hành ZIP/Cloud sẽ crash ngay `ModuleNotFoundError`.
- **`tools/prepare_demo.py`:** Vẫn là kịch bản v2.2 (`schema_version: 2`, `demo_version: "2.2"`). Nếu chạy theo hướng dẫn trong `docs/TECHNICAL_SPECIFICATION.md`, nó sẽ **xóa sạch 8 mô hình v3 Ordinal** trong `demo/artifacts/models/` và ghi đè lại bằng v2.2.
- **`tools/verify_demo_review.py` (dòng 57–63):** Chắc chắn fail `AssertionError` vì hash của 4 file `baseline_*.joblib` trong `demo/artifacts/models/` đã bị v3 thay đổi, và hàm `evaluate_predictions()` ở v3 đã bổ sung thêm 9 trường ordinal metrics so với `report.json` của v2.2.
- **`tools/run_notebooks.py` (dòng 17, 29):** Chỉ hỗ trợ 2 notebook cũ (`01_preprocessing.ipynb`, `02_model_comparison.ipynb`), bỏ qua `03_ordinal_cascade_and_training_curves.ipynb`.
- **`run_web.ps1` (dòng 1–32):** Khai báo tham số `-Dev` và `-UiPort` (được hướng dẫn dùng trong `web/README.md`: `.\run_web.ps1 -Dev`) nhưng **không hề sử dụng** hai tham số này trong thân script.

---

## 2. Bất thường về Dữ liệu, Phương pháp Học máy & Thực nghiệm (P1)

### 2.1. `chief_complaint` bị rò rỉ nhãn 100% (ánh xạ tất định 1-đối-1 theo `esi_level`)
- **Bằng chứng trên toàn bộ 87.234 dòng của `data/raw/fedmml_ed_triage_dataset.csv`:**
  - Cột `chief_complaint` chỉ gồm **28 giá trị chuỗi cố định**, không có giá trị thiếu.
  - **Không có một chuỗi `chief_complaint` nào xuất hiện ở hai mức ESI khác nhau** (entropy điều kiện $H(\text{ESI} \mid \text{chief\_complaint}) = 0.0000$):

| Mức ESI | Số chuỗi độc quyền | Các chuỗi `chief_complaint` duy nhất thuộc mức ESI đó (tỷ lệ trùng mức khác = 0%) |
|---|---:|---|
| **ESI 1** | 5 | `Cardiac arrest` (186), `Massive hemorrhage` (196), `Seizure ongoing` (166), `Severe respiratory distress` (184), `Unresponsive` (192) |
| **ESI 2** | 6 | `Chest pain` (2734), `Head injury with LOC` (2754), `High fever with confusion` (2817), `Severe abdominal pain` (2820), `Severe shortness of breath` (2787), `Stroke symptoms` (2877) |
| **ESI 3** | 6 | `Back pain` (6932), `Fever` (6817), `Headache severe` (6862), `Laceration requiring sutures` (6934), `Moderate abdominal pain` (6915), `Vomiting` (6929) |
| **ESI 4** | 6 | `Cold symptoms` (3838), `Cough` (3826), `Mild abdominal discomfort` (3893), `Minor injury` (3898), `Rash` (3872), `Sprain` (3872) |
| **ESI 5** | 5 | `Chronic pain stable` (916), `Follow-up visit` (1010), `Medication question` (1032), `Minor rash` (978), `Prescription refill` (997) |

- **Hệ quả phương pháp luận:**
  - Chính `src/fedmml_triage/config.py` (dòng 27) và các tài liệu v2 đã xếp `chief_complaint` vào `FORBIDDEN` để chống rò rỉ nhãn.
  - Ở v3, mô hình `ordinal_cascade_clinical` đưa `chief_complaint` (TF-IDF) vào Tầng 4. Do 6 chuỗi ESI 4 và 5 chuỗi ESI 5 tách rời 100% (kể cả cặp `Rash` = 100% ESI 4 vs `Minor rash` = 100% ESI 5), Stage-4 LogLoss tụt xuống `0.0032` trên cả Train và Val, đẩy **F1 ESI 5 từ 8,84% lên 95,64%** và **Macro F1 lên 96,76%**.
  - Nếu báo cáo không giải thích cực rõ đây là hiệu ứng *bảng tra sinh tổng hợp 1-đối-1 của FedMML* (và chỉ dùng như thí nghiệm chứng minh vai trò thông tin tài nguyên ở Tầng 4), hội đồng phản biện có thể đánh lỗi **target leakage**.

### 2.2. Mô hình `.joblib` đóng gói trong Demo/Web KHÔNG phải mô hình tạo ra `independent_2023_metrics`
- **Vị trí:** `tools/run_v3_ordinal_suite.py` (dòng 315–335 và 492).
- **Vấn đề:**
  - 8 file `.joblib` xuất vào `demo/artifacts/models/` là **`orig_models`** — được huấn luyện trên `data/processed/train.csv` (chứa dữ liệu cả năm **2020–2023** và chứa **11/16 `patient_id`** nằm trong tập `test_independent_2023.csv`: `PAT000006, 11, 14, 17, 22, 31, 45, 56, 67, 71, 76`).
  - Nhưng trong `model_registry.json`, trường `independent_2023_metrics` gắn ngay vào từng mô hình đó lại lấy từ **`temp_models`** (bộ mô hình khác huấn luyện riêng trên `2020–2022`).
  - Điều này gây hiểu lầm rằng file `.joblib` đang chạy trên Web/Demo chính là mô hình đạt `independent_2023_metrics` với `historical_test_exposure = false`.

### 2.3. Hardcode `selected_model = "ordinal_cascade_t1"` nhưng gắn nhãn `"selected_on_validation": true`
- **Vị trí:** `tools/run_v3_ordinal_suite.py` (dòng 268–288).
- **Vấn đề:** Quy trình không gọi `select_winner()` từ `src/fedmml_triage/metrics.py` mà gán cứng `ordinal_cascade_t1`. Đối chiếu thực tế trên tập Validation gốc (`orig_val`, 13.124 ca):

| Mô hình | Val Macro F1 | Val QWK (↑) | Val Clinical Cost (↓) | Val F1 ESI 5 | Ghi chú |
|---|---:|---:|---:|---:|---|
| `ordinal_cascade_t1` *(được hardcode chọn)* | 0.7643 | 0.9029 | 0.2392 | 0.0894 | Không đứng nhất ở tiêu chí đơn lẻ nào |
| `baseline_XGBoost` | **0.7689** | 0.8863 | 0.3004 | 0.1913 | Cao nhất F1 (trong nhóm không text) |
| `cumulative_ordinal_cost` | 0.7470 | **0.9057** | **0.2171** | 0.0000 | Tốt nhất cả QWK và Clinical Cost (nhóm không text) |
| `ordinal_cascade_clinical` | **0.9607** | **0.9575** | **0.1721** | **0.9594** | Dùng `chief_complaint` Tầng 4 |

- Nếu chọn `ordinal_cascade_t1` vì tiêu chí đa mục tiêu (cân bằng giữa giải thích được 4 tầng + F1 + QWK + Cost + không dùng text rò rỉ), cần nêu rõ **quy tắc chọn định lượng tường minh** thay vì chỉ ghi `"selected_on_validation": true`.

### 2.4. Dead code bỏ qua Early Stopping & không tune `cost_power` như mô tả
- **`tools/run_v3_ordinal_suite.py` (dòng 166–184):** Khởi tạo `t1_model` với `n_estimators=260` và `early_stopping_rounds=25`, nhưng không bao giờ `.fit()` mà ngay dòng 181 lại ghi đè bằng bản cố định `n_estimators=220` không có early stopping. Trong khi đó biểu đồ `01_training_loss_curves.png` lại vẽ từ `t1_hist_model` (`n_estimators=280`, dừng tại vòng `272–279`).
- **`tools/run_v3_ordinal_suite.py` (dòng 189–193):** Comment ghi `# Tune cost_power gently on OOF (0.5, 0.75, 1.0)`, nhưng code thực tế hardcode thẳng `cost_power=0.85` không hề tune.

### 2.5. Lệch prior trong xác suất Chain Rule & thiếu cờ ở Tầng 1
- **`src/fedmml_triage/ordinal.py` (dòng 230–255, 294–295, 343–349):** `SequentialOrdinalCascade` dùng `scale_pos_weight` (lên tới `12.0` ở Tầng 1, `~4.1` ở Tầng 2) và `sample_weight` (`~4.7` cho ESI 5 ở Tầng 4). Do đó xác suất điều kiện $q_k$ bị bóp méo prior (không còn là $P(Y=k \mid Y \ge k, x)$ thực), làm xác suất 5 lớp `predict_proba` theo quy tắc chuỗi và `expected_clinical_costs` bị lệch calibration.
- **`src/fedmml_triage/stage_features.py` (dòng 197–199):** Tầng 1 đưa `lab_abnormality_count` và `critical_lab_flag` (nơi `NaN` bị quy về `0`) vào mô hình nhưng lại không đưa `missing_labs_count` vào Tầng 1, khiến ca thiếu toàn bộ xét nghiệm có `lab_abnormality_count = 0` giống ca xét nghiệm bình thường.
- **`src/fedmml_triage/models.py` (dòng 134):** `LogisticRegression(solver="lbfgs", l1_ratio=0.0, ...)` là cú pháp mới của `scikit-learn 1.8+/1.9`; trên `scikit-learn 1.6.x` sẽ phát `UserWarning` vì `l1_ratio` chỉ dùng với `penalty='elasticnet'`.

### 2.6. Lập luận chưa chính xác về cơ chế thiếu dữ liệu xét nghiệm & số ID tập 2023
- **Cơ chế thiếu dữ liệu trong `fedmml_ed_triage_dataset.csv`:**
  - `docs/TECHNICAL_SPECIFICATION.md` (dòng 93–94) nhận định *"`missing_labs_count` phản ánh trực tiếp số tài nguyên xét nghiệm theo định nghĩa thang ESI"* và *"`spo2_missing`, `troponin_missing`, `bnp_missing` là 3 biến có tỷ lệ khuyết độc lập cao nhất"*.
  - **Thực tế dữ liệu gốc:** Cả 11 biến xét nghiệm bị thiếu **đồng loạt 100% theo khối** (`missing_labs_count` chỉ nhận đúng 2 giá trị `{0: 60.631, 11: 26.603}`), tỷ lệ thiếu gần như đồng nhất ở mọi mức ESI (`ESI 1: 27,92%`, `ESI 2: 30,68%`, `ESI 3: 30,43%`, `ESI 4: 30,67%`, `ESI 5: 30,12%`), và **`troponin_missing` trùng khớp 100% `bnp_missing`** (đa cộng tuyến hoàn hảo trên dữ liệu thô). Tương tự, `missing_vitals_count` chỉ nhận `{0: 81.742, 7: 5.492}`.
- **Tập Temporal 2023 chỉ còn 89/96 `patient_id`:** Trong dữ liệu gốc có 19 ID không xuất hiện năm 2023 và 4 ID chỉ xuất hiện năm 2023. Sau bước `GroupShuffleSplit(80/20)` rồi lọc theo năm (`<2023` và `==2023`) trong `src/fedmml_triage/temporal_audit.py` (dòng 34–47), 7 ID bị rớt khỏi `temporal_split_plan.json` (`58 + 15 + 16 = 89`). Cần ghi chú rõ để tránh bị hỏi về 7 ID chênh lệch.

---

## 3. Lỗi Giao diện Web React & Backend API (P2)

*(Lưu ý: bản build `web/ui/dist/` mới hơn `web/ui/src/` nên đang chứa toàn bộ các lỗi UI dưới đây).*

1. **Hiển thị sai thông báo *"Chế độ không xét nghiệm"* trên 7/8 mô hình (bao gồm mô hình T1 mặc định)**
   - `web/ui/src/pages/TriagePage.tsx` (dòng 807–811) kiểm tra `effectivePrimary.ignored_fields.length > 0` để in hộp thông báo: *"Chế độ không xét nghiệm: Đã bỏ qua hoàn toàn 11 biến xét nghiệm đầu vào."*
   - Trong khi đó, `demo/inference.py` (dòng 163–165) luôn thêm `"chief_complaint"` vào `ignored_fields` khi `uses_complaint_stage4 == False`. Kết quả là ngay khi chọn mô hình mặc định **"Tuần tự ESI 1→5 · Có xét nghiệm (T1)"**, giao diện vẫn hiển thị sai là *"Chế độ không xét nghiệm"*.
   - **Cách sửa:** Đổi điều kiện sang `!effectivePrimary.uses_labs` (hoặc hiển thị riêng biệt trường hợp bỏ qua `chief_complaint` và trường hợp bỏ qua 11 xét nghiệm).

2. **Backend thiếu trường `excluded_validation_rows` khiến tab `Không xét nghiệm (Val)` hiển thị lỗi**
   - `web/ui/src/pages/ExperimentsPage.tsx` (dòng 497) đọc `data.lab_free_study.excluded_validation_rows`.
   - `web/api/services/triage_service.py` (dòng 266–277) không trả về trường này dù file `outputs/demo_review/6bd3b9114c4adb75/report.json` (dòng 80) có `"excluded_validation_rows": 1142`.

3. **Biểu đồ Test gốc bị trùng nhãn trục X và còn nguyên chữ/số của bản v2.2**
   - `web/ui/src/pages/ExperimentsPage.tsx` (dòng 114–122) đặt nhãn trục X theo `m.algorithm` làm cả 3 mô hình `ordinal_cascade_t1`, `ordinal_cascade_t0`, `ordinal_cascade_clinical` đều mang cùng tên `"SequentialOrdinalCascade"`.
   - Dòng 420–424 vẫn ghi cứng text cũ: *"Đối chiếu 4 mô hình OOF trên tập Test (%)"* và *"XGBoost được chốt khách quan theo Validation; SoftVoting đạt đỉnh Test Macro F1 (77,42%)"* (lệch với 8 mô hình và giá trị 77,82% của v3).

4. **Đường dẫn ảnh biểu đồ không dùng `VITE_API_BASE_URL`**
   - `web/ui/src/pages/ExperimentsPage.tsx` (dòng 294, 304, 347) hardcode `src="/api/v1/experiments/figures/..."` thay vì ghép `API_BASE` như `web/ui/src/api/client.ts`. Nếu deploy frontend riêng (Vercel/Netlify) gọi API khác domain, toàn bộ 7 hình ảnh sẽ lỗi 404.

5. **Trang Kiểm toán `AuditPage.tsx` tự mâu thuẫn**
   - Dòng 67–75: cột *"Phạm vi đầu vào"* gắn nhãn *"Sinh hiệu + Xét nghiệm (46 chiều)"* cho mọi mô hình có `uses_labs = true`, kể cả các mô hình Ordinal và mô hình Clinical có TF-IDF.
   - Dòng 134–145: liệt kê `chief_complaint` trong *"6 cột bị chặn tuyệt đối (FORBIDDEN — chống rò rỉ nhãn)"*, mâu thuẫn trực tiếp với bảng ngay phía trên có mô hình `Tuần tự ESI 1→5 · Lâm sàng (+Lý do khám Tầng 4)`.

6. **Lỗi nhỏ ở form nhập thủ công, chính sách review và metadata API**
   - `web/ui/src/pages/TriagePage.tsx` (dòng 640) nhắc người dùng chọn *"XGBoost · không xét nghiệm"* — mô hình không còn tồn tại trong v3.
   - Ở chế độ *Nhập thủ công*, nếu bấm *"Điền ca minh họa"* rồi chỉnh sửa sinh hiệu, React **không xóa 11 ô xét nghiệm đang bị khóa (`disabled`)** như Streamlit (`demo/app.py`, dòng 199–204), nên các chỉ số xét nghiệm cũ của ca mẫu (ví dụ ca ESI 1) vẫn âm thầm được gửi lên server.
   - `demo/policy.py` (dòng 30–34) luôn in lý do *"Quy tắc ngưỡng OOF chọn ESI..."* ngay cả với mô hình `cumulative_ordinal_cost` (dùng quy tắc tối thiểu chi phí Bayes).
   - `web/api/main.py` (dòng 46) vẫn ghi `version="2.2.0"`; `web/api/routes/predict.py` (dòng 40) vẫn để mặc định batch `model_id="baseline_XGBoost"` thay vì `"ordinal_cascade_t1"`.

---

## 4. Không nhất quán giữa Tài liệu, Báo cáo, Slide, Notebooks & File thừa (P3)

### 4.1. Hai bộ số liệu Nominal Baseline khác nhau tồn tại song song
Trên cùng tập Test cố định gốc (13.061 ca, 23 ID), do v3 train lại 4 mô hình Nominal trên `scikit-learn 1.6.1 / xgboost 2.1.4` thay vì dùng lại kết quả khóa của v2 (`scikit-learn 1.9.0 / xgboost 3.2.0`), số liệu bị lệch:

| Thuật toán | Test Macro F1 (v2 — `fd81afda6ebcb7ea`) | Test Macro F1 (v3 — `d192352c3e8b9c11`) | Chênh lệch |
|---|---:|---:|---:|
| LogisticRegression | 0.74658 | 0.74576 | -0.00082 |
| RandomForest | 0.76999 | 0.77490 | +0.00490 |
| XGBoost | 0.77114 | 0.77501 | +0.00387 |
| SoftVoting | 0.77423 | 0.77819 | +0.00397 |

### 4.2. Tài liệu Markdown, Slide, Sample & Notebooks chưa đồng bộ lên v3
- **Còn ở bản v2.2 (chỉ nhắc 5 mô hình, 2 notebook, không có Ordinal Cascade / Test 2023):**
  - `docs/RESULTS.md`, `docs/TECHNICAL_SPECIFICATION.md` (còn tham chiếu lệnh `deploy/group01-huit-esi-demo/verify_bundle.py` nhưng thư mục `deploy/` không tồn tại), `docs/EXPERIMENT_PROTOCOL.md`, `docs/BALANCING_RESULTS.md`.
  - `demo/README.md`, `web/README.md`.
  - `data/samples/5_test_cases.json` và `data/samples/5_test_cases.md` (metadata ghi `demo_version: "2.2"`, `selected_model: "baseline_XGBoost"`).
  - `docs/Nhom01_Slide_BaoCao_ESI_FedMML.pptx` (13 slide, Slide 11 vẫn trình bày *Demo Streamlit Cloud phiên bản 2.2 · 5 mô hình*).
- **3 tệp Word chồng chéo trong `docs/`:**
  - `docs/DoAn_HocMay_Nhom1.docx` (~81,8k ký tự — bản v3 đầy đủ).
  - `docs/DoAn_HocMay_Nhom1_BanChinhSua_v3.docx` (~65,8k ký tự — bản v3 nhưng trộn lẫn số liệu v2 `0.7711`, `1.9.0`/`3.2.0` cùng v3 `0.7750`, `0.9676`).
  - `docs/Nhom01_BaiLuan_PhanLoaiCapCuu_ESI_FedMML.docx` (~45,3k ký tự — bản v2.2 cũ ngày 25/11/2026).
- **Notebooks:** `01_preprocessing.ipynb` và `02_model_comparison.ipynb` chạy bằng kernel Python 3.11 (`sklearn 1.9.0`, số liệu v2), còn `03_ordinal_cascade_and_training_curves.ipynb` chỉ đọc JSON/PNG có sẵn (không chạy huấn luyện) và Cell 9 sẽ crash `_RemainderColsList` nếu chạy lại trên môi trường Python 3.11/3.12 mới.

### 4.3. File mồ côi & rác biên dịch trong workspace
- **File mô hình mồ côi:** `demo/artifacts/models/triage_without_labs.joblib` (~2,0 MB, SHA-256 trùng artifact v2.2 `6bd3b9114c4adb75` được pickle bằng `sklearn 1.9.0`) còn sót lại trên đĩa nhưng không có trong `model_registry.json`.
- **Rác biên dịch `__pycache__`:** Còn **91 tệp `.pyc`** nằm rải rác trong workspace, trộn lẫn cả `cpython-39` (41 tệp) và `cpython-311` (37 tệp) cùng cache pytest.

---

## 5. Checklist Khắc phục Đề xuất (Theo thứ tự ưu tiên)

- [ ] **Bước 1 — Chốt 1 môi trường Python duy nhất & tái sinh 8 mô hình v3:**
  - Tạo `.venv` chuẩn (Python 3.11 hoặc 3.12), khóa cùng một bộ phiên bản `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `joblib` vào cả 3 file `requirements.txt`, `demo/requirements.txt`, `web/api/requirements.txt`.
  - Chạy lại `python -X utf8 tools/run_v3_ordinal_suite.py` để tái sinh toàn bộ 8 file `.joblib` tương thích hoàn toàn, cập nhật `model_registry.json` + `model_registry.sha256` và xóa file mồ côi `demo/artifacts/models/triage_without_labs.joblib`.
  - Bổ sung kiểm tra nạp thử mô hình (smoke load) vào `verify_startup()` để fail-fast nếu lệch phiên bản pickle.
- [ ] **Bước 2 — Sửa các lỗi Web UI, API & Đóng gói:**
  - Sửa `TriagePage.tsx`: dùng `!effectivePrimary.uses_labs` cho banner không xét nghiệm, xóa `labs` khi sửa tay sau khi điền ca mẫu, sửa tên mô hình gợi ý sang T0.
  - Sửa `triage_service.py`: trả thêm `excluded_validation_rows` trong `lab_free_study`.
  - Sửa `ExperimentsPage.tsx` & `AuditPage.tsx`: dùng nhãn duy nhất trên trục X, cập nhật text v3, ghép `VITE_API_BASE_URL` cho URL ảnh, làm rõ cơ chế `chief_complaint` ở Tầng 4; sau đó chạy `npm run build` cập nhật `web/ui/dist/`.
  - Cập nhật `web/api/main.py` (`version="3.0.0"`), `web/api/routes/predict.py` (default `ordinal_cascade_t1`), `web/api/Dockerfile` & `tools/package_demo.py` (copy đủ `metrics.py`, `ordinal.py`, `stage_features.py`, `summary_v3.json`), `tools/run_notebooks.py` (thêm notebook 03), và hoàn thiện hoặc gỡ cờ `-Dev`/`-UiPort` thừa trong `run_web.ps1`.
- [ ] **Bước 3 — Hoàn thiện phương pháp luận & chạy lại toàn bộ kiểm thử:**
  - Dọn dead code Early Stopping & quyết định rõ việc dùng `cost_power` trong `tools/run_v3_ordinal_suite.py`; định nghĩa rõ tiêu chí chọn `selected_model` và phân tách rõ trong UI/báo cáo giữa mô hình đóng gói (`orig_models`) với kết quả đánh giá độc lập 2023 (`temp_models`).
  - Bổ sung giải thích minh bạch về ánh xạ 1-đối-1 của `chief_complaint` và cơ chế block-missingness của 11 xét nghiệm trên FedMML.
  - Chạy xanh 100% `python -m pytest tests web/api/tests -v` và `python -X utf8 tools/verify_project.py`.
- [ ] **Bước 4 — Đồng bộ tài liệu & dọn dẹp dự án trước khi nộp:**
  - Giữ duy nhất 1 tệp Word báo cáo chính thức đã đồng nhất số liệu, cập nhật `docs/*.md`, `demo/README.md`, `web/README.md`, `data/samples/5_test_cases.*` và `docs/Nhom01_Slide_BaoCao_ESI_FedMML.pptx` lên v3.0.
  - Xóa toàn bộ thư mục `__pycache__` trước khi nén/nộp bài.
