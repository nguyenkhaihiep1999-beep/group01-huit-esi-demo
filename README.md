# GROUP01 HUIT — Phân loại Mức độ Ưu tiên Cấp cứu ESI 1–5 (FedMML · v2.5.0)

Đồ án học phần **Học máy** — **Nhóm 01**, Khoa Công nghệ Thông tin, Ngành Khoa học dữ liệu, Trường Đại học Công Thương TP. Hồ Chí Minh (**HUIT**), dưới sự hướng dẫn của **TS. Phùng Thế Bảo** (12/2026).

> **Cảnh báo phạm vi nghiên cứu:** Toàn bộ bộ dữ liệu **FedMML Emergency Department Triage** (87.234 lượt khám, 96 mã `patient_id` mô phỏng; DOI `10.57967/hf/7825`, giấy phép CC BY 4.0) là **dữ liệu tổng hợp hoàn toàn**, không chứa hồ sơ bệnh nhân thật. Mã nguồn và ứng dụng minh họa Streamlit / Web chỉ phục vụ mục đích học thuật và nghiên cứu phương pháp Học máy, **chưa được xác nhận lâm sàng** và không dùng để chẩn đoán hay điều trị bệnh nhân.

---

## 1. Thành viên thực hiện (Nhóm 01 — HUIT)

| STT | Họ và tên | MSSV | Vai trò |
|---:|---|---|---|
| 1 | **Nguyễn Khái Hiệp** | `2045240080` | Nhóm trưởng |
| 2 | **Nguyễn Tuấn Khang** | `2001240193` | Thành viên |
| 3 | **Nguyễn Đức Thịnh** | `2045240287` | Thành viên |
| 4 | **Lý Ngọc Đoan Trang** | `2045240311` | Thành viên |

---

## 2. Điểm nổi bật của phiên bản chốt (`v2.5.0` · `run_id = e43cedaa8d6009c4`)

- **Phân loại có thứ tự ESI 1→5 (`src/fedmml_triage/ordinal.py`):**
  - **`SequentialOrdinalCascade`** (4 tầng tuần tự theo lưu đồ AHRQ ESI v4/v5: ESI 1 → ESI 2 → ESI 3 → ESI 4 vs 5, ngưỡng học trên Train OOF CV, hỗ trợ truy vết từng tầng `trace_single`).
  - **`CumulativeOrdinalClassifier`** (Frank & Hall 2001 dùng phép chiếu đơn điệu chính xác **PAVA** `pava_monotone_increasing` + tối ưu bậc ma trận chi phí bất đối xứng $C_{ij}^\gamma$ trên OOF CV).
- **Tách bạch nhánh thuần bảng số (0% văn bản) và nhánh cận trên Tầng 4 (`chief_complaint`):**
  - 7 mô hình thuần bảng số loại bỏ 100% 6 cột `FORBIDDEN` (`patient_id`, `encounter_id`, `esi_level`, `chief_complaint`, `clinical_notes`, `arrival_timestamp`).
  - Phân tích **4 bậc sinh lý** `{ESI 1, ESI 2, ESI 3, nhóm nhẹ 4–5}` song song với đủ 5 mức ESI.
  - Nhánh `Clinical_Cascade_Hybrid` (chỉ đưa `chief_complaint` vào Tầng 4) được tách riêng làm phân tích cận trên kèm kiểm định **LOCO** (`Acc = 54,25%`, `Recall ESI 5 = 0,00%`) và **5-seed noise stress test** (0%–50%).
- **Thực nghiệm mở rộng đáp ứng đầy đủ CLO1–CLO4 (`src/fedmml_triage/advanced_studies.py`):**
  - **Nested 3×3 StratifiedGroupKFold CV**, **Full Factorial T1 & Fair T0** kèm Paired Patient-Cluster Bootstrap (Holm–Bonferroni), **5 Baseline đơn giản** (Pain-only, NEWS2-only, Pain+NEWS2, DecisionTree d=3/4, Cumulative Logit PAVA).
  - **Tương quan Spearman 14×14 & đa cộng tuyến VIF**, **Giảm chiều PCA (26D, 95,43% var) & LDA (4D)**, **Phân cụm không giám sát K-Means trên PCA**, **Hiệu chỉnh xác suất Isotonic OOF (ECE, Brier)** và **Độ nhạy 100 ma trận chi phí ngẫu nhiên đơn điệu**.
- **Giao thức chia theo bệnh nhân–năm (`patient_year_holdout_2023`) & đồng bộ artifact:**
  - Cả **8 mô hình** đóng gói trong `demo/artifacts/models/` (0 tệp dư thừa) đều huấn luyện nghiêm ngặt trên `data/processed_v2/train_temporal_2020_2022.csv` (`45.354` ca, 58 ID, 2020–2022) và kiểm chứng trên `test_independent_2023.csv` (`4.729` ca, 16 ID mới, năm 2023, `patient_overlap = 0`, `temporal_overlap = 0`).
  - Khóa đồng bộ phiên bản thư viện trên toàn dự án (`requirements-lock.txt` = `requirements.txt` = `demo/requirements.txt` = `web/api/requirements.txt`, Python 3.11, `scikit-learn==1.6.1`, `xgboost==2.1.4`) kèm lớp tương thích giải tuần tự `src/fedmml_triage/compat.py` cho `scikit-learn 1.7+/1.8+/1.9+`.

---

## 3. Kết quả kiểm chứng chính trên Tập năm 2023 (`4.729` ca · `16` ID · `run_id = e43cedaa8d6009c4`)

| Mô hình (huấn luyện 2020–2022) | Vai trò thống nhất (`model_registry.json`) | QWK [Cluster 95% CI] | Chi phí $C_{ij}$ [95% CI] | 4-Tier F1 / Acc | 5-Tier F1 / F1_5 | Rec ESI 1 / 2 | Hạ bậc 1–2→3–5 |
|---|---|---:|---:|---:|---:|---:|---:|
| `Nominal_LR` | Mốc tuyến tính | 0,9037 [0,8944; 0,9103] | 0,2368 [0,2204; 0,2563] | 0,9548 / 95,22% | 0,7447 / 0,000 | 90,9% / 97,1% | 26 |
| `Nominal_RF` | Đối chứng đa lớp | 0,8847 [0,8772; 0,8891] | 0,3178 [0,3018; 0,3420] | 0,9627 / 95,07% | 0,7792 / 0,232 | 100,0% / 96,2% | 33 |
| `Nominal_XGBoost` | Đối chứng đa lớp | 0,8923 [0,8832; 0,8981] | 0,2802 [0,2606; 0,3079] | 0,9683 / 95,81% | 0,7862 / 0,234 | 100,0% / 97,1% | 25 |
| `Nominal_SoftVoting` | Đối chứng tổ hợp | 0,8911 [0,8805; 0,8982] | 0,2873 [0,2630; 0,3248] | 0,9677 / 95,45% | 0,7829 / 0,210 | 100,0% / 95,9% | 37 |
| `Ordinal_Cascade_T0` | Kịch bản không xét nghiệm | 0,8880 [0,8782; 0,8964] | 0,3617 [0,3292; 0,3889] | 0,9484 / 93,42% | 0,7483 / 0,051 | 100,0% / 88,4% | 105 |
| **`Ordinal_Cascade_T1`** | **Mặc định Demo (dẫn đầu 4 bậc + truy vết)** | **0,9046** [0,8965; 0,9120] | **0,2215** [0,2028; 0,2396] | **0,9707 / 95,83%** | 0,7711 / 0,088 | **100,0% / 97,4%** | 24 |
| **`Cumulative_Ordinal_Cost`** | **Chốt tối ưu chi phí (Frank–Hall PAVA)** | **0,9056** [0,8961; 0,9137] | **0,1992** [0,1771; 0,2226] | 0,9677 / 95,45% | 0,7550 / 0,000 | **100,0% / 97,9%** | **19** |
| *`Clinical_Cascade_Hybrid`* | *Phân tích cận trên (+Lý do khám Tầng 4)* | *0,9595 [0,9543; 0,9646]* | *0,1503 [0,1362; 0,1613]* | *0,9710 / 95,88%* | *0,9676 / 0,956* | *100,0% / 97,4%* | *24* |

- **0 / 961 ca ESI 1–2 bị hạ xuống ESI 4–5** trên cả 8 mô hình.
- **Độ nhạy 100 ma trận chi phí ngẫu nhiên đơn điệu:** `FrankHall_PAVA` vượt `Nominal_XGB_Base_Argmax` **100/100** (dự đoán cố định) và xếp hạng 1 trên **97/100** ma trận khi tái tối ưu Bayes.
- **Khóa toàn vẹn SHA-256:** `demo/artifacts/model_registry.sha256` = `bffcd15f7769486b7e5dc7fec99c896eacbec38534c5331ff00ae184f26d9971` (8/8 mô hình PASS, 0 tệp dư thừa).
- **Kiểm thử tự động:** `110/110 PASS` (90 ca lõi/Ordinal/PAVA/Compat/Streamlit + 20 ca Web API; nhật ký tại `outputs/pytest_verification_log.txt`).

---

## 4. Hướng dẫn cài đặt, chạy Demo Streamlit & Tái lập 100%

Yêu cầu **Python 3.11 (64-bit)**.

### Bước 1 — Dựng môi trường khóa (`.venv`)
```powershell
# Cách nhanh (Windows PowerShell)
.\tools\setup_locked_env.ps1

# Hoặc cài thủ công (Windows / Linux / macOS)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

### Bước 2 — Chạy Demo Streamlit (khuyến nghị trình diễn)
```powershell
# Windows: bấm đúp RUN_DEMO.bat hoặc chạy:
.\run_demo.ps1

# Hoặc chạy trực tiếp:
.venv\Scripts\python.exe -m streamlit run demo/app.py
```
Mở trình duyệt tại `http://127.0.0.1:8501`.

**Triển khai miễn phí trên Streamlit Community Cloud:**
- Repository: `https://github.com/nguyenkhaihiep1999-beep/group01-huit-esi-demo`
- Branch: `main` · Main file path: **`demo/app.py`** · Python version: **3.11** (không cần secrets).

### Bước 3 — Chạy Web Fullstack (FastAPI + React/TypeScript — tùy chọn)
```powershell
# Windows: bấm đúp RUN_WEB.bat hoặc chạy (giao diện đã build sẵn trong web/ui/dist/):
.\run_web.ps1
```
Mở `http://127.0.0.1:8000` (hoặc `.\run_web.ps1 -Dev` cho hot-reload).

### Bước 4 — Tái lập toàn bộ dữ liệu, thực nghiệm, notebook & kiểm thử
```powershell
# 1. Xác minh SHA-256 dữ liệu gốc (hoặc tải tự động từ Hugging Face nếu thiếu)
.venv\Scripts\python.exe -X utf8 tools/download_and_verify_data.py

# 2. Chạy lại toàn bộ chuỗi thực nghiệm v2.5.0 (Ordinal, PAVA, Nested CV, Full Factorial, PCA/LDA/KMeans, Calibration, 100 Cost Matrices, vẽ 9 biểu đồ & đóng gói 8 mô hình 2020–2022)
.venv\Scripts\python.exe -X utf8 tools/run_v3_ordinal_suite.py

# 3. Chạy lại cả 3 Notebook (01, 02, 03)
.venv\Scripts\python.exe -X utf8 tools/run_notebooks.py

# 4. Kiểm chứng toàn vẹn SHA-256, 0 orphans, 3 notebook & chạy toàn bộ 110 test tự động
.venv\Scripts\python.exe -X utf8 tools/verify_project.py
.venv\Scripts\python.exe -m pytest tests web/api/tests -v
.venv\Scripts\python.exe -X utf8 tools/cloud_smoke.py
```

---

## 5. Cấu trúc thư mục dự án

```text
GROUP01/
├── data/
│   ├── raw/fedmml_ed_triage_dataset.csv     # Dữ liệu nguồn FedMML (87.234 dòng, SHA-256 đã khóa)
│   ├── processed/                           # Phép chia lịch sử theo patient_id (58/15/23 ID)
│   ├── processed_v2/                        # Phép chia bệnh nhân-năm 2020-2022 vs 2023 (58/15/16 ID)
│   └── samples/                             # 5 ca đối chiếu chuẩn hóa
├── src/fedmml_triage/                       # Thư viện lõi: config, data, models, decision, ordinal,
│                                            # stage_features, metrics, temporal_audit, advanced_studies,
│                                            # training_curves, compat, experiment, balancing, studies
├── demo/                                    # Ứng dụng Streamlit (entrypoint: demo/app.py) + 8 mô hình SHA-256 + 9 biểu đồ
├── web/                                     # Ứng dụng Web FastAPI (web/api) + React/Vite SPA (web/ui) + Dockerfile non-root
├── notebooks/                               # 01_preprocessing, 02_model_comparison, 03_ordinal_cascade_and_training_curves
├── tools/                                   # Script tái lập, xác minh dữ liệu, đóng gói & kiểm thử khói
├── tests/                                   # 90 test lõi/Ordinal/PAVA/Compat/Streamlit (+ 20 test ở web/api/tests/)
├── outputs/                                 # summary_v3.json, pytest_verification_log.txt & biên nhận lịch sử
├── docs/                                    # Tài liệu kỹ thuật, kết quả, truy xuất nguồn gốc & báo cáo kiểm toán
├── configs/                                 # split_plan.json & temporal_split_plan.json
├── requirements-lock.txt / requirements.txt # Khóa phiên bản đồng bộ Python 3.11 (sklearn 1.6.1, xgboost 2.1.4)
├── packages.txt / .streamlit/config.toml    # Cấu hình Streamlit Community Cloud (libgomp1)
└── RUN_DEMO.bat / RUN_WEB.bat               # Khởi chạy nhanh 1 cú nhấp trên Windows
```

---

## 6. Tài liệu chi tiết & Ghi công

- Kết quả tổng hợp: [docs/RESULTS.md](docs/RESULTS.md)
- Truy xuất nguồn gốc thực nghiệm (`run_id`, `study_id`, SHA-256): [docs/EXPERIMENT_TRACEABILITY.md](docs/EXPERIMENT_TRACEABILITY.md)
- Giao thức thực nghiệm: [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md)
- Đặc tả kỹ thuật: [docs/TECHNICAL_SPECIFICATION.md](docs/TECHNICAL_SPECIFICATION.md)
- Báo cáo kiểm toán & nhật ký sửa đổi: [docs/PROJECT_AUDIT_REPORT.md](docs/PROJECT_AUDIT_REPORT.md)

**Nguồn dữ liệu:** Gustav Olaf Yunus Laitinen-Fredriksson Lundström-Imanov & Sila Burde Dulger, *FedMML Emergency Department Triage Dataset*, Hugging Face Datasets, DOI `10.57967/hf/7825`, giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
