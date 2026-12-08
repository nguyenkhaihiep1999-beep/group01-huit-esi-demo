# Ma trận Truy xuất Nguồn gốc Thực nghiệm & Artifact (Experiment Traceability · v2.5.0)

Tài liệu này ánh xạ chính xác 1-1 giữa mã định danh (`run_id` / `study_id`), mã băm SHA-256, tập dữ liệu, kịch bản tái lập và kết quả được trích dẫn trong Báo cáo Word, Slide PPTX và Ứng dụng Streamlit / Web.

## 1. Bảng định danh chốt (`v2.5.0`)

| Thành phần | Mã định danh / Đường dẫn / Mã băm SHA-256 | Trạng thái |
|---|---|---|
| **Dữ liệu gốc FedMML** | `data/raw/fedmml_ed_triage_dataset.csv` (`87.234` dòng, `96` ID) · SHA-256: `94b159291b158728ef789e1ec2aef6b81f1fae19b2bd4970abdc2ab897835e0e` | PASS (`tools/download_and_verify_data.py`) |
| **Phép chia bệnh nhân–năm 2023 (`patient_year_holdout_2023`)** | `data/processed_v2/train_temporal_2020_2022.csv` (`45.354`, 58 ID, `92e90e94...`)<br>`data/processed_v2/val_temporal_2020_2022.csv` (`5.640`, 15 ID, `0e4d6608...`)<br>`data/processed_v2/test_independent_2023.csv` (`4.729`, 16 ID, `5e126f44...`)<br>7 ID bị lọc bởi cửa sổ năm: `PAT000074`, `PAT000090`, `PAT000091`, `PAT000093`, `PAT000094`, `PAT000095`, `PAT000096` | `patient_overlap = 0`, `temporal_overlap = 0`, `site_or_country_isolated = false` |
| **Thực nghiệm chốt v2.5.0 (Ordinal, PAVA, Full Factorial, Nested CV, PCA/LDA/K-Means, Calibration, 100 Cost Matrices)** | `run_id = e43cedaa8d6009c4` (`version = 2.5.0`) · `outputs/v3_ordinal/summary_v3.json` · Script: `tools/run_v3_ordinal_suite.py` | PASS (`994,1s`) |
| **Thực nghiệm đa lớp lịch sử (Nominal OOF)** | `run_id = fd81afda6ebcb7ea` · `outputs/experiments/fd81afda6ebcb7ea/` (`model_lock.json`, `evaluation_receipt.json`) | PASS (`verify_project.py`) |
| **4 nghiên cứu đối chứng sâu** | Balancing: `ceca64f75da026d8`<br>Specialist 4–5: `2b141a247c81f58d`<br>10-Split Stability: `ce0302bc4a643c2f`<br>Lab-Free Ablation: `6bd3b9114c4adb75` (`11.982` hợp lệ / `1.142` loại / `13.124` tổng) | PASS (`verify_project.py`) |
| **Registry & 8 mô hình đóng gói (huấn luyện 2020–2022)** | `demo/artifacts/model_registry.json`<br>`demo/artifacts/model_registry.sha256` = `bffcd15f7769486b7e5dc7fec99c896eacbec38534c5331ff00ae184f26d9971` | 8/8 mô hình PASS, **0 tệp dư thừa**, nạp tương thích `compat.py` |
| **Môi trường khóa đồng bộ** | Python `3.11.0`, `numpy==2.0.2`, `pandas==2.3.3`, `scipy==1.13.1`, `scikit-learn==1.6.1`, `xgboost==2.1.4`, `joblib==1.5.3`, `matplotlib==3.10.1`, `streamlit>=1.50.0,<2.0.0` | Đồng bộ 4 tệp `requirements*.txt` |
| **Sổ tay thực nghiệm (Notebooks)** | `01_preprocessing.ipynb` (6 cell), `02_model_comparison.ipynb` (17 cell), `03_ordinal_cascade_and_training_curves.ipynb` (5 cell, 9 biểu đồ `00`..`08`) | 3/3 PASS (`verify_project.py`) |
| **Kiểm thử tự động & Smoke test** | `pytest tests web/api/tests -v`: **110/110 PASS** (90 lõi/Ordinal/Streamlit + 20 Web API; `outputs/pytest_verification_log.txt`)<br>`tools/cloud_smoke.py`: **PASS** | 100% PASS |
| **Kho mã nguồn GitHub & Demo trực tuyến** | GitHub: `https://github.com/nguyenkhaihiep1999-beep/group01-huit-esi-demo`<br>Streamlit Cloud: `https://group01-huit-esi-demo.streamlit.app` (entrypoint `demo/app.py`, Python 3.11) | Đồng bộ Source + Data + Demo |

## 2. Ánh xạ 9 biểu đồ chốt (`demo/artifacts/figures/` & `outputs/v3_ordinal/figures/`)

| Tệp ảnh | Nội dung | Hình trong Báo cáo Word |
|---|---|---|
| `00_so_do_tuan_tu_esi_1_5.png` | Sơ đồ luồng phân loại tuần tự 4 tầng ESI 1 → 5 | Hình 3.3 |
| `01_training_loss_curves.png` | Đường cong Train/Val LogLoss (220 cây, chẩn đoán early stopping 25) | Hình 4.7 |
| `02_learning_curves_sample_size.png` | Learning Curve theo quy mô tập Train (21.287 → 61.049 ca) | Hình 4.8 |
| `03_regularization_validation_curve.png` | Validation Curve theo `max_depth = 2..8` | Hình 4.9 |
| `04_nominal_vs_ordinal_comparison.png` | So sánh QWK, Chi phí $C_{ij}$, MAE và hạ bậc nặng (thuần bảng số 2023) | Hình 4.10 |
| `05_independent_2023_confusion_matrices.png` | Ma trận nhầm lẫn 4 mô hình thuần bảng số tiêu biểu (Tập 2023) | Hình 4.11 |
| `07_lda_and_calibration.png` | Chiếu giám sát LDA (LD1–LD2) & Reliability Diagram (Tập 2023) | Hình 4.12 |
| `08_spearman_and_kmeans_pca.png` | Bản đồ nhiệt Spearman 14×14 & K-Means trên PCA 26 chiều (Tập 2023) | Hình 4.13 |
| `06_complaint_noise_robustness.png` | Kiểm định KS 12 biến số (ESI 4–5) & Độ bền chịu nhiễu Tầng 4 (5 seed) | Hình 4.14 |
