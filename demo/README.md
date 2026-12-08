# GROUP01 HUIT — Demo Streamlit Phân loại Cấp cứu ESI 1–5 (Phiên bản 2.5.0)

Ứng dụng **Streamlit** minh họa hệ thống phân loại mức độ ưu tiên cấp cứu **ESI 1–5** với **8 pipeline đã huấn luyện trên tập bệnh nhân–năm 2020–2022 (`45.354` ca, 58 ID)**, kiểm chứng độc lập năm 2023 (`4.729` ca, 16 ID, `patient_overlap = 0`, `temporal_overlap = 0`) và khóa toàn vẹn SHA-256 (`run_id = e43cedaa8d6009c4`).

> **Cảnh báo phạm vi:** Dữ liệu **FedMML** hoàn toàn tổng hợp (không có bệnh nhân thật). Đây là ứng dụng minh họa đồ án/nghiên cứu, chưa được xác nhận lâm sàng và không dùng cho quyết định khám chữa bệnh.

## 1. Chạy nhanh trên Windows / Linux

Yêu cầu **Python 3.11 (64-bit)**:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r demo/requirements.txt
.venv\Scripts\python.exe -m streamlit run demo/app.py
```

Hoặc trên Windows chạy `.\run_demo.ps1` (hoặc bấm đúp `RUN_DEMO.bat`) rồi mở `http://127.0.0.1:8501`.

## 2. Danh sách 8 mô hình đóng gói (0 tệp dư thừa · 2020–2022)

1. **`ordinal_cascade_t1` — Mặc định giao diện (`demo_default_interpretable`):** Chuỗi tuần tự 4 tầng thuần bảng số (ESI 1 → 2 → 3 → 4 vs 5). Dẫn đầu phân tầng 4 bậc sinh lý (`4-Tier Macro F1 = 0,9707`, `Accuracy = 95,83%`), `QWK = 0,9046`, `Cost = 0,2215`, `Recall ESI 1 = 100,0%`, `24` ca hạ bậc `1–2 → 3–5` (0 ca xuống `4–5`) và cung cấp nhật ký truy vết từng tầng.
2. **`cumulative_ordinal_cost` — Chốt tối ưu chi phí (`cost_optimal_policy`, `selected_on_validation = true`):** Frank–Hall (2001) dùng phép chiếu đơn điệu chính xác **PAVA** + Bayes chi phí $C_{ij}$ (`QWK = 0,9056`, `Cost = 0,1992` thấp nhất nhánh thuần bảng số, `Recall ESI 1 = 100,0%`, `19` ca hạ bậc `1–2 → 3–5`, hạng 1 trên `97/100` ma trận chi phí ngẫu nhiên đơn điệu).
3. **`ordinal_cascade_t0` — Kịch bản tiếp nhận không xét nghiệm (`t0_lab_free`):** Loại 100% 11 biến xét nghiệm (`QWK = 0,8880`, `4-Tier F1 = 0,9484`, `Recall ESI 1 = 100,0%`, `105` ca hạ bậc `1–2 → 3–5` nhấn mạnh vai trò cận lâm sàng).
4. **`baseline_XGBoost`**, **`baseline_SoftVoting`**, **`baseline_RandomForest`**, **`baseline_LogisticRegression`:** 4 mô hình đa lớp độc lập (Nominal OOF CV) đối chứng trên cùng tập 2020–2022.
5. **`ordinal_cascade_clinical` — Phân tích cận trên (`upper_bound_stage4_complaint`):** Tầng 1–3 thuần bảng số; riêng Tầng 4 bổ sung TF-IDF của `chief_complaint` (chỉ mang ý nghĩa cận trên tham khảo vì danh mục FedMML gồm 28 chuỗi ánh xạ 1-1 theo nhãn, LOCO ngoài từ vựng `54,25%`).

## 3. Cơ chế an toàn & Kiểm chứng của Demo 2.5.0

- **Nhập thủ công:** Bắt buộc tuổi 18–100, đủ 6 sinh hiệu và `SBP > DBP`; khóa nhập tay 11 xét nghiệm vì nguồn chưa công bố chuẩn đơn vị. Tự xóa kết quả cũ và xét nghiệm ca mẫu ngay khi người dùng chỉnh sửa sinh hiệu.
- **Chấm lô CSV:** Hỗ trợ tối đa 500 dòng, kiểm tra hợp lệ từng dòng, tự tách cột `FORBIDDEN` (`chief_complaint` tự động bị loại bỏ với cả 7 mô hình thuần bảng số).
- **Trạng thái *Chưa đủ cơ sở kết luận*:** Tự động phân biệt nguyên nhân chuyển nhãn theo từng họ mô hình (Bayes chi phí $C_{ij}$ cho Frank–Hall PAVA, ngưỡng tuần tự OOF cho Cascade, hệ số $\alpha$ cho Nominal), thiếu xét nghiệm, biên top-2 thấp hoặc giá trị ngoài miền quan sát tập train.
- **Toàn vẹn SHA-256 & tương thích chéo sklearn:** Kiểm tra `demo/artifacts/model_registry.sha256` (`bffcd15f7769486b7e5dc7fec99c896eacbec38534c5331ff00ae184f26d9971`) trước khi nạp bất kỳ `.joblib` nào qua `src/fedmml_triage/compat.py`.

## 4. Triển khai trên Streamlit Community Cloud

- Repo: `https://github.com/nguyenkhaihiep1999-beep/group01-huit-esi-demo`
- Branch: `main` · Entrypoint: **`demo/app.py`** · Python: **3.11** · `packages.txt`: `libgomp1`.
