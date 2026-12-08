# FedMML ESI 1–5 — Ứng dụng Web Fullstack (FastAPI + React/TypeScript · v2.5.0)

Ứng dụng Web tách tầng dùng chung tầng suy luận kiểm chứng SHA-256 của bản chốt **v2.5.0** (`run_id = e43cedaa8d6009c4`, 8 mô hình huấn luyện trên tập bệnh nhân–năm 2020–2022, 0 tệp dư thừa, 9 biểu đồ phân tích).

> **Cảnh báo phạm vi:** Dữ liệu FedMML hoàn toàn tổng hợp (87.234 ca, 96 ID mô phỏng, không có bệnh nhân thật). Web chỉ phục vụ nghiên cứu và trình diễn đồ án, không dùng cho quyết định lâm sàng.

## 1. Kiến trúc

- **`web/api/` (FastAPI `2.5.0` · Python 3.11 · `scikit-learn==1.6.1`, `xgboost==2.1.4`):**
  - Xác minh SHA-256 của `model_registry.json` (`bffcd15f7769486b7e5dc7fec99c896eacbec38534c5331ff00ae184f26d9971`) và nạp kiểm tra (smoke-load qua `load_joblib_compat`) toàn bộ **8 tệp `.joblib`** ngay lúc khởi động (`lifespan` fail-fast).
  - Endpoints chính:
    - `GET /api/v1/health` (kèm `model_role`, `is_demo_default`, `cost_optimal_model`)
    - `GET /api/v1/registry`
    - `POST /api/v1/predict` (trả phân phối xác suất, chi phí kỳ vọng Bayes, nhật ký tuần tự 4 tầng `cascade_trace`)
    - `POST /api/v1/predict/compare` (so sánh đồng thời 8 mô hình)
    - `POST /api/v1/predict/batch` (mặc định `ordinal_cascade_t1`, CSV tối đa 500 dòng, tự lọc cột `FORBIDDEN`)
    - `GET /api/v1/experiments/summary` (kèm `excluded_validation_rows = 1142` và đầy đủ `v3_ordinal_summary`)
    - `GET /api/v1/experiments/figures/{filename}` (phục vụ đủ 9 biểu đồ `00`..`08`)
  - Tự động phục vụ bản build SPA `web/ui/dist` khi chạy chế độ 1 cổng (`http://127.0.0.1:8000`).
- **`web/ui/` (React 19 + TypeScript + Vite + Tailwind CSS + Recharts):**
  - **Phân loại một ca (`TriagePage`):** Hỗ trợ Ca mẫu & Nhập thủ công (tự xóa xét nghiệm ca mẫu khi chỉnh sửa sinh hiệu), hiển thị chính xác chế độ T0 không xét nghiệm vs T1 thuần bảng số vs Cận trên Tầng 4, so sánh 8 mô hình, xem luồng 4 tầng và in phiếu tham khảo.
  - **Kết quả thực nghiệm (`ExperimentsPage`):** Biểu đồ đối chứng 8 mô hình 2023, thư viện đủ 9 biểu đồ (`00`..`08`), thực nghiệm cân bằng lớp, 10-Split và Ablation không xét nghiệm.
  - **Kiểm toán SHA-256 (`AuditPage`):** Xác minh mã băm 8 mô hình, vai trò thống nhất, provenance và 6 cột `FORBIDDEN`.
  - **Chấm lô CSV (`BatchPage`):** Tải mẫu 5 ca, chấm tối đa 500 dòng, tải kết quả `.csv`.

## 2. Chạy trên Windows

```powershell
# 1. Cài đặt môi trường khóa đồng bộ (chỉ cần làm 1 lần)
.\tools\setup_locked_env.ps1

# 2. Chạy chế độ 1 cổng (Web build sẵn trong web/ui/dist/) -> mở http://127.0.0.1:8000
.\run_web.ps1

# Hoặc chế độ phát triển (FastAPI :8000 + Vite :5173)
.\run_web.ps1 -Dev
```

## 3. Kiểm thử & Docker (non-root)

```powershell
# Toàn bộ 110 test (90 lõi/Ordinal/Streamlit + 20 Web API) & kiểm chứng SHA-256
.venv\Scripts\python.exe -m pytest tests web/api/tests -v
.venv\Scripts\python.exe -X utf8 tools/verify_project.py

# Build production Frontend
npm.cmd run build --prefix web/ui

# Build Docker (Python 3.11-slim, non-root USER appuser)
docker build -f web/api/Dockerfile -t fedmml-esi-api .
docker run -p 8000:8000 fedmml-esi-api
```
