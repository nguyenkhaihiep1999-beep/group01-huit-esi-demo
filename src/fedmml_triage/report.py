from .config import PROTOCOL, ROOT
from .metrics import metric_table


def write_summary(context, report):
    winner = report["selected_on_validation"]
    path = ROOT / "docs" / "RESULTS.md"
    table = metric_table(report["test_metrics"])
    lines = ["# Kết quả thực nghiệm FedMML: ba thuật toán và soft voting RF/XGB", "",
             f"Run ID: {report['run_id']}", "",
             f"Tập test: {report['test_rows']:,} ca tổng hợp, {report['test_patients']} ID mô phỏng. FedMML không có bệnh nhân thật.",
             f"Mô hình được chọn trên validation: **{winner}**. Lựa chọn được khóa trước khi đánh giá test.", "",
             "| Thuật toán | Macro F1 | Macro Recall | ROC-AUC macro OvR | Accuracy | Recall ESI 1 | Recall ESI 2 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in table.iterrows():
        lines.append("| " + name + " | " + " | ".join(f"{value:.4f}" for value in row) + " |")
    lines += ["", "## Quy trình", "",
              "- Dùng duy nhất CSV FedMML hiện có; không sử dụng hoặc tuyên bố sử dụng MIMIC-IV-ED.",
              "- Giữ cùng split theo patient_id mô phỏng của nghiên cứu trước để so sánh ổn định; không trùng ID giữa các tập. Điều này chưa chứng minh các bệnh nhân độc lập.",
              f"- Tối ưu tối đa {PROTOCOL['search_iterations_per_algorithm']} cấu hình mỗi thuật toán (siết điều chuẩn chống overfitting), 3 fold StratifiedGroupKFold theo ID; chọn theo Macro F1 CV.",
              "- Clipping quantile 0.5%/99.5%, log1p cho 6 xét nghiệm lệch phải, scaler và one-hot fit trong từng fold train; LR/RF điền median kèm biến đếm thiếu, XGBoost giữ NaN tự nhiên.",
              "- Ba cờ thiếu không chuẩn hóa; bổ sung 4 chỉ số sinh lý/đếm nguy hiểm và tọa độ thời gian tuần hoàn sin/cos (46 đặc trưng sau mã hóa).",
              "- Toàn bộ trọng số quyết định (class multipliers) và tỷ trọng soft voting RF/XGB được chọn hoàn toàn trên Out-of-Fold (OOF) CV của tập train; validation hoàn toàn không bị chạm vào lúc tối ưu và chỉ dùng để chọn mô hình cuối.",
              "- Patient ID, encounter ID, target và văn bản tự do bị loại khỏi đầu vào mô hình.",
              "- SHA-256 của dữ liệu và mọi artifact được xác minh trước khi mở test; lưu receipt để không tự đánh giá lại.",
              "", "## Giới hạn", "",
              "FedMML này có 87.234 ca tổng hợp với 96 patient_id mô phỏng; tuổi và giới tính không nhất quán trong nhiều ID. Các ca không đại diện cho 87.234 mẫu bệnh nhân thật độc lập. Sinh hiệu và xét nghiệm được sinh theo nhãn ESI, nên benchmark đo mức học quy luật dữ liệu sinh.",
              "Dữ liệu đã được khám phá và tập test đã được đánh giá ở nghiên cứu trước; đây là benchmark phát triển lại, không phải holdout mới chưa từng xem.",
              "Xác suất chưa được calibration. Kết quả là nghiên cứu trên FedMML, chưa chứng minh khả năng tổng quát hóa trên bệnh nhân hoặc bệnh viện mới.",
              "", "## Tệp kết quả", "",
              f"- Thư mục run: {context['out'].relative_to(ROOT).as_posix()}",
              "- model_lock.json; evaluation_receipt.json; test_metrics.json; test_comparison.csv.",
              "- models/: ba pipeline, soft voting và SHA-256 trong manifest.",
              "- figures/: so sánh metric, ma trận nhầm lẫn, ROC từng lớp.",
              "- notebooks/01_preprocessing.ipynb và notebooks/02_model_comparison.ipynb có output dưới từng cell."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
