"""Write the actual outcome without promising improvement from balancing."""

from ..config import CLASSES, ROOT


def write_report(study, selection, report):
    path = ROOT / "docs" / "BALANCING_RESULTS.md"
    lines = ["# Thử nghiệm trọng số lớp và lấy mẫu: FedMML", "",
             f"Study ID: `{study['study_id']}`; baseline run: `{report['baseline_run_id']}`.", "",
             "## Kết luận", "",
             f"Phương án cuối chọn bằng validation: **{report['selected_algorithm']} / {report['selected_strategy']}**.",
             "Phương án mới vượt điều kiện validation và được đánh giá test một lần." if report["promoted_on_validation"]
             else "Không phương án mới nào vượt điều kiện validation; giữ baseline và tái sử dụng kết quả test cũ, không suy luận test mới.", ""]
    before, after = report["baseline_test_metrics"], report["selected_test_metrics"]
    delta = after["macro_f1"] - before["macro_f1"]
    lines += [f"Test Macro F1: **{before['macro_f1']:.5f} → {after['macro_f1']:.5f}** ({delta * 100:+.3f} điểm phần trăm).",
              f"Macro Recall: {after['macro_recall']:.5f}; ROC-AUC macro OvR: {after['roc_auc_macro_ovr']:.5f}; Accuracy: {after['accuracy']:.5f}.",
              "Không đổi lựa chọn mô hình sau khi xem kết quả test, kể cả khi kết quả test giảm.", "",
              "## Thiết kế có kiểm soát", "",
              "- Giữ nguyên bộ đặc trưng, preprocessing, split theo ID mô phỏng, seed 42 và siêu tham số của từng baseline.",
              "- Sáu phương án × ba thuật toán × ba fold = 54 lượt fit CV; chỉ refit phương án CV tốt nhất của mỗi thuật toán.",
              "- Preprocessing học trên các dòng train gốc của từng fold trước khi lấy mẫu; không lấy mẫu validation/test.",
              "- Trọng số được tính lại trong từng fold train, chuẩn hóa trung bình bằng 1.",
              "- Hai phương án lấy mẫu không cộng thêm class_weight/sample_weight để tránh cân bằng hai lần.",
              "- Hệ số ngưỡng quyết định học hoàn toàn trên Out-of-Fold (OOF) CV của tập train; validation không bị chạm vào lúc tối ưu và chỉ quyết định có thay baseline cuối hay không.",
              "- Chọn phương án bằng Macro F1 CV; validation dùng để quyết định có thay baseline cuối hay không.",
              "- Điều kiện thay baseline: Macro F1 validation tăng, F1 ESI 5 không giảm, Recall ESI 1/2 giảm tối đa 1 điểm phần trăm.", "",
              "## Sáu phương án", "",
              "1. baseline: giữ nguyên cách cân bằng đã chọn trong benchmark trước.",
              "2. balanced_global: trọng số nghịch đảo tần suất lớp trên toàn phần train của fold.",
              "3. balanced_45_soft: balanced_global, nhân trọng số ESI 4 với 0,85 và ESI 5 với 0,5, rồi chuẩn hóa lại.",
              "4. balanced_5_boost: balanced_global, nhân trọng số ESI 5 với 2, rồi chuẩn hóa lại.",
              "5. oversample_5_to_4: lặp ngẫu nhiên ESI 5 đến số lượng ESI 4; các lớp khác giữ nguyên.",
              "6. undersample_4_to_5: giữ ngẫu nhiên ESI 4 bằng số lượng ESI 5; các lớp khác giữ nguyên.", "",
              "## Cross-validation trên train", "",
              "| Thuật toán | Phương án | Macro F1 CV | SD | F1 ESI 5 CV | Recall ESI 5 CV |",
              "|---|---|---:|---:|---:|---:|"]
    for name, result in selection["candidate_results"].items():
        for r in result["candidates"]:
            mean = r["cv_mean"]
            lines.append(f"| {name} | {r['strategy']} | {mean['macro_f1']:.5f} | {r['cv_std']['macro_f1']:.5f} | {mean['f1_esi_5']:.5f} | {mean['recall_esi_5']:.5f} |")
    lines += ["", "## Validation: baseline và phương án chọn bằng CV", "",
              "| Thuật toán | Phương án | Macro F1 | F1 ESI 5 | Precision ESI 5 | Recall ESI 5 |",
              "|---|---|---:|---:|---:|---:|"]
    for name, result in selection["candidate_results"].items():
        for strategy, metrics in [("baseline", result["baseline_validation_metrics"]),
                                  (result["selected_strategy"], result["validation_metrics"])]:
            c5 = metrics["per_class"]["5"]
            lines.append(f"| {name} | {strategy} | {metrics['macro_f1']:.5f} | {c5['f1-score']:.5f} | {c5['precision']:.5f} | {c5['recall']:.5f} |")
    lines += ["", "## Test: baseline cuối và phương án cuối", "",
              "| ESI | F1 trước | F1 sau | Precision trước | Precision sau | Recall trước | Recall sau |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for c in CLASSES:
        a, b = before["per_class"][str(c)], after["per_class"][str(c)]
        lines.append(f"| {c} | {a['f1-score']:.5f} | {b['f1-score']:.5f} | {a['precision']:.5f} | {b['precision']:.5f} | {a['recall']:.5f} | {b['recall']:.5f} |")
    lines += ["", "## Giới hạn và tái lập", "",
              "Đây là thử nghiệm có phạm vi cố định, không chứng minh mọi chiến lược cân bằng đều đã được tối ưu.",
              "FedMML hoàn toàn tổng hợp, không có bệnh nhân thật; giữ nguyên split 58/15/23 ID mô phỏng. Tuổi và giới tính không nhất quán trong nhiều ID, nên không trùng ID chưa chứng minh tính độc lập giữa bệnh nhân. Test đã từng được đánh giá và đã góp phần định hướng vấn đề ESI 4–5 cần cải thiện, nên không phải xác nhận độc lập.",
              "Giữ nguyên việc loại chief_complaint và clinical_notes; thử nghiệm này không thêm tín hiệu từ văn bản. Xác suất chưa được calibration.",
              f"Artifact: `{study['out'].relative_to(ROOT).as_posix()}`. Các fold lưu số lượng lớp trước/sau, chỉ số lấy mẫu giới hạn trong phần fit, và overlap validation bằng 0.",
              "Study manifest, selection lock, SHA-256 và test receipt cho phép Run All tái sử dụng kết quả đã xác minh.",
              "Kết quả, bảng và biểu đồ nằm dưới từng cell trong notebook 02; chỉ giữ hai notebook của dự án.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    results_path = ROOT / "docs" / "RESULTS.md"
    heading = "\n## Thử nghiệm cân bằng bổ sung\n"
    text = results_path.read_text(encoding="utf-8").split(heading)[0]
    text += heading + f"\nPhương án cuối chọn bằng validation: **{report['selected_algorithm']} / {report['selected_strategy']}**. "
    text += f"Test Macro F1 = **{after['macro_f1']:.5f}**; thay đổi **{delta * 100:+.3f} điểm phần trăm** so với baseline cuối. "
    text += "Chi tiết và mọi phương án: [BALANCING_RESULTS.md](BALANCING_RESULTS.md).\n"
    results_path.write_text(text, encoding="utf-8")
    return path
