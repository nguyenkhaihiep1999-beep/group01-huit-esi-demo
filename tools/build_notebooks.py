"""Generate exactly two readable notebooks; execution is a separate explicit step."""

from pathlib import Path
import textwrap

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


SETUP = '''
import os, sys
from pathlib import Path
os.environ["MPLBACKEND"] = "Agg"
ROOT = Path.cwd().resolve()
if not (ROOT / "src" / "fedmml_triage").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
import matplotlib
matplotlib.use("Agg")
from IPython import get_ipython
get_ipython().run_line_magic("matplotlib", "inline")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display, Markdown
from fedmml_triage.config import *
from fedmml_triage.io import read_json, sha256
from fedmml_triage.experiment import versions
display(pd.Series(versions(), name="Phiên bản thực tế").to_frame())
print("Nguồn duy nhất: FedMML. Seed:", SEED)
'''


def first_notebook():
    return [
        markdown('''
        # 01 — Tiền xử lý FedMML
        Làm sạch, xử lý null/outlier, tạo đặc trưng sinh lý, chuẩn hóa, mã hóa và chia theo ID mô phỏng.
        Mỗi vấn đề nằm trong một code cell; kết quả hiển thị ngay dưới cell đó.
        Các thống kê học từ dữ liệu chỉ fit trên train. Notebook 02 fit lại pipeline trong từng fold CV.
        '''),
        markdown("## 1. Môi trường và nguồn dữ liệu"), code(SETUP),
        markdown("## 2. Nạp dữ liệu và EDA tổng quan"),
        code('''
        from fedmml_triage.data import load_source, clean_data, split_patients, make_features, export_prepared
        from fedmml_triage.plots import class_distribution
        raw = load_source()
        display(pd.DataFrame({"Chỉ tiêu": ["Ca tổng hợp", "ID mô phỏng (patient_id)", "Cột dữ liệu"],
                              "Giá trị": [len(raw), raw.patient_id.nunique(), raw.shape[1]]}))
        display(raw.esi_level.value_counts().sort_index().rename("Số ca").to_frame())
        fig = class_distribution(raw)
        display(fig); plt.close(fig)
        print("SHA-256 CSV nguồn:", sha256(SOURCE))
        '''),
        markdown("## 3. Làm sạch và giữ null để pipeline học trên train"),
        code('''
        clean, cleaning_report = clean_data(raw)
        audit = pd.DataFrame({
            "Null gốc (%)": raw[CONTINUOUS].isna().mean().mul(100),
            "Giá trị bất hợp lệ → null": pd.Series(cleaning_report["invalid_numeric_values_to_null"]),
            "Null sau làm sạch (%)": clean[CONTINUOUS].isna().mean().mul(100),
        })
        display(audit.round(3))
        print("Dòng trùng hoàn toàn đã loại:", cleaning_report["exact_duplicates_removed"])
        print("Tổng giá trị bất hợp lệ:", cleaning_report["total_invalid_numeric_values"])
        print("Chưa điền null bằng thống kê toàn bộ dữ liệu.")
        '''),
        markdown("## 4. Split train/validation/test theo patient_id và kiểm tra leakage"),
        code('''
        plan = read_json(SPLIT_PLAN)
        assert plan["source_sha256"] == sha256(SOURCE), "CSV nguồn đã thay đổi"
        splits = split_patients(clean, plan)
        split_summary = pd.DataFrame({name: {"Lượt khám": len(part), "Bệnh nhân": part.patient_id.nunique(),
                                             **{f"ESI {c}": int((part.esi_level == c).sum()) for c in CLASSES}}
                                      for name, part in splits.items()}).T
        display(split_summary)
        print("Giao bệnh nhân giữa mọi cặp tập: 0")
        display(Markdown("**Lịch sử dữ liệu:** giữ split cũ để so sánh; test đã được đánh giá ở nghiên cứu trước. Không gọi đây là holdout mới chưa từng xem."))
        '''),
        markdown("## 5. Null, outlier, chuẩn hóa và mã hóa — fit minh họa trên train"),
        code('''
        from fedmml_triage.models import make_preprocessor
        X_train = make_features(splits["train"])
        preview = make_preprocessor().fit(X_train)
        for branch in ["continuous", "log_labs", "derived"]:
            steps = preview.named_transformers_[branch]
            columns = next(cols for name, transformer, cols in preview.transformers_ if name == branch)
            clipper = steps.named_steps["outlier"]
            clipped = ((X_train[columns].to_numpy() < clipper.lower_) |
                       (X_train[columns].to_numpy() > clipper.upper_)).sum(axis=0)
            display(pd.DataFrame({"Trường": columns, "Ngưỡng 0.5% train": clipper.lower_,
                                  "Ngưỡng 99.5% train": clipper.upper_, "Số giá trị clip trên train": clipped,
                                  "Median sau biến đổi": steps.named_steps["imputer"].statistics_}))
        encoded = preview.transform(X_train.iloc[:5])
        names = preview.get_feature_names_out()
        display(pd.DataFrame(encoded, columns=names).iloc[:, :12].round(4))
        print("Đặc trưng được dùng:", len(MODEL_FEATURES), "; sau mã hóa:", len(names))
        print("Numeric: clipping → log1p cho 6 xét nghiệm → median → scaler; XGBoost giữ NaN số lâm sàng.")
        print("Hai biến đếm thiếu, ba cờ thiếu không chuẩn hóa, bốn chỉ số sinh lý; thời gian sin/cos.")
        print("Categorical: UNKNOWN imputation → OneHotEncoder(handle_unknown='ignore').")
        print("Pipeline minh họa này không được tái sử dụng cho CV; mỗi fold sẽ fit một bản mới.")
        '''),
        markdown("## 6. Xuất dữ liệu và kiểm chứng đầu vào notebook huấn luyện"),
        code('''
        preprocessing_report = export_prepared(raw, clean, splits, cleaning_report)
        display(pd.DataFrame(preprocessing_report["splits"]).T[["rows", "patients", "file", "sha256"]])
        for name, info in preprocessing_report["splits"].items():
            assert sha256(PROCESSED / f"{name}.csv") == info["sha256"]
        display(pd.DataFrame({"Nhóm": ["Được dùng (MODEL_FEATURES)", "Bị loại (FORBIDDEN)"],
                              "Các trường": [", ".join(MODEL_FEATURES), ", ".join(FORBIDDEN)]}))
        print("Đã xuất train.csv, validation.csv, test.csv và outputs/reports/preprocessing.json.")
        print("Bước tiếp theo: notebook 02_model_comparison.ipynb.")
        '''),
    ]


def model_cell(name):
    return code(f'''
    records["{name}"] = tune_algorithm(context, "{name}")
    record = records["{name}"]
    cv = pd.read_csv(context["out"] / record["cv_results"]["file"])
    cols = ["rank_test_macro_f1", "mean_test_macro_f1", "std_test_macro_f1", "mean_test_macro_recall", "mean_test_roc_auc_macro_ovr", "mean_fit_time"]
    display(cv.sort_values("rank_test_macro_f1")[cols].round(5))
    display(pd.Series(record["best_parameters"], name="Thông số chọn theo CV").to_frame())
    display(metric_table({{"{name}": record["validation_metrics"]}}).round(5))
    print(f"Train F1={{record['train_macro_f1']:.4f}} | CV F1={{record['best_cv_macro_f1']:.4f}} | OOF tuned F1={{record['decision_tuning']['tuned_macro_f1']:.4f}} | Val F1={{record['validation_metrics']['macro_f1']:.4f}}")
    print("Nguồn chọn trọng số quyết định:", record["decision_tuning"]["source"], "| Thời gian tìm kiếm (giây):", record["search_seconds"])
    ''')


def second_notebook():
    return [
        markdown('''
        # 02 — XGBoost vs Logistic Regression vs Random Forest (+ Soft Voting, Cân bằng, Chuyên biệt ESI 4–5 & Độ ổn định)
        Tối ưu bằng Python (100% thuần Học máy); đánh giá Macro F1, Macro Recall, ROC-AUC đa lớp OvR và ma trận nhầm lẫn.
        Dùng dữ liệu notebook 01. Toàn bộ siêu tham số, hệ số quyết định và tỷ trọng soft voting RF/XGB được chọn hoàn toàn trên Train / Out-of-Fold CV;
        tập Validation hoàn toàn không bị chạm vào lúc tối ưu và chỉ dùng để chọn mô hình cuối.
        '''),
        markdown("## 1. Môi trường và protocol cố định"),
        code(SETUP + '''
from fedmml_triage.experiment import create_context, tune_algorithm, lock_models, evaluate_final
from fedmml_triage.metrics import metric_table
from fedmml_triage.plots import comparison_plot, confusion_plot, roc_plot
from fedmml_triage.report import write_summary
context = create_context()
records = {}
display(pd.Series(PROTOCOL, name="Protocol").to_frame())
print("Run ID:", context["run_id"])
print("Chưa nạp đặc trưng/nhãn test trong notebook huấn luyện.")
'''),
        markdown("## 2. Kiểm tra 3 fold CV độc lập theo ID mô phỏng"),
        code('''
        from sklearn.model_selection import ParameterGrid
        from fedmml_triage.models import model_spaces
        display(context["fold_summary"])
        assert context["fold_summary"].patient_overlap.eq(0).all()
        lr_count = len(ParameterGrid(model_spaces()["LogisticRegression"][1]))
        print("Các thuật toán dùng cùng fold; outlier, log1p, imputer, scaler và encoder đều fit trong từng fold train.")
        print(f"Tối đa {PROTOCOL['search_iterations_per_algorithm']} cấu hình × 3 fold; LR có {lr_count} cấu hình riêng biệt. Ngưỡng quyết định tối ưu trên Train OOF CV.")
        '''),
        markdown("## 3. Huấn luyện và tối ưu Logistic Regression"), model_cell("LogisticRegression"),
        markdown("## 4. Huấn luyện và tối ưu Random Forest"), model_cell("RandomForest"),
        markdown("## 5. Huấn luyện và tối ưu XGBoost"), model_cell("XGBoost"),
        markdown("## 6. Tối ưu soft voting trên Train OOF CV, so sánh validation và khóa artifact"),
        code('''
        lock = lock_models(context, records)
        sv = lock["models"]["SoftVoting"]
        display(pd.read_csv(context["out"] / sv["cv_results"]["file"]))
        validation_metrics = {name: item["validation_metrics"] for name, item in lock["models"].items()}
        display(metric_table(validation_metrics).round(5))
        print("Mô hình chọn trên validation:", lock["selected_on_validation"])
        print("Nguồn tối ưu SoftVoting:", sv["selection_source"])
        print("Đã khóa SHA-256 dữ liệu, ba mô hình và soft voting trước khi mở test.")
        fig = comparison_plot(validation_metrics, context["out"] / "figures" / "validation_comparison.png", "Validation")
        display(fig); plt.close(fig)
        '''),
        markdown("## 7. Đánh giá test: Macro F1, Recall, ROC-AUC và ma trận nhầm lẫn"),
        code('''
        final_report = evaluate_final(context, lock)
        test_metrics = final_report["test_metrics"]
        display(metric_table(test_metrics).round(5))
        display(pd.DataFrame({name: {f"ESI {c}": values["per_class"][str(c)]["recall"] for c in CLASSES}
                              for name, values in test_metrics.items()}).round(5))
        fig = comparison_plot(test_metrics, context["out"] / "figures" / "test_comparison.png")
        display(fig); plt.close(fig)
        fig = confusion_plot(test_metrics, context["out"] / "figures" / "confusion_matrices.png")
        display(fig); plt.close(fig)
        fig = roc_plot(context["out"])
        display(fig); plt.close(fig)
        print("Tập test:", final_report["test_rows"], "ca tổng hợp;", final_report["test_patients"], "ID mô phỏng.")
        print("ROC-AUC = macro average One-vs-Rest; Macro Recall = trung bình recall 5 lớp.")
        '''),
        markdown("## 8. Kết quả cuối và giới hạn của thực nghiệm"),
        code('''
        winner = final_report["selected_on_validation"]
        values = final_report["test_metrics"][winner]
        display(Markdown(f"**Mô hình được chọn trên validation: {winner}.** Test Macro F1 = **{values['macro_f1']:.4f}**, Macro Recall = **{values['macro_recall']:.4f}**, ROC-AUC macro OvR = **{values['roc_auc_macro_ovr']:.4f}**."))
        display(Markdown("FedMML hoàn toàn tổng hợp với 96 ID mô phỏng (tuổi/giới tính không nhất quán trong nhiều ID). Test đã được đánh giá ở nghiên cứu trước; không phải holdout mới chưa từng xem. Xác suất chưa calibration."))
        report_path = write_summary(context, final_report)
        from fedmml_triage.io import write_json
        write_json(ROOT / "outputs" / "latest_enhancements.json", {
            "run_id": context["run_id"], "directory": context["out"].relative_to(ROOT).as_posix(),
            "selected_on_validation": winner,
        })
        print("Báo cáo:", report_path)
        print("Artifact, checksum, kết quả CSV/JSON, receipt và PNG:", context["out"])
        '''),
    ] + balancing_cells() + deep_study_cells()


def balancing_model_cell(name):
    return code(f'''
    balancing_results["{name}"] = run_algorithm(study, "{name}")
    result = balancing_results["{name}"]
    display(comparison_frame(result["candidates"])[[
        "macro_f1", "macro_f1_std", "macro_recall", "f1_esi_5", "recall_esi_4", "recall_esi_5", "seconds"
    ]].round(5))
    print("Phương án chọn bằng CV:", result["selected_strategy"])
    display(metric_table({{"Baseline": result["baseline_validation_metrics"],
                          "Chọn bằng CV": result["validation_metrics"]}}).round(5))
    display(pd.DataFrame({{"Baseline": result["baseline_validation_metrics"]["per_class"]["5"],
                          "Chọn bằng CV": result["validation_metrics"]["per_class"]["5"]}}))
    ''')


def balancing_cells():
    return [
        markdown('''
        ## 9. Thử nghiệm cân bằng bổ sung: protocol và kiểm tra phạm vi
        Giữ nguyên đặc trưng, split, preprocessing và siêu tham số baseline. Chỉ thay trọng số hoặc lấy mẫu.
        Sáu phương án × ba thuật toán × ba fold = 54 lượt fit CV. Chọn phương án bằng CV train;
        validation quyết định có thay baseline cuối. Test đã được đánh giá và không phải xác nhận độc lập mới.
        '''),
        code('''
        from fedmml_triage.balancing.estimators import STRATEGIES, prepare_training
        from fedmml_triage.balancing.study import (
            PROTOCOL as BALANCING_PROTOCOL, create_study, run_algorithm, comparison_frame,
            freeze_selection, final_evaluation, verify_study,
        )
        from fedmml_triage.balancing.plots import cv_plot, validation_plot, final_plot
        from fedmml_triage.balancing.report import write_report as write_balancing_report
        study = create_study(context)
        balancing_results = {}
        display(pd.Series(BALANCING_PROTOCOL, name="Protocol cân bằng cố định").to_frame())
        audits = {}
        for strategy in STRATEGIES:
            _, _, audit = prepare_training(context["y_train"], strategy)
            audits[strategy] = {"Dòng trước": audit["fit_input_rows"], "Dòng sau": audit["fit_output_rows"],
                                **{f"ESI {c} sau": audit["class_counts_after"][str(c)] for c in CLASSES},
                                "Trọng số trung bình": audit["sample_weight_mean"]}
        display(pd.DataFrame(audits).T)
        print("Study ID:", study["study_id"])
        print("Bảng trên minh họa full train; khi CV, trọng số/lấy mẫu được tính lại riêng trong từng fold fit.")
        print("Hai phương án lấy mẫu không cộng thêm class_weight/sample_weight. Không lấy mẫu validation/test.")
        '''),
        markdown("## 10. Logistic Regression — so sánh sáu cách cân bằng trong train"),
        balancing_model_cell("LogisticRegression"),
        markdown("## 11. Random Forest — so sánh sáu cách cân bằng trong train"),
        balancing_model_cell("RandomForest"),
        markdown("## 12. XGBoost — so sánh sáu cách cân bằng trong train"),
        balancing_model_cell("XGBoost"),
        markdown("## 13. So sánh validation và khóa phương án cuối trước suy luận test mới"),
        code('''
        balancing_lock = freeze_selection(study, balancing_results)
        candidates = {name + " / " + r["selected_strategy"]: r["validation_metrics"]
                      for name, r in balancing_results.items()}
        candidates["Baseline cuối / " + balancing_lock["baseline_winner"]] = balancing_lock["baseline_validation_metrics"]
        display(metric_table(candidates).round(5))
        display(pd.DataFrame({name: r["validation_metrics"]["per_class"]["5"] for name, r in balancing_results.items()}))
        print("Thay baseline theo validation:", balancing_lock["promoted"])
        print("Phương án cuối:", balancing_lock["selected_algorithm"], "/", balancing_lock["selected_strategy"])
        print("Điều kiện:", balancing_lock["promotion_guard"])
        fig = cv_plot(study, balancing_results)
        display(fig); plt.close(fig)
        fig = validation_plot(study, balancing_results)
        display(fig); plt.close(fig)
        '''),
        markdown("## 14. Test của phương án đã khóa — hoặc giữ kết quả cũ khi validation không đạt"),
        code('''
        balancing_report = final_evaluation(study, balancing_lock)
        display(metric_table({"Baseline cuối": balancing_report["baseline_test_metrics"],
                              "Phương án cuối": balancing_report["selected_test_metrics"]}).round(5))
        before = balancing_report["baseline_test_metrics"]
        after = balancing_report["selected_test_metrics"]
        display(pd.DataFrame({f"ESI {c}": {
            "F1 trước": before["per_class"][str(c)]["f1-score"], "F1 sau": after["per_class"][str(c)]["f1-score"],
            "Precision trước": before["per_class"][str(c)]["precision"], "Precision sau": after["per_class"][str(c)]["precision"],
            "Recall trước": before["per_class"][str(c)]["recall"], "Recall sau": after["per_class"][str(c)]["recall"],
        } for c in CLASSES}).T.round(5))
        display(pd.DataFrame(after["confusion_matrix"], index=[f"Thực tế ESI {c}" for c in CLASSES],
                             columns=[f"Dự đoán ESI {c}" for c in CLASSES]))
        fig = final_plot(study, balancing_report)
        display(fig); plt.close(fig)
        print("Có suy luận test mới trong study này:", balancing_report["new_test_inference"])
        print("Không thay lựa chọn mô hình sau khi xem test; test đã được sử dụng trong lịch sử dự án.")
        '''),
        markdown("## 15. Kết luận thử nghiệm cân bằng và kiểm chứng artifact"),
        code('''
        assert verify_study(study)
        balancing_report_path = write_balancing_report(study, balancing_lock, balancing_report)
        delta = (after["macro_f1"] - before["macro_f1"]) * 100
        display(Markdown(f"**Phương án cuối: {balancing_report['selected_algorithm']} / {balancing_report['selected_strategy']}.** "
                         f"Test Macro F1 **{after['macro_f1']:.5f}**, thay đổi **{delta:+.3f} điểm phần trăm** so với baseline cuối."))
        display(Markdown("Thử nghiệm này giữ nguyên bộ đặc trưng. Nếu trọng số/lấy mẫu làm Recall ESI 5 tăng nhưng Precision hoặc F1 giảm, không coi đó là cải thiện toàn diện. Test đã được xem trước đây, nên kết quả là benchmark phát triển."))
        print("PASS: SHA-256, receipt, 54 fold-fit audits; giao patient/row với fold validation bằng 0.")
        print("Báo cáo:", balancing_report_path)
        print("Artifact:", study["out"])
        '''),
    ]


def deep_study_cells():
    return [
        markdown('''
        ## 16. Thử nghiệm chuyên biệt ranh giới ESI 4–5 (Two-stage Binary Specialist)
        Huấn luyện 4 bộ phân loại nhị phân chỉ trên các ca `{4, 5}` trong từng fold train, kết hợp xác suất vào mô hình nền đã chọn và tối ưu ngưỡng hoàn toàn trên Train OOF CV.
        '''),
        code('''
        from IPython.display import Image
        from fedmml_triage.studies.specialist_45 import run_specialist_study
        spec_report = run_specialist_study(context, lock)
        spec_dir = ROOT / "outputs" / "specialist_45" / spec_report["study_id"]
        display(pd.read_csv(spec_dir / "comparison.csv").round(5))
        display(Image(filename=str(spec_dir / spec_report["figure"])))
        print("Đạt điều kiện thay thế trên validation:", spec_report["promoted_on_validation"], "| Ứng viên:", spec_report["promoted_specialist"])
        print("Binary ROC-AUC ESI 4 vs 5 của mô hình nền trên validation:", round(spec_report["base_binary_45_auc_validation"], 5))
        '''),
        markdown('''
        ## 17. Đánh giá độ ổn định qua 10 lần chia nhóm `patient_id` độc lập (80/20 GroupShuffleSplit)
        Kiểm chứng độ ổn định (Mean ± SD, 95% CI, khoảng cách Overfit) của 4 mô hình qua 10 tập holdout hoàn toàn riêng biệt theo `patient_id` trên toàn bộ 96 ID (lồng 3-fold OOF CV trong mỗi split train; `patient_overlap = 0`).
        '''),
        code('''
        from fedmml_triage.studies.stability import run_stability_study
        stab_report = run_stability_study(context, lock)
        stab_dir = ROOT / "outputs" / "stability" / stab_report["study_id"]
        summary_rows = []
        for algo, stats in stab_report["models"].items():
            summary_rows.append({
                "Mô hình": algo,
                "Macro F1 (Mean ± SD)": f"{stats['macro_f1']['mean']*100:.2f}% ± {stats['macro_f1']['std']*100:.2f}%",
                "ROC-AUC (Mean ± SD)": f"{stats['roc_auc_macro_ovr']['mean']*100:.2f}% ± {stats['roc_auc_macro_ovr']['std']*100:.2f}%",
                "Accuracy (Mean ± SD)": f"{stats['accuracy']['mean']*100:.2f}% ± {stats['accuracy']['std']*100:.2f}%",
                "Recall ESI 5 (Mean ± SD)": f"{stats['recall_esi_5']['mean']*100:.2f}% ± {stats['recall_esi_5']['std']*100:.2f}%",
                "Overfit Gap (Train-Holdout)": f"{stats['overfit_gap']['mean']*100:+.2f}%",
            })
        display(pd.DataFrame(summary_rows))
        display(Image(filename=str(stab_dir / stab_report["figure"])))
        print("Số lần thắng trên 15 splits:", stab_report["split_winner_counts"], "| Max patient overlap:", stab_report["max_patient_overlap"])
        '''),
    ]


def main():
    target = ROOT / "notebooks"
    target.mkdir(exist_ok=True)
    for name, cells in [("01_preprocessing.ipynb", first_notebook()), ("02_model_comparison.ipynb", second_notebook())]:
        notebook = nbf.v4.new_notebook(cells=cells)
        notebook.metadata.kernelspec = {"display_name": "Python (FedMML project)", "language": "python", "name": "fedmml"}
        notebook.metadata.language_info = {"name": "python", "version": "3.11"}
        nbf.validate(notebook)
        nbf.write(notebook, target / name)
        print(f"Created {name}: {sum(c.cell_type == 'code' for c in cells)} code cells")


if __name__ == "__main__":
    main()
