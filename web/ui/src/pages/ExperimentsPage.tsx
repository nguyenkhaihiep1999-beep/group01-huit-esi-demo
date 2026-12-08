import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertCircle, Award, FlaskConical, Layers, ShieldCheck, TrendingUp } from "lucide-react";
import { API_BASE } from "../api/client";
import type { ExperimentsSummaryResponse } from "../types/api";
import { formatIntVn, formatNumberVn, formatPctVn } from "../utils/esi";

interface ExperimentsPageProps {
  data: ExperimentsSummaryResponse;
}

type ExpTab = "ordinal2023" | "curves" | "test" | "labfree" | "stability" | "specialist45";

function ConfusionHeatmap({
  matrix,
  title,
}: {
  matrix: number[][];
  title: string;
}) {
  const rowTotals = matrix.map((row) => row.reduce((a, b) => a + b, 0));
  return (
    <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-sm font-semibold text-[#234761]">{title}</h4>
          <p className="text-xs text-[#627b90]">
            Hàng là mức ESI thực tế, cột là mức dự đoán. Độ đậm màu theo tỷ lệ hàng.
          </p>
        </div>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[460px] border-separate border-spacing-1 text-center text-xs">
          <thead>
            <tr>
              <th className="p-2 text-left font-semibold text-[#627b90]">Thực tế \ Dự đoán</th>
              {[1, 2, 3, 4, 5].map((c) => (
                <th key={c} className="p-2 font-semibold text-[#234761]">
                  ESI {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => {
              const total = rowTotals[rIdx] || 1;
              return (
                <tr key={rIdx}>
                  <td className="p-2 text-left font-semibold text-[#234761]">
                    ESI {rIdx + 1}{" "}
                    <span className="font-normal text-[#7c95aa]">({formatIntVn(total)})</span>
                  </td>
                  {row.map((val, cIdx) => {
                    const ratio = val / total;
                    const isDiag = rIdx === cIdx;
                    const isCriticalMiss = rIdx <= 1 && cIdx >= 3;
                    const bg = isDiag
                      ? `rgba(22, 122, 198, ${0.12 + ratio * 0.78})`
                      : val > 0
                      ? `rgba(217, 119, 6, ${0.08 + Math.min(0.65, ratio * 0.9)})`
                      : "#f8fbfe";
                    const textColor = isDiag && ratio > 0.55 ? "#ffffff" : "#1e3a52";
                    return (
                      <td
                        key={cIdx}
                        title={`Thực tế ESI ${rIdx + 1} → Dự đoán ESI ${cIdx + 1}: ${formatIntVn(val)} ca (${formatPctVn(ratio, 2)})`}
                        style={{ backgroundColor: bg, color: textColor }}
                        className={`rounded-lg px-2 py-2.5 tabular-nums transition ${
                          isCriticalMiss && val === 0 ? "ring-1 ring-inset ring-emerald-300" : ""
                        }`}
                      >
                        <div className="font-semibold">{formatIntVn(val)}</div>
                        <div className="text-[10px] opacity-80">{formatPctVn(ratio, 1)}</div>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function ExperimentsPage({ data }: ExperimentsPageProps) {
  const [tab, setTab] = useState<ExpTab>("ordinal2023");
  const [selectedTestModelId, setSelectedTestModelId] = useState<string>(
    data.historical_models.find((m) => m.selected_on_validation)?.model_id ??
      data.historical_models[0]?.model_id ??
      "",
  );

  const activeTestModel = useMemo(
    () =>
      data.historical_models.find((m) => m.model_id === selectedTestModelId) ??
      data.historical_models[0],
    [data.historical_models, selectedTestModelId],
  );

  const shortModelNames: Record<string, string> = {
    ordinal_cascade_t1: "Cascade T1",
    ordinal_cascade_t0: "Cascade T0",
    cumulative_ordinal_cost: "Frank-Hall",
    ordinal_cascade_clinical: "Cận trên T4",
    baseline_XGBoost: "XGB OOF",
    baseline_SoftVoting: "SoftVoting",
    baseline_RandomForest: "RF OOF",
    baseline_LogisticRegression: "LR",
  };

  const testChartData = useMemo(
    () =>
      data.historical_models.map((m) => ({
        name: shortModelNames[m.model_id] ?? m.model_id,
        fullLabel: m.label,
        macroF1: Number((m.test_metrics.macro_f1 * 100).toFixed(2)),
        macroRecall: Number((m.test_metrics.macro_recall * 100).toFixed(2)),
        rocAuc: Number((m.test_metrics.roc_auc_macro_ovr * 100).toFixed(2)),
        accuracy: Number((m.test_metrics.accuracy * 100).toFixed(2)),
      })),
    [data.historical_models],
  );

  const stabilityChartData = useMemo(() => {
    if (!data.stability_study) return [];
    const order = ["LogisticRegression", "RandomForest", "XGBoost", "SoftVoting"];
    return order
      .filter((algo) => data.stability_study?.models[algo])
      .map((algo) => {
        const m = data.stability_study!.models[algo];
        return {
          name: algo === "LogisticRegression" ? "LR" : algo === "RandomForest" ? "RF" : algo,
          algo,
          meanF1: Number((m.macro_f1.mean * 100).toFixed(2)),
          sdF1: Number((m.macro_f1.std * 100).toFixed(2)),
          ciLow: m.macro_f1.ci95_low,
          ciHigh: m.macro_f1.ci95_high,
          rocAuc: m.roc_auc_macro_ovr.mean,
          overfitGap: m.overfit_gap.mean,
          recallEsi1: m.recall_esi_1.mean,
          recallEsi5: m.recall_esi_5.mean,
          wins: data.stability_study!.split_winner_counts[algo] ?? 0,
        };
      });
  }, [data.stability_study]);

  const specialistChartData = useMemo(() => {
    if (!data.specialist_45_study) return [];
    const baseAuc = Number(data.specialist_45_study.base_binary_45_auc_validation ?? 0.5);
    const bvm = data.specialist_45_study.base_validation_metrics ?? {
      macro_f1: 0,
      f1_esi_4: 0,
      f1_esi_5: 0,
      recall_esi_5: 0,
    };
    const items = [
      {
        name: "Base (XGBoost)",
        aucVal: Number(baseAuc.toFixed(4)),
        macroF1: Number(bvm.macro_f1 ?? 0),
        f1Esi4: Number(bvm.f1_esi_4 ?? 0),
        f1Esi5: Number(bvm.f1_esi_5 ?? 0),
        recallEsi5: Number(bvm.recall_esi_5 ?? 0),
        eligible: false,
        isBase: true,
      },
      ...Object.entries(data.specialist_45_study.candidates ?? {}).map(([name, item]) => ({
        name: name.replace("_45_", " · "),
        aucVal: Number(Number(item?.binary_roc_auc_val ?? 0.5).toFixed(4)),
        macroF1: Number(item?.val_macro_f1 ?? 0),
        f1Esi4: Number(item?.val_f1_esi_4 ?? 0),
        f1Esi5: Number(item?.val_f1_esi_5 ?? 0),
        recallEsi5: Number(item?.val_recall_esi_5 ?? 0),
        eligible: Boolean(item?.eligible_for_promotion),
        isBase: false,
      })),
    ];
    return items;
  }, [data.specialist_45_study]);

  return (
    <div className="space-y-6">
      {/* Sub-tabs */}
      <div className="flex flex-wrap gap-2 rounded-2xl border border-[#d5e5f2] bg-white p-2 shadow-xs">
        {[
          { id: "ordinal2023" as const, label: "Học Thứ Tự & Test Độc Lập 2023", icon: ShieldCheck },
          { id: "curves" as const, label: "Biểu đồ Huấn luyện & Đường học", icon: TrendingUp },
          { id: "test" as const, label: "Chi tiết 8 Mô hình (Test Gốc)", icon: Award },
          { id: "labfree" as const, label: "Không xét nghiệm (Val)", icon: FlaskConical },
          { id: "stability" as const, label: "Độ ổn định 10-Split", icon: TrendingUp },
          { id: "specialist45" as const, label: "Chuyên biệt ESI 4–5", icon: Layers },
        ].map((item) => {
          const Icon = item.icon;
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setTab(item.id)}
              className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs sm:text-sm font-semibold transition ${
                active
                  ? "bg-[#167ac6] text-white shadow-xs"
                  : "text-[#526d82] hover:bg-[#eef6fd] hover:text-[#234761]"
              }`}
            >
              <Icon className="h-4 w-4" />
              {item.label}
            </button>
          );
        })}
      </div>

      {/* TAB 0A: Ordinal vs Nominal & Independent 2023 Test */}
      {tab === "ordinal2023" && (
        <div className="space-y-6">
          <div className="rounded-2xl border border-emerald-200 bg-emerald-50/75 p-5 text-xs text-emerald-950">
            <div className="text-sm font-semibold text-emerald-900">
              Kiểm chứng Độc Lập Kép 2023 (Zero Patient Overlap + Tương lai 2023) & Học Thứ Tự ESI 1→5
            </div>
            <p className="mt-1.5 leading-relaxed">
              Tập huấn luyện và thẩm định chỉ nằm trong giai đoạn <strong>2020–2022</strong>; tập kiểm tra độc lập chỉ gồm{" "}
              <strong>{formatIntVn(data.independent_2023_test_rows ?? 4729)} ca năm 2023</strong> của{" "}
              <strong>{data.independent_2023_test_patients ?? 16} mã bệnh nhân hoàn toàn chưa từng thấy</strong> (không trùng ID, không trùng thời gian, chưa từng tiếp xúc trong lịch sử).
              Các mô hình Học Thứ Tự (Sequential Ordinal Cascade & Frank-Hall Cost-Sensitive) cải thiện rõ rệt <strong>QWK</strong>, giảm <strong>MAE</strong> và giảm <strong>Chi phí Lâm sàng bất đối xứng C_ij</strong> so với phân loại độc lập (Nominal).
            </p>
          </div>

          <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
            <h4 className="mb-3 text-sm font-semibold text-[#234761]">
              Đối chiếu Nominal vs Ordinal trên Tập Test Độc Lập 2023
            </h4>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[780px] text-left text-xs">
                <thead>
                  <tr className="border-b border-[#e2eef8] text-[#627b90]">
                    <th className="py-2 pr-3 font-semibold">Mô hình</th>
                    <th className="px-2 py-2 font-semibold">Kiến trúc</th>
                    <th className="px-2 py-2 text-right font-semibold">QWK (↑)</th>
                    <th className="px-2 py-2 text-right font-semibold">Chi phí LS (↓)</th>
                    <th className="px-2 py-2 text-right font-semibold">MAE (↓)</th>
                    <th className="px-2 py-2 text-right font-semibold">Off-by-1</th>
                    <th className="px-2 py-2 text-right font-semibold">Macro F1</th>
                    <th className="px-2 py-2 text-right font-semibold">Rec ESI 1</th>
                    <th className="pl-2 py-2 text-right font-semibold">1–2 → 3–5 / 4–5</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#f0f6fb]">
                  {data.historical_models.map((m) => {
                    const tm = m.independent_2023_metrics ?? m.test_metrics;
                    return (
                      <tr key={m.model_id} className={m.is_ordinal ? "bg-[#f4f9ff]" : ""}>
                        <td className="py-2.5 pr-3 font-semibold text-[#234761]">{m.label}</td>
                        <td className="px-2 py-2.5">
                          <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${m.is_ordinal ? "bg-[#167ac6]/15 text-[#0066b3]" : "bg-slate-100 text-slate-700"}`}>
                            {m.is_ordinal ? "Ordinal" : "Nominal"}
                          </span>
                        </td>
                        <td className="px-2 py-2.5 text-right font-semibold tabular-nums text-[#0066b3]">
                          {formatNumberVn(tm.quadratic_weighted_kappa ?? 0, 4)}
                        </td>
                        <td className="px-2 py-2.5 text-right font-semibold tabular-nums text-emerald-800">
                          {formatNumberVn(tm.mean_clinical_cost ?? 0, 4)}
                        </td>
                        <td className="px-2 py-2.5 text-right tabular-nums">
                          {formatNumberVn(tm.ordinal_mae ?? 0, 4)}
                        </td>
                        <td className="px-2 py-2.5 text-right tabular-nums">
                          {formatPctVn(tm.off_by_one_accuracy ?? 0, 2)}
                        </td>
                        <td className="px-2 py-2.5 text-right tabular-nums">
                          {formatPctVn(tm.macro_f1, 2)}
                        </td>
                        <td className="px-2 py-2.5 text-right tabular-nums">
                          {formatPctVn(tm.recall_esi_1, 2)}
                        </td>
                        <td className="pl-2 py-2.5 text-right font-semibold tabular-nums">
                          {tm.critical_undertriage_to_3_5 ?? 0} / {tm.critical_undertriage_to_4_5 ?? 0}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6">
            <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
              <h4 className="mb-3 text-sm font-semibold text-[#234761]">
                Biểu đồ So sánh 4 chỉ số Thứ bậc & An toàn Lâm sàng (Test Độc Lập 2023)
              </h4>
              <img
                src={`${API_BASE}/api/v1/experiments/figures/04_nominal_vs_ordinal_comparison.png`}
                alt="Nominal vs Ordinal Comparison"
                className="w-full rounded-xl border border-[#e4eff8]"
              />
            </div>
            <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
              <h4 className="mb-3 text-sm font-semibold text-[#234761]">
                Ma trận nhầm lẫn trên Tập Test Độc Lập 2023
              </h4>
              <img
                src={`${API_BASE}/api/v1/experiments/figures/05_independent_2023_confusion_matrices.png`}
                alt="Independent 2023 Confusion Matrices"
                className="w-full rounded-xl border border-[#e4eff8]"
              />
            </div>
          </div>
        </div>
      )}

      {/* TAB 0B: Training Loss, Learning Curves & KS/Noise Robustness */}
      {tab === "curves" && (
        <div className="space-y-6">
          {[
            {
              file: "00_so_do_tuan_tu_esi_1_5.png",
              title: "0. Sơ đồ luồng phân loại tuần tự bốn tầng theo thứ tự ESI 1 đến ESI 5",
              desc: "Minh họa trực quan quy trình tiếp nhận dấu hiệu sinh tồn, chỉ số cảnh báo sớm NEWS2/qSOFA và sàng lọc tuần tự từ ESI 1 xuống ESI 5.",
            },
            {
              file: "01_training_loss_curves.png",
              title: "1. Biểu đồ Hội tụ Huấn luyện (Training vs Validation Loss) & Điểm Dừng Sớm (Early Stopping)",
              desc: "Ghi nhận thực tế hàm mất mát theo từng vòng boosting cho Baseline Nominal XGBoost và toàn bộ các tầng trong Sequential Ordinal Cascade.",
            },
            {
              file: "02_learning_curves_sample_size.png",
              title: "2. Đường học (Learning Curve) theo quy mô dữ liệu huấn luyện — Chẩn đoán Bias/Variance",
              desc: "Theo dõi Macro F1 và QWK trên Train vs Validation khi tăng số bệnh nhân huấn luyện từ 20% đến 100%.",
            },
            {
              file: "03_regularization_validation_curve.png",
              title: "3. Đường kiểm định Điều chuẩn (max_depth) — Kiểm soát khoảng cách Quá khớp (Overfit Gap)",
              desc: "Minh chứng cơ sở chọn độ sâu tối ưu max_depth = 4 giúp cân bằng hiệu năng và tránh quá khớp.",
            },
            {
              file: "06_complaint_noise_robustness.png",
              title: "4. Kiểm định thống kê KS-test (ESI 4 vs 5 trên số thuần) & Độ bền Nhiễu Lý do khám (5 seed, 0%–50%)",
              desc: "Trái: toàn bộ 12 biến số có p > 0,05 (p_Holm = 1,00) giữa ESI 4 và ESI 5. Phải: độ bền của nhánh cận trên Tầng 4 khi thiếu/nhiễu văn bản qua 5 seed.",
            },
            {
              file: "07_lda_and_calibration.png",
              title: "5. Chiếu giảm chiều có giám sát LDA (LD1–LD2) & Biểu đồ độ tin cậy Hiệu chỉnh xác suất (Reliability Diagram)",
              desc: "Minh họa sự chồng lấn hình học giữa ESI 4–5 trên không gian LDA và độ hiệu chỉnh xác suất (ECE) trước/sau Isotonic OOF.",
            },
            {
              file: "08_spearman_and_kmeans_pca.png",
              title: "6. Tương quan hạng Spearman 14 biến & Phân cụm không giám sát K-Means trên không gian PCA",
              desc: "Trái: tương quan Spearman giữa sinh hiệu/xét nghiệm và ESI. Phải: chỉ số Silhouette, ARI và NMI của K-Means (ESI 4–5 có ARI ≈ 0).",
            },
          ].map((item) => (
            <div key={item.file} className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
              <h4 className="text-sm font-semibold text-[#234761]">{item.title}</h4>
              <p className="mt-1 mb-3 text-xs text-[#627b90]">{item.desc}</p>
              <img
                src={`${API_BASE}/api/v1/experiments/figures/${item.file}`}
                alt={item.title}
                className="w-full rounded-xl border border-[#e4eff8]"
              />
            </div>
          ))}
        </div>
      )}

      {/* TAB 1: Historical Test */}
      {tab === "test" && activeTestModel && (
        <div className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#d5e5f2] bg-white p-4 shadow-xs">
            <div className="text-xs text-[#526d82]">
              <strong className="text-[#234761]">
                {formatIntVn(data.test_rows)} ca tổng hợp · {data.test_patients} ID mô phỏng
              </strong>{" "}
              (<code>run={String(data.provenance.baseline_run_id)}</code>). Tập test đã từng tiếp xúc trong lịch sử phát triển (
              <code>historical_test_exposure = true</code>).
            </div>
            <select
              aria-label="Chọn mô hình xem chi tiết test"
              value={selectedTestModelId}
              onChange={(e) => setSelectedTestModelId(e.target.value)}
              className="rounded-xl border border-[#c6dcee] bg-[#f8fbfe] px-3 py-1.5 text-xs font-semibold text-[#234761]"
            >
              {data.historical_models.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.label} {m.selected_on_validation ? "(Chốt theo Val)" : ""}
                </option>
              ))}
            </select>
          </div>

          {/* KPI cards */}
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
            {[
              { label: "Test Macro F1", value: formatPctVn(activeTestModel.test_metrics.macro_f1, 2), accent: true },
              { label: "Test Macro Recall", value: formatPctVn(activeTestModel.test_metrics.macro_recall, 2) },
              { label: "ROC-AUC macro OvR", value: formatPctVn(activeTestModel.test_metrics.roc_auc_macro_ovr, 2) },
              { label: "Test Accuracy", value: formatPctVn(activeTestModel.test_metrics.accuracy, 2) },
              {
                label: "ESI 1–2 → 4–5 (Hạ bậc nặng)",
                value: `${activeTestModel.severe_audit.severe_to_4_5} / ${formatIntVn(activeTestModel.severe_audit.severe_rows)}`,
                safe: activeTestModel.severe_audit.severe_to_4_5 === 0,
              },
            ].map((card) => (
              <div
                key={card.label}
                className={`rounded-2xl border p-4 shadow-xs ${
                  card.safe
                    ? "border-emerald-200 bg-emerald-50/70"
                    : card.accent
                    ? "border-[#bddaf1] bg-[#eef7ff]"
                    : "border-[#d5e5f2] bg-white"
                }`}
              >
                <div className="text-xs font-medium text-[#627b90]">{card.label}</div>
                <div
                  className={`mt-1.5 font-display text-2xl font-semibold tabular-nums ${
                    card.safe ? "text-emerald-800" : card.accent ? "text-[#0066b3]" : "text-[#234761]"
                  }`}
                >
                  {card.value}
                </div>
              </div>
            ))}
          </div>

          {/* Charts + Heatmap */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
              <h4 className="mb-1 text-sm font-semibold text-[#234761]">
                Đối chiếu {data.historical_models.length} mô hình trên tập Test gốc (%)
              </h4>
              <p className="mb-4 text-xs text-[#627b90]">
                Gồm 7 mô hình thuần bảng số (0% văn bản) và 1 nhánh cận trên Tầng 4 (+Lý do khám); xem chi tiết phân tách vai trò ở tab Học Thứ Tự & Test 2023.
              </p>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={testChartData} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e4eff8" />
                    <XAxis dataKey="name" tick={{ fill: "#234761", fontSize: 12 }} />
                    <YAxis domain={[70, 100]} tick={{ fill: "#627b90", fontSize: 11 }} unit="%" />
                    <Tooltip formatter={(val: number) => `${val.toFixed(2)}%`} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="macroF1" name="Macro F1" fill="#167ac6" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="macroRecall" name="Macro Recall" fill="#549bd1" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="rocAuc" name="ROC-AUC OvR" fill="#234761" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <ConfusionHeatmap
              matrix={activeTestModel.test_metrics.confusion_matrix}
              title={`Ma trận nhầm lẫn · ${activeTestModel.label}`}
            />
          </div>

          {/* Per-class table */}
          <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
            <h4 className="mb-3 text-sm font-semibold text-[#234761]">
              Chi tiết từng mức ESI trên Test · {activeTestModel.label}
            </h4>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#e2eef8] text-[#627b90]">
                    <th className="py-2 pr-3 font-semibold">Mức ESI</th>
                    <th className="px-3 py-2 text-right font-semibold">Precision</th>
                    <th className="px-3 py-2 text-right font-semibold">Recall</th>
                    <th className="px-3 py-2 text-right font-semibold">F1-Score</th>
                    <th className="pl-3 py-2 text-right font-semibold">Số ca Test</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#f0f6fb]">
                  {["1", "2", "3", "4", "5"].map((lvl) => {
                    const row = activeTestModel.test_metrics.per_class[lvl];
                    return (
                      <tr key={lvl} className="hover:bg-[#f9fcff]">
                        <td className="py-2.5 pr-3 font-semibold text-[#234761]">ESI {lvl}</td>
                        <td className="px-3 py-2.5 text-right tabular-nums">{formatPctVn(row.precision, 2)}</td>
                        <td className="px-3 py-2.5 text-right tabular-nums">{formatPctVn(row.recall, 2)}</td>
                        <td className="px-3 py-2.5 text-right font-semibold tabular-nums text-[#0066b3]">
                          {formatPctVn(row["f1-score"], 2)}
                        </td>
                        <td className="pl-3 py-2.5 text-right tabular-nums text-[#627b90]">
                          {formatIntVn(row.support)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: Lab-Free Study */}
      {tab === "labfree" && data.lab_free_study && (
        <div className="space-y-6">
          <div className="flex items-start gap-3 rounded-2xl border border-amber-200 bg-amber-50/80 p-4 text-xs text-amber-950">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <div>
              <strong>Chỉ đánh giá trên Validation — Chưa mở Test độc lập:</strong> Nghiên cứu{" "}
              <code>study={data.lab_free_study.study_id}</code> đánh giá trên{" "}
              <strong>{formatIntVn(data.lab_free_study.validation_rows)}</strong> ca Validation hợp lệ (tuổi
              18–100, đủ 6 sinh hiệu, <code>SBP &gt; DBP</code>; loại{" "}
              {formatIntVn(data.lab_free_study.excluded_validation_rows)} ca thiếu sinh hiệu).
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
              <div className="text-xs font-medium text-[#627b90]">Mô hình đầy đủ khi để trống Lab</div>
              <div className="mt-1.5 font-display text-2xl font-semibold text-[#234761]">
                {formatIntVn(data.lab_free_study.masked_reference.severe_to_3_5)} ca hạ bậc nặng
              </div>
              <div className="mt-1 text-xs text-[#627b90]">
                Macro F1: <strong>{formatPctVn(data.lab_free_study.masked_reference.macro_f1, 2)}</strong>
              </div>
            </div>
            {data.lab_free_study.promoted_model && (
              <>
                <div className="rounded-2xl border border-emerald-200 bg-emerald-50/70 p-5 shadow-xs">
                  <div className="text-xs font-medium text-emerald-900">
                    {data.lab_free_study.promoted_model.label} (Chốt trên Val)
                  </div>
                  <div className="mt-1.5 font-display text-2xl font-semibold text-emerald-800">
                    {formatIntVn(data.lab_free_study.promoted_model.severe_audit.severe_to_3_5)} ca hạ bậc nặng
                  </div>
                  <div className="mt-1 text-xs text-emerald-900">
                    Giảm{" "}
                    <strong>
                      {(data.lab_free_study.masked_reference.severe_to_3_5 ?? 0) -
                        data.lab_free_study.promoted_model.severe_audit.severe_to_3_5}{" "}
                      ca
                    </strong>{" "}
                    ESI 1–2 bị đoán xuống 3–5 · 0 ca xuống 4–5
                  </div>
                </div>
                <div className="rounded-2xl border border-[#bddaf1] bg-[#eef7ff] p-5 shadow-xs">
                  <div className="text-xs font-medium text-[#526d82]">Val Macro F1 (Không xét nghiệm)</div>
                  <div className="mt-1.5 font-display text-2xl font-semibold text-[#0066b3]">
                    {formatPctVn(data.lab_free_study.promoted_model.validation_metrics.macro_f1, 2)}
                  </div>
                  <div className="mt-1 text-xs text-[#526d82]">
                    Recall ESI 1:{" "}
                    <strong>
                      {formatPctVn(data.lab_free_study.promoted_model.validation_metrics.recall_esi_1, 2)}
                    </strong>{" "}
                    · Recall ESI 2:{" "}
                    <strong>
                      {formatPctVn(data.lab_free_study.promoted_model.validation_metrics.recall_esi_2, 2)}
                    </strong>
                  </div>
                </div>
              </>
            )}
          </div>

          <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
            <h4 className="mb-3 text-sm font-semibold text-[#234761]">
              So sánh 3 ứng viên loại bỏ hoàn toàn 11 biến xét nghiệm trên Validation
            </h4>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#e2eef8] text-[#627b90]">
                    <th className="py-2 pr-3 font-semibold">Ứng viên</th>
                    <th className="px-3 py-2 text-right font-semibold">Val Macro F1</th>
                    <th className="px-3 py-2 text-right font-semibold">Recall ESI 1</th>
                    <th className="px-3 py-2 text-right font-semibold">Recall ESI 2</th>
                    <th className="pl-3 py-2 text-right font-semibold">ESI 1–2 → 3–5</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#f0f6fb]">
                  {Object.entries(data.lab_free_study.candidates).map(([key, cand]) => {
                    const chosen = key === data.lab_free_study?.selected_template;
                    return (
                      <tr key={key} className={chosen ? "bg-[#f0f8ff] font-medium" : ""}>
                        <td className="py-2.5 pr-3 text-[#234761]">
                          {cand.algorithm} · bỏ xét nghiệm
                          {chosen && (
                            <span className="ml-2 rounded bg-[#167ac6]/15 px-1.5 py-0.5 text-[10px] font-semibold text-[#0066b3]">
                              Được chọn
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2.5 text-right tabular-nums">
                          {formatPctVn(cand.validation_metrics.macro_f1, 2)}
                        </td>
                        <td className="px-3 py-2.5 text-right tabular-nums">
                          {formatPctVn(cand.validation_metrics.recall_esi_1, 2)}
                        </td>
                        <td className="px-3 py-2.5 text-right tabular-nums">
                          {formatPctVn(cand.validation_metrics.recall_esi_2, 2)}
                        </td>
                        <td className="pl-3 py-2.5 text-right font-semibold tabular-nums text-[#234761]">
                          {formatIntVn(cand.validation_metrics.severe_to_3_5)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: 10-Split Stability */}
      {tab === "stability" && data.stability_study && (
        <div className="space-y-6">
          <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h4 className="text-sm font-semibold text-[#234761]">
                  Độ ổn định qua {data.stability_study.total_splits} lần chia GroupShuffleSplit (80/20) độc lập
                </h4>
                <p className="text-xs text-[#627b90]">
                  <code>study={data.stability_study.study_id}</code> · {formatIntVn(data.stability_study.total_encounters)} ca ·{" "}
                  {data.stability_study.total_patients} ID mô phỏng · <code>max_patient_overlap = {data.stability_study.max_patient_overlap}</code> · lồng 3-fold OOF CV trong mỗi split.
                </p>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-800">
                <ShieldCheck className="h-3.5 w-3.5" />
                SoftVoting ổn định nhất (SD ±0,21%)
              </span>
            </div>

            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={stabilityChartData} margin={{ top: 10, right: 16, left: -8, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e4eff8" />
                  <XAxis dataKey="name" tick={{ fill: "#234761", fontSize: 12 }} />
                  <YAxis domain={[73, 79]} tick={{ fill: "#627b90", fontSize: 11 }} unit="%" />
                  <Tooltip
                    formatter={(val: number, _k, item) => [
                      `${val.toFixed(2)}% (±${item.payload.sdF1.toFixed(2)}%)`,
                      "Mean Macro F1",
                    ]}
                  />
                  <Bar dataKey="meanF1" name="Mean Macro F1" radius={[6, 6, 0, 0]}>
                    {stabilityChartData.map((entry) => (
                      <Cell
                        key={entry.algo}
                        fill={
                          entry.algo === "SoftVoting"
                            ? "#167ac6"
                            : entry.algo === "XGBoost"
                            ? "#2c5f8a"
                            : "#7aa0bc"
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#e2eef8] text-[#627b90]">
                    <th className="py-2 pr-3 font-semibold">Mô hình</th>
                    <th className="px-3 py-2 text-right font-semibold">Macro F1 (Mean ± SD)</th>
                    <th className="px-3 py-2 text-right font-semibold">Khoảng mô tả 95%</th>
                    <th className="px-3 py-2 text-right font-semibold">ROC-AUC OvR</th>
                    <th className="px-3 py-2 text-right font-semibold">Recall ESI 1</th>
                    <th className="px-3 py-2 text-right font-semibold">Overfit Gap</th>
                    <th className="pl-3 py-2 text-right font-semibold">Thắng / 10</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#f0f6fb]">
                  {stabilityChartData.map((row) => (
                    <tr
                      key={row.algo}
                      className={row.algo === "SoftVoting" ? "bg-[#f0f8ff] font-medium" : ""}
                    >
                      <td className="py-2.5 pr-3 font-semibold text-[#234761]">{row.algo}</td>
                      <td className="px-3 py-2.5 text-right tabular-nums">
                        {formatNumberVn(row.meanF1, 2)}% ± {formatNumberVn(row.sdF1, 2)}%
                      </td>
                      <td className="px-3 py-2.5 text-right tabular-nums text-[#627b90]">
                        [{formatPctVn(row.ciLow, 2)} – {formatPctVn(row.ciHigh, 2)}]
                      </td>
                      <td className="px-3 py-2.5 text-right tabular-nums">{formatPctVn(row.rocAuc, 2)}</td>
                      <td className="px-3 py-2.5 text-right tabular-nums">{formatPctVn(row.recallEsi1, 2)}</td>
                      <td className="px-3 py-2.5 text-right tabular-nums">
                        +{formatPctVn(row.overfitGap, 2)}
                      </td>
                      <td className="pl-3 py-2.5 text-right font-semibold tabular-nums text-[#0066b3]">
                        {row.wins} / 10
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: Specialist ESI 4-5 */}
      {tab === "specialist45" && data.specialist_45_study && (
        <div className="space-y-6">
          <div className="rounded-2xl border border-[#bddaf1] bg-[#eef7ff] p-5 text-sm text-[#234761]">
            <div className="font-semibold text-[#0066b3]">
              Phát hiện khoa học cốt lõi — Bằng chứng chạm trần thông tin dữ liệu (Bayes Ceiling)
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-[#3e5e78]">
              Khi tách riêng cặp <strong>ESI 4 vs ESI 5</strong> và huấn luyện 4 mô hình nhị phân chuyên gia
              (<code>study={data.specialist_45_study.study_id}</code>), <strong>Binary ROC-AUC 4-vs-5 trên Validation</strong>{" "}
              của tất cả mô hình chỉ dao động trong <strong>0,5006 – 0,5179</strong> (sát đường tung đồng xu{" "}
              <strong>0,50</strong>). Điều này chứng minh định lượng rằng trên dữ liệu số không văn bản của FedMML,
              ESI 4 và ESI 5 gần như trùng khớp phân phối sinh hiệu/xét nghiệm; không có ứng viên nào đạt chuẩn Promotion.
            </p>
          </div>

          <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
            <h4 className="mb-3 text-sm font-semibold text-[#234761]">
              Binary ROC-AUC (ESI 4 vs ESI 5) trên Validation so với mốc ngẫu nhiên 0,50
            </h4>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={specialistChartData} margin={{ top: 12, right: 20, left: -8, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e4eff8" />
                  <XAxis dataKey="name" tick={{ fill: "#234761", fontSize: 11 }} />
                  <YAxis domain={[0.45, 0.6]} tick={{ fill: "#627b90", fontSize: 11 }} />
                  <Tooltip formatter={(val: number) => val.toFixed(4)} />
                  <Bar dataKey="aucVal" name="Binary ROC-AUC (4 vs 5)" radius={[6, 6, 0, 0]}>
                    {specialistChartData.map((entry) => (
                      <Cell key={entry.name} fill={entry.isBase ? "#234761" : "#6b9bc2"} />
                    ))}
                  </Bar>
                  <ReferenceLine
                    y={0.5}
                    stroke="#dc2626"
                    strokeWidth={1.75}
                    strokeDasharray="5 5"
                    label={{ value: "Ngẫu nhiên (0,50)", position: "insideBottomRight", fill: "#b91c1c", fontSize: 11, fontWeight: 600 }}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#e2eef8] text-[#627b90]">
                    <th className="py-2 pr-3 font-semibold">Mô hình / Chuyên gia</th>
                    <th className="px-3 py-2 text-right font-semibold">Val Macro F1</th>
                    <th className="px-3 py-2 text-right font-semibold">Val F1 ESI 4</th>
                    <th className="px-3 py-2 text-right font-semibold">Val F1 ESI 5</th>
                    <th className="px-3 py-2 text-right font-semibold">Val Recall ESI 5</th>
                    <th className="pl-3 py-2 text-right font-semibold">Binary AUC (4 vs 5)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#f0f6fb]">
                  {specialistChartData.map((row) => (
                    <tr key={row.name} className={row.isBase ? "bg-[#f0f8ff] font-medium" : ""}>
                      <td className="py-2.5 pr-3 font-semibold text-[#234761]">{row.name}</td>
                      <td className="px-3 py-2.5 text-right tabular-nums">{formatPctVn(row.macroF1, 2)}</td>
                      <td className="px-3 py-2.5 text-right tabular-nums">{formatPctVn(row.f1Esi4, 2)}</td>
                      <td className="px-3 py-2.5 text-right tabular-nums">{formatPctVn(row.f1Esi5, 2)}</td>
                      <td className="px-3 py-2.5 text-right tabular-nums">{formatPctVn(row.recallEsi5, 2)}</td>
                      <td className="pl-3 py-2.5 text-right font-semibold tabular-nums text-amber-800">
                        {formatNumberVn(row.aucVal, 4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
