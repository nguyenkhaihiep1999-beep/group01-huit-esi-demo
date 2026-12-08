import { useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Download, FileSpreadsheet, RefreshCw, ShieldAlert, Upload } from "lucide-react";
import { apiClient } from "../api/client";
import { EsiBadge } from "../components/EsiBadge";
import type { BatchResponse, RegistryResponse } from "../types/api";
import { formatIntVn, formatPctVn } from "../utils/esi";

interface BatchPageProps {
  registry: RegistryResponse;
  selectedModelId: string;
  onSelectModel: (modelId: string) => void;
}

export function BatchPage({ registry, selectedModelId, onSelectModel }: BatchPageProps) {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BatchResponse | null>(null);

  const modelList = useMemo(() => Object.values(registry.models), [registry.models]);

  function downloadTemplateCsv() {
    const cols = registry.schema.input_fields;
    const header = cols.join(",");
    const rows = registry.examples.map((ex) =>
      cols
        .map((c) => {
          const val = ex.input[c];
          if (val === null || val === undefined) return "";
          const str = String(val);
          return str.includes(",") ? `"${str}"` : str;
        })
        .join(","),
    );
    const csv = [header, ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "fedmml_batch_template_5_cases.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  function downloadResultCsv() {
    if (!result) return;
    const header = [
      "row_index",
      "ok",
      "predicted_esi",
      "p_esi_1",
      "p_esi_2",
      "p_esi_3",
      "p_esi_4",
      "p_esi_5",
      "review_status",
      "decision_rule_shifted",
      "emergency_priority",
      "error",
    ].join(",");
    const lines = result.rows.map((r) =>
      [
        r.row_index,
        r.ok,
        r.predicted_esi ?? "",
        r.scores?.["1"]?.toFixed(6) ?? "",
        r.scores?.["2"]?.toFixed(6) ?? "",
        r.scores?.["3"]?.toFixed(6) ?? "",
        r.scores?.["4"]?.toFixed(6) ?? "",
        r.scores?.["5"]?.toFixed(6) ?? "",
        r.review_status ?? "",
        r.decision_rule_shifted ?? "",
        r.emergency_priority ? `"${r.emergency_priority}"` : "",
        r.error ? `"${r.error.replace(/"/g, '""')}"` : "",
      ].join(","),
    );
    const blob = new Blob([[header, ...lines].join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `fedmml_batch_results_${result.model_id}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleRunBatch() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await apiClient.predictBatch(file, selectedModelId);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Không thể xử lý tệp CSV.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 sm:p-6 shadow-xs space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h3 className="text-base font-semibold text-[#234761]">
              Chấm lô CSV mô phỏng (tối đa 500 dòng / lần)
            </h3>
            <p className="mt-1 text-xs text-[#627b90]">
              Tự động lọc bỏ các cột cấm <code>FORBIDDEN</code> (như <code>patient_id</code>,{" "}
              <code>esi_level</code>, <code>clinical_notes</code>) trước khi suy luận; áp dụng đầy đủ kiểm tra
              đầu vào và cờ <code>review_required</code> trên từng dòng.
            </p>
          </div>
          <button
            type="button"
            onClick={downloadTemplateCsv}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[#bdd6ea] bg-[#f8fbfe] px-3.5 py-2 text-xs font-semibold text-[#167ac6] hover:bg-[#eef6fd]"
          >
            <FileSpreadsheet className="h-4 w-4" />
            Tải CSV mẫu (5 ca train)
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
          <div className="md:col-span-5">
            <label className="mb-1.5 block text-xs font-semibold text-[#526d82]">Mô hình áp dụng</label>
            <select
              value={selectedModelId}
              onChange={(e) => {
                setResult(null);
                onSelectModel(e.target.value);
              }}
              className="w-full rounded-xl border border-[#c6dcee] bg-[#f8fbfe] px-3.5 py-2.5 text-sm font-medium text-[#234761]"
            >
              {modelList.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-5">
            <label className="mb-1.5 block text-xs font-semibold text-[#526d82]">Chọn tệp .csv</label>
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={(e) => {
                setResult(null);
                setError(null);
                setFile(e.target.files?.[0] ?? null);
              }}
              className="block w-full rounded-xl border border-[#c6dcee] bg-[#f8fbfe] px-3 py-2 text-xs text-[#234761] file:mr-3 file:rounded-lg file:border-0 file:bg-[#167ac6] file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-white hover:file:bg-[#0f64a8]"
            />
          </div>

          <div className="flex items-end md:col-span-2">
            <button
              type="button"
              disabled={!file || loading}
              onClick={() => void handleRunBatch()}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#167ac6] px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-[#0f64a8] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
              Chấm lô
            </button>
          </div>
        </div>

        {error && (
          <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 p-3 text-xs text-red-800">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {result && (
        <div className="space-y-4">
          {/* Summary KPIs */}
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-2xl border border-[#d5e5f2] bg-white p-4 shadow-xs">
              <div className="text-xs text-[#627b90]">Tổng số dòng</div>
              <div className="mt-1 font-display text-2xl font-semibold text-[#234761]">
                {formatIntVn(result.total_rows)}
              </div>
            </div>
            <div className="rounded-2xl border border-emerald-200 bg-emerald-50/70 p-4 shadow-xs">
              <div className="text-xs text-emerald-900">Hợp lệ & dự đoán thành công</div>
              <div className="mt-1 font-display text-2xl font-semibold text-emerald-800">
                {formatIntVn(result.succeeded_rows)}
              </div>
            </div>
            <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-4 shadow-xs">
              <div className="text-xs text-amber-900">Gắn cờ Cần xem xét</div>
              <div className="mt-1 font-display text-2xl font-semibold text-amber-800">
                {formatIntVn(result.review_required_rows)}
              </div>
            </div>
            <div className="rounded-2xl border border-red-200 bg-red-50/70 p-4 shadow-xs">
              <div className="text-xs text-red-900">Dòng lỗi đầu vào</div>
              <div className="mt-1 font-display text-2xl font-semibold text-red-800">
                {formatIntVn(result.failed_rows)}
              </div>
            </div>
          </div>

          {result.stripped_forbidden_columns.length > 0 && (
            <div className="flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-950">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
              <span>
                Đã tự động loại bỏ các cột cấm chống leakage trước khi dự đoán:{" "}
                <strong>{result.stripped_forbidden_columns.join(", ")}</strong>.
              </span>
            </div>
          )}

          {/* Distribution & Download */}
          <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-[#234761]">Phân bố ESI dự đoán:</span>
                {[1, 2, 3, 4, 5].map((lvl) => (
                  <span
                    key={lvl}
                    className="rounded-lg border border-[#dceaf6] bg-[#f8fbfe] px-2.5 py-1 text-xs tabular-nums text-[#234761]"
                  >
                    ESI {lvl}: <strong>{result.esi_distribution[String(lvl)] ?? 0}</strong>
                  </span>
                ))}
              </div>
              <button
                type="button"
                onClick={downloadResultCsv}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#167ac6] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#0f64a8]"
              >
                <Download className="h-3.5 w-3.5" />
                Tải kết quả (.csv)
              </button>
            </div>

            <div className="max-h-96 overflow-auto">
              <table className="w-full min-w-[680px] text-left text-xs">
                <thead className="sticky top-0 bg-white">
                  <tr className="border-b border-[#e2eef8] text-[#627b90]">
                    <th className="py-2 pr-2 font-semibold">Dòng</th>
                    <th className="px-2 py-2 font-semibold">Kết quả</th>
                    <th className="px-2 py-2 text-right font-semibold">Điểm cao nhất</th>
                    <th className="px-2 py-2 font-semibold">Trạng thái xem xét</th>
                    <th className="pl-2 py-2 font-semibold">Chi tiết / Lỗi</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#f0f6fb]">
                  {result.rows.map((row) => {
                    const topScore = row.scores ? Math.max(...Object.values(row.scores)) : null;
                    return (
                      <tr key={row.row_index} className="hover:bg-[#f9fcff]">
                        <td className="py-2 pr-2 font-mono text-[#627b90]">#{row.row_index}</td>
                        <td className="px-2 py-2">
                          {row.ok && row.predicted_esi ? (
                            <EsiBadge level={row.predicted_esi} size="sm" />
                          ) : (
                            <span className="rounded bg-red-100 px-2 py-0.5 text-[11px] font-semibold text-red-800">
                              Từ chối
                            </span>
                          )}
                        </td>
                        <td className="px-2 py-2 text-right tabular-nums text-[#526d82]">
                          {topScore !== null ? formatPctVn(topScore, 1) : "—"}
                        </td>
                        <td className="px-2 py-2">
                          {row.ok ? (
                            row.review_status === "review_required" ? (
                              <span className="inline-flex items-center gap-1 rounded bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-900">
                                <AlertTriangle className="h-3 w-3" />
                                Cần xem xét
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 rounded bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-800">
                                <CheckCircle2 className="h-3 w-3" />
                                Tham khảo
                              </span>
                            )
                          ) : (
                            "—"
                          )}
                        </td>
                        <td className="pl-2 py-2 text-[#526d82]">
                          {row.error ?? (row.review_reasons.length > 0 ? row.review_reasons.join(" ") : "Hợp lệ")}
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
    </div>
  );
}
