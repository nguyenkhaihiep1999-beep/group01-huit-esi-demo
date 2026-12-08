import { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  FileText,
  Info,
  Lock,
  Printer,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Trash2,
} from "lucide-react";
import { apiClient } from "../api/client";
import { EsiBadge } from "../components/EsiBadge";
import { ScoreBars } from "../components/ScoreBars";
import type { CompareResponse, ExampleCase, PredictResponse, RegistryResponse } from "../types/api";
import {
  displayValue,
  ESI_META,
  formatPctVn,
  formatTimestampGmt7,
  localDateTimeDefaults,
} from "../utils/esi";

interface TriagePageProps {
  registry: RegistryResponse;
  selectedModelId: string;
  onSelectModel: (modelId: string) => void;
}

type InputMode = "example" | "manual";

interface ManualState {
  age: string;
  sex: string;
  country: string;
  site_id: string;
  arrival_date: string;
  arrival_time: string;
  chief_complaint: string;
  vitals: Record<string, string>;
  labs: Record<string, string>;
  sampleOriginId: string | null;
}

function emptyManualState(registry: RegistryResponse): ManualState {
  const { date, time } = localDateTimeDefaults();
  const vitals: Record<string, string> = {};
  for (const field of registry.schema.vitals) vitals[field] = "";
  const labs: Record<string, string> = {};
  for (const field of registry.schema.labs) labs[field] = "";
  return {
    age: "",
    sex: "",
    country: "",
    site_id: "",
    arrival_date: date,
    arrival_time: time,
    chief_complaint: "",
    vitals,
    labs,
    sampleOriginId: null,
  };
}

function fillFromExample(registry: RegistryResponse, example: ExampleCase): ManualState {
  const ts = String(example.input.arrival_timestamp ?? "");
  const [datePart = "", timeRaw = ""] = ts.replace("T", " ").split(" ");
  const timePart = timeRaw.slice(0, 5);
  const vitals: Record<string, string> = {};
  for (const field of registry.schema.vitals) {
    const val = example.input[field];
    vitals[field] = val === null || val === undefined ? "" : String(val);
  }
  const labs: Record<string, string> = {};
  for (const field of registry.schema.labs) {
    const val = example.input[field];
    labs[field] = val === null || val === undefined ? "" : String(val);
  }
  return {
    age: example.input.age === null || example.input.age === undefined ? "" : String(example.input.age),
    sex: example.input.sex ? String(example.input.sex) : "",
    country: example.input.country ? String(example.input.country) : "",
    site_id: example.input.site_id !== null && example.input.site_id !== undefined ? String(example.input.site_id) : "",
    arrival_date: datePart,
    arrival_time: timePart,
    chief_complaint: example.input.chief_complaint ? String(example.input.chief_complaint) : "",
    vitals,
    labs,
    sampleOriginId: example.id,
  };
}

function buildManualPayload(state: ManualState): Record<string, string | number | null> {
  const payload: Record<string, string | number | null> = {
    age: state.age.trim() === "" ? null : state.age.trim(),
    sex: state.sex.trim() === "" ? null : state.sex.trim(),
    country: state.country.trim() === "" ? null : state.country.trim(),
    site_id: state.site_id.trim() === "" ? null : state.site_id.trim(),
    arrival_timestamp:
      state.arrival_date && state.arrival_time
        ? `${state.arrival_date}T${state.arrival_time}:00`
        : null,
    chief_complaint: state.chief_complaint.trim() === "" ? "" : state.chief_complaint.trim(),
  };
  for (const [k, v] of Object.entries(state.vitals)) {
    payload[k] = v.trim() === "" ? null : v.trim();
  }
  for (const [k, v] of Object.entries(state.labs)) {
    payload[k] = v.trim() === "" ? null : v.trim();
  }
  return payload;
}

export function TriagePage({ registry, selectedModelId, onSelectModel }: TriagePageProps) {
  const [mode, setMode] = useState<InputMode>("example");
  const [selectedExampleId, setSelectedExampleId] = useState<string>(registry.examples[0]?.id ?? "");
  const [manualExampleId, setManualExampleId] = useState<string>(registry.examples[0]?.id ?? "");
  const [manual, setManual] = useState<ManualState>(() => emptyManualState(registry));
  const [compareAll, setCompareAll] = useState<boolean>(true);
  const [showFullExample, setShowFullExample] = useState<boolean>(false);
  const [showLabsDrawer, setShowLabsDrawer] = useState<boolean>(false);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [singleResult, setSingleResult] = useState<PredictResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);
  const [activeExample, setActiveExample] = useState<ExampleCase | null>(null);
  const [resultModelId, setResultModelId] = useState<string | null>(null);

  const currentExample = useMemo(
    () => registry.examples.find((ex) => ex.id === selectedExampleId) ?? registry.examples[0],
    [registry.examples, selectedExampleId],
  );

  // Stale-result guard: clear active predictions immediately on ANY input/model/mode change.
  const clearResult = () => {
    setSingleResult(null);
    setCompareResult(null);
    setActiveExample(null);
    setResultModelId(null);
    setError(null);
  };

  // Match Streamlit safety guard: editing a filled train example clears locked sample labs
  // so stale labs from another acuity tier are never silently submitted with edited vitals.
  const updateManualField = (updater: (prev: ManualState) => ManualState) => {
    clearResult();
    setManual((prev) => {
      const next = updater(prev);
      if (prev.sampleOriginId) {
        const clearedLabs: Record<string, string> = {};
        for (const k of Object.keys(prev.labs)) clearedLabs[k] = "";
        return { ...next, labs: clearedLabs, sampleOriginId: null };
      }
      return next;
    });
  };

  // Also ensure switching model from parent immediately invalidates old prediction.
  const effectivePrimary = resultModelId === selectedModelId ? singleResult : null;
  const effectiveCompare = resultModelId === selectedModelId ? compareResult : null;

  const modelList = useMemo(() => Object.values(registry.models), [registry.models]);

  const inlineManualWarnings = useMemo(() => {
    const warnings: string[] = [];
    const sbp = Number(manual.vitals.systolic_bp?.replace(",", "."));
    const dbp = Number(manual.vitals.diastolic_bp?.replace(",", "."));
    if (manual.vitals.systolic_bp && manual.vitals.diastolic_bp && Number.isFinite(sbp) && Number.isFinite(dbp) && sbp <= dbp) {
      warnings.push("Huyết áp tâm thu phải lớn hơn huyết áp tâm trương.");
    }
    const ageNum = Number(manual.age.replace(",", "."));
    if (manual.age.trim() !== "" && Number.isFinite(ageNum) && (ageNum < 18 || ageNum > 100)) {
      warnings.push("Tuổi nằm ngoài phạm vi hỗ trợ 18–100 của dữ liệu huấn luyện tổng hợp.");
    }
    return warnings;
  }, [manual]);

  async function runPrediction(payload: Record<string, string | number | null>, example: ExampleCase | null) {
    setLoading(true);
    setError(null);
    try {
      if (compareAll) {
        const res = await apiClient.predictCompare(selectedModelId, payload);
        setCompareResult(res);
        setSingleResult(res.primary);
      } else {
        const res = await apiClient.predictSingle(selectedModelId, payload);
        setSingleResult(res);
        setCompareResult(null);
      }
      setActiveExample(example);
      setResultModelId(selectedModelId);
    } catch (err) {
      clearResult();
      setError(err instanceof Error ? err.message : "Không thể thực hiện dự đoán.");
    } finally {
      setLoading(false);
    }
  }

  async function handleToggleCompare(next: boolean) {
    setCompareAll(next);
    if (next && effectivePrimary && !effectiveCompare) {
      await runPrediction(effectivePrimary.payload, activeExample);
    }
  }

  function handleDownloadJson() {
    if (!effectivePrimary) return;
    const bundle = {
      primary: effectivePrimary,
      comparisons: effectiveCompare ? effectiveCompare.comparisons : [effectivePrimary],
      consensus: effectiveCompare?.consensus ?? null,
      example: activeExample,
      input_mode: mode,
      exported_at_utc: new Date().toISOString(),
      demo_version: effectivePrimary.demo_version,
    };
    const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `fedmml_esi_${effectivePrimary.predicted_esi}_${effectivePrimary.model_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const sexLabel = (v: string | number | null | undefined) =>
    v === "M" ? "Nam" : v === "F" ? "Nữ" : displayValue(v);

  return (
    <div className="space-y-6">
      {/* Print watermark */}
      <div className="print-watermark hidden print-only">CHỈ DÙNG NGHIÊN CỨU · DỮ LIỆU TỔNG HỢP</div>

      {/* Top model selector strip */}
      <section className="no-print rounded-2xl border border-[#d5e5f2] bg-white p-4 sm:p-5 shadow-xs">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="space-y-1">
            <div className="text-xs font-semibold uppercase tracking-wider text-[#167ac6]">
              Mô hình suy luận đang chọn (SHA-256 Verified)
            </div>
            <p className="text-xs text-[#627b90]">
              Toàn bộ {modelList.length} pipeline đã khóa từ <code className="rounded bg-[#eef6fd] px-1.5 py-0.5 text-[#234761]">run={String(registry.provenance.baseline_run_id)}</code> (gồm 4 mô hình Học Thứ Tự ESI 1→5 mới và 4 mô hình Nominal đối chứng).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <select
              aria-label="Chọn mô hình"
              value={selectedModelId}
              onChange={(e) => {
                clearResult();
                onSelectModel(e.target.value);
              }}
              className="rounded-xl border border-[#c6dcee] bg-[#f8fbfe] px-3.5 py-2 text-sm font-medium text-[#234761] focus:border-[#167ac6] focus:outline-none focus:ring-2 focus:ring-[#167ac6]/20"
            >
              {modelList.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.label}
                  {m.model_id === registry.selected_model ? " (Mặc định · Val)" : ""}
                  {!m.uses_labs ? " (Chỉ sinh hiệu)" : ""}
                </option>
              ))}
            </select>

            <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-[#d5e5f2] bg-[#f8fbfe] px-3 py-2 text-xs font-medium text-[#234761]">
              <input
                type="checkbox"
                checked={compareAll}
                onChange={(e) => void handleToggleCompare(e.target.checked)}
                className="h-4 w-4 rounded border-[#b8d2e8] text-[#167ac6] focus:ring-[#167ac6]"
              />
              So sánh cả {modelList.length} mô hình
            </label>
          </div>
        </div>
      </section>

      {/* Main 2-column workspace */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left column: Input form */}
        <section className="no-print xl:col-span-6 space-y-4">
          <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 sm:p-6 shadow-xs">
            {/* Mode Switcher */}
            <div className="mb-5 flex items-center justify-between gap-3 border-b border-[#e4eff8] pb-4">
              <div className="inline-flex rounded-xl bg-[#edf5fc] p-1">
                <button
                  type="button"
                  onClick={() => {
                    clearResult();
                    setMode("example");
                  }}
                  className={`rounded-lg px-3.5 py-1.5 text-sm font-semibold transition ${
                    mode === "example"
                      ? "bg-white text-[#167ac6] shadow-xs"
                      : "text-[#526d82] hover:text-[#234761]"
                  }`}
                >
                  Ca mẫu FedMML
                </button>
                <button
                  type="button"
                  onClick={() => {
                    clearResult();
                    setMode("manual");
                  }}
                  className={`rounded-lg px-3.5 py-1.5 text-sm font-semibold transition ${
                    mode === "manual"
                      ? "bg-white text-[#167ac6] shadow-xs"
                      : "text-[#526d82] hover:text-[#234761]"
                  }`}
                >
                  Nhập thủ công
                </button>
              </div>
              <span className="text-xs text-[#627b90] hidden sm:inline">
                {mode === "example" ? "5 ca tổng hợp từ tập train" : "Đủ 6 sinh hiệu · Khóa xét nghiệm"}
              </span>
            </div>

            {mode === "example" && currentExample ? (
              <div className="space-y-5">
                <div>
                  <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-[#526d82]">
                    Chọn ca khám mẫu (tập Train)
                  </label>
                  <select
                    value={selectedExampleId}
                    onChange={(e) => {
                      clearResult();
                      setSelectedExampleId(e.target.value);
                    }}
                    className="w-full rounded-xl border border-[#c6dcee] bg-[#f8fbfe] px-3.5 py-2.5 text-sm font-medium text-[#234761] focus:border-[#167ac6] focus:outline-none focus:ring-2 focus:ring-[#167ac6]/20"
                  >
                    {registry.examples.map((ex, idx) => (
                      <option key={ex.id} value={ex.id}>
                        Ca {String(idx + 1).padStart(2, "0")} · Nhãn tham khảo ESI {ex.observed_esi} ({ESI_META[ex.observed_esi]?.name})
                      </option>
                    ))}
                  </select>
                </div>

                {/* Case vitals snapshot */}
                <div className="rounded-xl border border-[#e2eef8] bg-[#f8fbfe] p-4">
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <div className="text-sm font-semibold text-[#234761]">
                      {displayValue(currentExample.input.age)} tuổi{" "}
                      <span className="font-normal text-[#627b90]">
                        · {sexLabel(currentExample.input.sex)} · {displayValue(currentExample.input.country)} · Cơ sở {displayValue(currentExample.input.site_id)}
                      </span>
                    </div>
                    <EsiBadge level={currentExample.observed_esi} size="sm" />
                  </div>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    {[
                      {
                        label: "Huyết áp",
                        val: `${displayValue(currentExample.input.systolic_bp)}/${displayValue(currentExample.input.diastolic_bp)}`,
                        unit: "mmHg",
                      },
                      { label: "Nhịp tim", val: displayValue(currentExample.input.heart_rate), unit: "lần/phút" },
                      { label: "Nhiệt độ", val: displayValue(currentExample.input.temperature), unit: "°C" },
                      { label: "SpO₂", val: displayValue(currentExample.input.spo2), unit: "%" },
                    ].map((tile) => (
                      <div key={tile.label} className="rounded-lg border border-[#dceaf6] bg-white p-2.5">
                        <div className="text-[11px] text-[#627b90]">{tile.label}</div>
                        <div className="mt-0.5 text-base font-semibold tabular-nums text-[#234761]">
                          {tile.val}
                        </div>
                        <div className="text-[11px] text-[#7c95aa]">{tile.unit}</div>
                      </div>
                    ))}
                  </div>
                </div>

                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void runPrediction(currentExample.input, currentExample)}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#167ac6] px-4 py-3 text-sm font-semibold text-white transition hover:bg-[#0f64a8] disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                  {loading ? "Đang chạy suy luận..." : "Dự đoán ca mẫu"}
                </button>

                {/* Collapsible full details */}
                <div className="rounded-xl border border-[#e2eef8]">
                  <button
                    type="button"
                    onClick={() => setShowFullExample((prev) => !prev)}
                    className="flex w-full items-center justify-between px-4 py-3 text-left text-xs font-semibold text-[#234761] hover:bg-[#f8fbfe]"
                  >
                    <span>Thông tin đầy đủ của ca mẫu (nhãn tham khảo không đưa vào mô hình)</span>
                    {showFullExample ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                  </button>
                  {showFullExample && (
                    <div className="max-h-72 overflow-y-auto border-t border-[#e2eef8] px-4 py-3">
                      <div className="grid grid-cols-1 gap-x-6 gap-y-1.5 text-xs sm:grid-cols-2">
                        {Object.entries(currentExample.input).map(([field, val]) => (
                          <div
                            key={field}
                            className="flex items-center justify-between border-b border-[#f0f6fb] py-1"
                          >
                            <span className="text-[#627b90]">
                              {registry.schema.field_labels[field] ?? field}
                            </span>
                            <span className="font-medium tabular-nums text-[#234761]">
                              {field === "sex" ? sexLabel(val) : displayValue(val)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            ) : (
              /* Manual mode */
              <form
                className="space-y-5"
                onSubmit={(e) => {
                  e.preventDefault();
                  void runPrediction(buildManualPayload(manual), null);
                }}
              >
                {/* Quick fill helpers */}
                <div className="flex flex-col gap-2 rounded-xl border border-[#e2eef8] bg-[#f8fbfe] p-3 sm:flex-row sm:items-center">
                  <select
                    aria-label="Ca minh họa để điền"
                    value={manualExampleId}
                    onChange={(e) => setManualExampleId(e.target.value)}
                    className="flex-1 rounded-lg border border-[#cde0f0] bg-white px-2.5 py-1.5 text-xs font-medium text-[#234761]"
                  >
                    {registry.examples.map((ex, idx) => (
                      <option key={ex.id} value={ex.id}>
                        Ca {String(idx + 1).padStart(2, "0")} · Dữ liệu tổng hợp ESI {ex.observed_esi}
                      </option>
                    ))}
                  </select>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        clearResult();
                        const ex = registry.examples.find((item) => item.id === manualExampleId);
                        if (ex) setManual(fillFromExample(registry, ex));
                      }}
                      className="rounded-lg border border-[#bdd6ea] bg-white px-3 py-1.5 text-xs font-semibold text-[#167ac6] hover:bg-[#eef6fd]"
                    >
                      Điền ca minh họa
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        clearResult();
                        setManual(emptyManualState(registry));
                      }}
                      className="inline-flex items-center gap-1 rounded-lg border border-[#dce7f2] bg-white px-2.5 py-1.5 text-xs font-medium text-[#526d82] hover:bg-slate-50"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      Xóa
                    </button>
                  </div>
                </div>

                {manual.sampleOriginId && (
                  <p className="text-xs text-[#167ac6]">
                    Đang hiển thị bản sao ca train ({manual.sampleOriginId}); 11 ô xét nghiệm giữ giá trị gốc ở chế độ chỉ đọc.
                  </p>
                )}

                {/* Demographics & arrival */}
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-[#526d82]">
                      Tuổi (18–100) <span className="text-red-500">*</span>
                    </label>
                    <input
                      type="text"
                      inputMode="decimal"
                      placeholder="VD: 54"
                      value={manual.age}
                      onChange={(e) => updateManualField((prev) => ({ ...prev, age: e.target.value }))}
                      className="w-full rounded-lg border border-[#c6dcee] px-3 py-2 text-sm tabular-nums focus:border-[#167ac6] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-[#526d82]">Giới tính</label>
                    <select
                      value={manual.sex}
                      onChange={(e) => updateManualField((prev) => ({ ...prev, sex: e.target.value }))}
                      className="w-full rounded-lg border border-[#c6dcee] bg-white px-2.5 py-2 text-sm focus:border-[#167ac6] focus:outline-none"
                    >
                      <option value="">Chưa chọn</option>
                      {registry.categories.sex.map((s) => (
                        <option key={s} value={s}>
                          {sexLabel(s)}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-[#526d82]">Quốc gia</label>
                    <select
                      value={manual.country}
                      onChange={(e) => updateManualField((prev) => ({ ...prev, country: e.target.value }))}
                      className="w-full rounded-lg border border-[#c6dcee] bg-white px-2.5 py-2 text-sm focus:border-[#167ac6] focus:outline-none"
                    >
                      <option value="">Chưa chọn</option>
                      {registry.categories.country.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-[#526d82]">Cơ sở</label>
                    <select
                      value={manual.site_id}
                      onChange={(e) => updateManualField((prev) => ({ ...prev, site_id: e.target.value }))}
                      className="w-full rounded-lg border border-[#c6dcee] bg-white px-2.5 py-2 text-sm focus:border-[#167ac6] focus:outline-none"
                    >
                      <option value="">Chưa chọn</option>
                      {registry.categories.site_id.map((id) => (
                        <option key={id} value={String(id)}>
                          Cơ sở {id}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-[#526d82]">Ngày tiếp nhận</label>
                    <input
                      type="date"
                      value={manual.arrival_date}
                      onChange={(e) => {
                        clearResult();
                        setManual((prev) => ({ ...prev, arrival_date: e.target.value }));
                      }}
                      className="w-full rounded-lg border border-[#c6dcee] px-3 py-2 text-sm tabular-nums focus:border-[#167ac6] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-[#526d82]">Giờ tiếp nhận (giờ địa phương)</label>
                    <input
                      type="time"
                      value={manual.arrival_time}
                      onChange={(e) => {
                        clearResult();
                        setManual((prev) => ({ ...prev, arrival_time: e.target.value }));
                      }}
                      className="w-full rounded-lg border border-[#c6dcee] px-3 py-2 text-sm tabular-nums focus:border-[#167ac6] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-[#526d82]">
                      Lý do khám tiếp nhận (Tầng 4)
                    </label>
                    <select
                      value={manual.chief_complaint}
                      onChange={(e) => {
                        clearResult();
                        setManual((prev) => ({ ...prev, chief_complaint: e.target.value }));
                      }}
                      className="w-full rounded-lg border border-[#c6dcee] bg-white px-2.5 py-2 text-sm focus:border-[#167ac6] focus:outline-none"
                    >
                      <option value="">Không nhập (Thuần bảng số)</option>
                      {(registry.known_complaints ?? []).map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {/* Vitals */}
                <div>
                  <div className="mb-2 flex items-center justify-between">
                    <h4 className="text-xs font-semibold uppercase tracking-wide text-[#234761]">
                      Dấu hiệu sinh tồn (bắt buộc 6 sinh hiệu đo được)
                    </h4>
                    <span className="text-[11px] text-[#627b90]">Điểm đau có thể để trống</span>
                  </div>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                    {registry.schema.vitals.map((field) => {
                      const isCore = registry.schema.core_vitals.includes(field);
                      const [low, high] = registry.schema.bounds[field] ?? [];
                      return (
                        <div key={field} className="flex flex-col justify-between">
                          <label className="mb-1 block text-xs font-medium leading-snug text-[#526d82]">
                            {registry.schema.field_labels[field] ?? field}{" "}
                            {isCore && <span className="text-red-500">*</span>}
                          </label>
                          <input
                            type="text"
                            inputMode="decimal"
                            placeholder={low !== undefined ? `${low}–${high}` : ""}
                            value={manual.vitals[field] ?? ""}
                            onChange={(e) =>
                              updateManualField((prev) => ({
                                ...prev,
                                vitals: { ...prev.vitals, [field]: e.target.value },
                              }))
                            }
                            className="w-full rounded-lg border border-[#c6dcee] px-3 py-2 text-sm tabular-nums focus:border-[#167ac6] focus:outline-none"
                          />
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Read-only locked labs */}
                <div className="rounded-xl border border-[#e2eef8]">
                  <button
                    type="button"
                    onClick={() => setShowLabsDrawer((prev) => !prev)}
                    className="flex w-full items-center justify-between px-4 py-3 text-left text-xs font-semibold text-[#526d82] hover:bg-[#f8fbfe]"
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <Lock className="h-3.5 w-3.5 text-[#7c95aa]" />
                      Xét nghiệm (11 chỉ số — khóa nhập thủ công vì nguồn chưa xác nhận đơn vị)
                    </span>
                    {showLabsDrawer ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                  </button>
                  {showLabsDrawer && (
                    <div className="border-t border-[#e2eef8] bg-[#f9fcff] p-4">
                      <p className="mb-3 text-xs text-[#627b90]">
                        Chỉ hiển thị giá trị gốc khi bạn nhấn <strong>Điền ca minh họa</strong> (tự xóa khi bạn chỉnh sửa sinh hiệu). Nếu không có xét nghiệm, hãy chọn mô hình{" "}
                        <strong>Tuần tự ESI 1→5 · Tiếp nhận T0 (Không XN)</strong>.
                      </p>
                      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                        {registry.schema.labs.map((field) => (
                          <div key={field}>
                            <label className="mb-1 block text-[11px] font-medium text-[#7c95aa]">
                              {registry.schema.field_labels[field] ?? field}
                            </label>
                            <input
                              type="text"
                              disabled
                              value={manual.labs[field] ?? ""}
                              placeholder="Khóa nhập tay"
                              className="w-full cursor-not-allowed rounded-lg border border-[#e2ecf5] bg-[#f1f6fb] px-2.5 py-1.5 text-xs tabular-nums text-[#627b90]"
                            />
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {inlineManualWarnings.length > 0 && (
                  <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                    {inlineManualWarnings.map((w) => (
                      <div key={w} className="flex items-start gap-2">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <span>{w}</span>
                      </div>
                    ))}
                  </div>
                )}

                <button
                  type="submit"
                  disabled={loading}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#167ac6] px-4 py-3 text-sm font-semibold text-white transition hover:bg-[#0f64a8] disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Activity className="h-4 w-4" />}
                  {loading ? "Đang kiểm tra & dự đoán..." : "Xem dự đoán"}
                </button>
              </form>
            )}

            {error && (
              <div
                role="alert"
                className="mt-4 flex items-start gap-2.5 rounded-xl border border-red-200 bg-red-50 p-3.5 text-sm text-red-800"
              >
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{error}</span>
              </div>
            )}
          </div>
        </section>

        {/* Right column: Prediction result & comparison */}
        <section className="xl:col-span-6 space-y-4">
          {!effectivePrimary ? (
            <div className="flex min-h-[420px] flex-col items-center justify-center rounded-2xl border border-dashed border-[#c5dcef] bg-white/75 p-8 text-center">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-[#eaf4fc] text-[#167ac6]">
                <FileText className="h-6 w-6" />
              </div>
              <h3 className="font-display text-xl font-medium text-[#234761]">
                Chưa có kết quả dự đoán hiện hành
              </h3>
              <p className="mt-2 max-w-md text-sm text-[#627b90]">
                Chọn ca mẫu hoặc điền đầy đủ tuổi (18–100) và 6 dấu hiệu sinh tồn rồi bấm nút dự đoán.
                Mọi chỉnh sửa đầu vào sẽ tự động xóa kết quả cũ để tránh nhầm lẫn.
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              {/* Primary Result Card */}
              <div className="rounded-2xl border border-[#c4ddf2] bg-gradient-to-b from-[#eef7ff] to-white p-5 sm:p-6 shadow-xs">
                <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#d9e9f7] pb-4">
                  <div>
                    <div className="text-xs font-semibold uppercase tracking-wider text-[#167ac6]">
                      Kết quả phân loại tham khảo
                    </div>
                    <div className="mt-1 text-xs text-[#627b90]">
                      Lần dự đoán: {formatTimestampGmt7(effectivePrimary.created_at_utc)} (GMT+7) · bản{" "}
                      {effectivePrimary.demo_version}
                    </div>
                  </div>
                  <div className="no-print flex items-center gap-2">
                    <button
                      type="button"
                      onClick={handleDownloadJson}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-[#bdd6ea] bg-white px-3 py-1.5 text-xs font-semibold text-[#234761] hover:bg-[#f0f7fe]"
                    >
                      <Download className="h-3.5 w-3.5 text-[#167ac6]" />
                      Lưu JSON
                    </button>
                    <button
                      type="button"
                      onClick={() => window.print()}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-[#bdd6ea] bg-white px-3 py-1.5 text-xs font-semibold text-[#234761] hover:bg-[#f0f7fe]"
                    >
                      <Printer className="h-3.5 w-3.5 text-[#167ac6]" />
                      In phiếu
                    </button>
                  </div>
                </div>

                {/* Review alert banner */}
                <div className="mt-4">
                  {effectivePrimary.review.status === "review_required" ? (
                    <div className="rounded-xl border border-amber-300 bg-amber-50 p-3.5 text-xs text-amber-950">
                      <div className="mb-1 flex items-center gap-2 font-semibold text-amber-900">
                        <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
                        <span>{effectivePrimary.review.label}</span>
                      </div>
                      <ul className="list-disc space-y-1 pl-5 leading-relaxed">
                        {effectivePrimary.review.reasons.map((reason) => (
                          <li key={reason}>{reason}</li>
                        ))}
                      </ul>
                    </div>
                  ) : (
                    <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50/70 px-3.5 py-2.5 text-xs text-emerald-900">
                      <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
                      <span>
                        <strong>{effectivePrimary.review.label}</strong> · Không kích hoạt cờ xem xét kỹ thuật
                        (vẫn chưa có xác nhận lâm sàng).
                      </span>
                    </div>
                  )}
                </div>

                {/* ESI metric & scores */}
                <div className="mt-5 grid grid-cols-1 gap-6 md:grid-cols-12">
                  <div className="md:col-span-5 space-y-3">
                    <div className="rounded-xl border border-[#d6e7f5] bg-white p-4">
                      <div className="text-xs font-medium text-[#627b90]">ESI dự đoán</div>
                      <div className="mt-2 font-display text-4xl font-semibold text-[#0066b3]">
                        ESI {effectivePrimary.predicted_esi}
                      </div>
                      <div className="mt-2">
                        <EsiBadge level={effectivePrimary.predicted_esi} showName size="sm" />
                      </div>
                      <div className="mt-3 border-t border-[#eef5fb] pt-2.5 text-xs text-[#526d82]">
                        <div>
                          Mô hình: <strong>{effectivePrimary.model_label}</strong>
                        </div>
                        {activeExample && (
                          <div className="mt-1">
                            Nhãn tham khảo ca mẫu: <strong>ESI {activeExample.observed_esi}</strong>
                          </div>
                        )}
                      </div>
                    </div>

                    {effectivePrimary.missing_fields.length > 0 && (
                      <div className="rounded-xl border border-[#dce9f5] bg-white p-3 text-xs text-[#526d82]">
                        <div className="font-semibold text-[#234761]">
                          Thiếu {effectivePrimary.missing_fields.length} chỉ số đầu vào
                        </div>
                        <p className="mt-1 leading-relaxed text-[#627b90]">
                          {effectivePrimary.missing_fields
                            .map((f) => registry.schema.field_labels[f] ?? f)
                            .join(", ")}
                          . Kết quả phụ thuộc cơ chế xử lý khuyết (median ở LR/RF hoặc nhánh NaN gốc ở XGBoost).
                        </p>
                      </div>
                    )}

                    {!effectivePrimary.uses_labs && (
                      <div className="rounded-xl border border-sky-200 bg-sky-50/70 p-3 text-xs text-sky-900">
                        <strong>Chế độ Tiếp nhận T0 (không xét nghiệm):</strong> Đã bỏ qua hoàn toàn 11 biến xét nghiệm đầu vào.
                      </div>
                    )}
                    {effectivePrimary.uses_labs && !effectivePrimary.uses_complaint_stage4 && (
                      <div className="rounded-xl border border-[#dce9f5] bg-[#f8fbfe] p-3 text-xs text-[#526d82]">
                        <strong>Chế độ thuần bảng số (0% văn bản):</strong> Đã bỏ qua trường lý do khám <code>chief_complaint</code>.
                      </div>
                    )}
                  </div>

                  <div className="md:col-span-7 space-y-3">
                    <div className="text-xs font-semibold uppercase tracking-wide text-[#234761]">
                      Điểm đầu ra thô theo 5 mức ESI
                    </div>
                    <ScoreBars
                      scores={effectivePrimary.scores}
                      predictedEsi={effectivePrimary.predicted_esi}
                      decisionShifted={effectivePrimary.review.decision_rule_shifted}
                      topRawEsi={effectivePrimary.review.top_two[0]?.esi_level ?? effectivePrimary.predicted_esi}
                      topRawScore={effectivePrimary.review.top_two[0]?.score ?? 0}
                    />
                    <div className="space-y-1 pt-1 text-[11px] leading-relaxed text-[#627b90]">
                      <p>
                        Điểm thô chưa hiệu chỉnh xác suất; nhãn cuối áp dụng quy tắc ngưỡng học trên Train OOF CV.
                      </p>
                      {effectivePrimary.review.minimum_margin !== null && (
                        <p>
                          Chênh 2 mức điểm thô đứng đầu:{" "}
                          <strong className="tabular-nums text-[#234761]">
                            {formatPctVn(effectivePrimary.review.score_margin, 2)}
                          </strong>{" "}
                          · Ngưỡng xem xét từ Validation:{" "}
                          <strong className="tabular-nums text-[#234761]">
                            {formatPctVn(effectivePrimary.review.minimum_margin, 0)}
                          </strong>
                          .
                        </p>
                      )}
                    </div>
                  </div>
                </div>

                {/* Emergency recommendation or non-exclusion notice */}
                <div className="mt-5">
                  {effectivePrimary.emergency_report ? (
                    <div
                      className={`rounded-xl border-l-4 p-3.5 text-sm ${
                        effectivePrimary.emergency_report.esi_level === 1
                          ? "border-red-600 bg-red-50 text-red-900"
                          : "border-amber-600 bg-amber-50 text-amber-950"
                      }`}
                    >
                      <span className="font-semibold">
                        Khuyến nghị theo ESI dự đoán · {effectivePrimary.emergency_report.priority}:{" "}
                      </span>
                      {effectivePrimary.emergency_report.recommendation}
                    </div>
                  ) : (
                    <div className="flex items-center gap-2 rounded-xl border border-[#dce9f5] bg-[#f8fbfe] px-3.5 py-2.5 text-xs text-[#526d82]">
                      <Info className="h-4 w-4 shrink-0 text-[#167ac6]" />
                      <span>Dự đoán ESI 3–5 không được dùng để loại trừ tình huống cấp cứu.</span>
                    </div>
                  )}
                </div>
              </div>

              {/* Sequential Ordinal Cascade Trace (ESI 1 -> 2 -> 3 -> 4 -> 5) */}
              {effectivePrimary.cascade_trace && (
                <div className="rounded-2xl border border-[#bddaf1] bg-white p-5 shadow-xs space-y-3">
                  <div>
                    <h4 className="text-sm font-semibold text-[#234761]">
                      Luồng Kiểm tra Tuần tự Có Thứ Tự (ESI 1 → ESI 2 → ESI 3 → ESI 4 → ESI 5)
                    </h4>
                    <p className="mt-0.5 text-xs text-[#627b90]">
                      Hồ sơ bệnh nhân đi tuần tự từng tầng với tập đặc trưng riêng biệt và ngưỡng OOF tối ưu theo thứ bậc.
                    </p>
                  </div>
                  <div className="space-y-2.5">
                    {effectivePrimary.cascade_trace.steps.map((step) => {
                      const boxCls =
                        step.status === "matched"
                          ? "border-emerald-300 bg-emerald-50/80"
                          : step.status === "fallback_esi5"
                          ? "border-sky-300 bg-sky-50/80"
                          : step.status === "passed"
                          ? "border-amber-200 bg-amber-50/60"
                          : "border-slate-200 bg-slate-50/60 opacity-65";
                      return (
                        <div key={step.stage} className={`rounded-xl border p-3.5 text-xs ${boxCls}`}>
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-semibold text-[#234761]">{step.name}</span>
                            <span className="font-mono text-[11px] text-[#526d82]">
                              P = {formatPctVn(step.probability, 1)} · Ngưỡng = {formatPctVn(step.threshold, 1)} · {step.feature_count} đặc trưng
                            </span>
                          </div>
                          <div className="mt-1 font-medium text-[#1e3a52]">{step.verdict}</div>
                          {step.signals.length > 0 && (
                            <div className="mt-1.5 flex flex-wrap gap-1.5">
                              {step.signals.map((sig) => (
                                <span key={sig} className="rounded bg-white/90 px-2 py-0.5 text-[11px] text-[#3e5e78] border border-[#dce9f5]">
                                  {sig}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Multi-Model Comparison Table */}
              {compareAll && effectiveCompare && effectiveCompare.comparisons.length > 1 && (
                <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-sm font-semibold text-[#234761]">
                      So sánh đồng thời {effectiveCompare.comparisons.length} mô hình trên cùng một ca
                    </h4>
                    <span
                      className={`rounded-full px-2.5 py-1 text-xs font-semibold ${
                        effectiveCompare.consensus.unanimous
                          ? "bg-emerald-50 text-emerald-800 border border-emerald-200"
                          : "bg-sky-50 text-sky-900 border border-sky-200"
                      }`}
                    >
                      Đồng thuận: {effectiveCompare.consensus.agreement_count}/{effectiveCompare.consensus.total_models} → ESI{" "}
                      {effectiveCompare.consensus.consensus_esi}
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[540px] text-left text-xs">
                      <thead>
                        <tr className="border-b border-[#e2eef8] text-[#627b90]">
                          <th className="py-2 pr-3 font-semibold">Mô hình</th>
                          <th className="px-2 py-2 font-semibold">Dự đoán</th>
                          {[1, 2, 3, 4, 5].map((lvl) => (
                            <th key={lvl} className="px-2 py-2 text-right font-semibold">
                              ESI {lvl}
                            </th>
                          ))}
                          <th className="pl-2 py-2 text-right font-semibold">Xem xét</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#f0f6fb]">
                        {effectiveCompare.comparisons.map((item) => {
                          const isPrimary = item.model_id === effectivePrimary.model_id;
                          return (
                            <tr
                              key={item.model_id}
                              className={isPrimary ? "bg-[#f0f8ff] font-medium" : "hover:bg-[#f9fcff]"}
                            >
                              <td className="py-2.5 pr-3 text-[#234761]">
                                {item.model_label}
                                {isPrimary && (
                                  <span className="ml-1.5 rounded bg-[#167ac6]/15 px-1.5 py-0.5 text-[10px] font-semibold text-[#0066b3]">
                                    Chính
                                  </span>
                                )}
                              </td>
                              <td className="px-2 py-2.5">
                                <EsiBadge level={item.predicted_esi} size="sm" />
                              </td>
                              {[1, 2, 3, 4, 5].map((lvl) => (
                                <td key={lvl} className="px-2 py-2.5 text-right tabular-nums text-[#526d82]">
                                  {formatPctVn(item.scores[String(lvl)], 1)}
                                </td>
                              ))}
                              <td className="pl-2 py-2.5 text-right whitespace-nowrap">
                                {item.review.status === "review_required" ? (
                                  <span className="inline-block whitespace-nowrap rounded bg-amber-100 px-1.5 py-0.5 text-[11px] font-medium text-amber-900">
                                    Cần xem xét
                                  </span>
                                ) : (
                                  <span className="inline-block whitespace-nowrap rounded bg-emerald-50 px-1.5 py-0.5 text-[11px] font-medium text-emerald-800">
                                    Tham khảo
                                  </span>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
