import { useEffect, useState } from "react";
import { Activity, BarChart3, FileSpreadsheet, RefreshCw, ShieldCheck } from "lucide-react";
import { apiClient } from "./api/client";
import { AuditPage } from "./pages/AuditPage";
import { BatchPage } from "./pages/BatchPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { TriagePage } from "./pages/TriagePage";
import type { ExperimentsSummaryResponse, HealthResponse, RegistryResponse } from "./types/api";

type PageKey = "triage" | "experiments" | "audit" | "batch";

export function App() {
  const [page, setPage] = useState<PageKey>("triage");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [registry, setRegistry] = useState<RegistryResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentsSummaryResponse | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>("baseline_XGBoost");
  const [loading, setLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  async function loadInitial() {
    setLoading(true);
    setLoadError(null);
    try {
      const [h, reg, exp] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getRegistry(),
        apiClient.getExperimentsSummary(),
      ]);
      setHealth(h);
      setRegistry(reg);
      setExperiments(exp);
      setSelectedModelId(reg.selected_model);
    } catch (err) {
      setLoadError(
        err instanceof Error
          ? err.message
          : "Không thể kết nối máy chủ API suy luận (http://127.0.0.1:8000).",
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadInitial();
  }, []);

  const navItems: { key: PageKey; label: string; icon: typeof Activity }[] = [
    { key: "triage", label: "Phân loại một ca", icon: Activity },
    { key: "experiments", label: "Kết quả thực nghiệm", icon: BarChart3 },
    { key: "audit", label: "Kiểm toán SHA-256", icon: ShieldCheck },
    { key: "batch", label: "Chấm lô CSV", icon: FileSpreadsheet },
  ];

  return (
    <div className="min-h-screen bg-[#f4f9fe] text-[#234761]">
      {/* Sticky Top Navigation */}
      <header className="no-print sticky top-0 z-30 border-b border-[#d5e5f2] bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#167ac6] font-display text-lg font-semibold text-white shadow-xs">
              E
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-bold uppercase tracking-[0.12em] text-[#167ac6]">
                  GROUP01 HUIT
                </span>
                <span className="rounded-full bg-[#eaf4fc] px-2 py-0.5 text-[10px] font-semibold text-[#234761]">
                  Phân tầng tuần tự · ESI 1→5
                </span>
              </div>
              <div className="font-display text-lg font-semibold leading-tight text-[#234761]">
                Phân loại Cấp cứu ESI 1–5
              </div>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1.5" aria-label="Điều hướng chính">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = page === item.key;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => setPage(item.key)}
                  className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs sm:text-sm font-semibold transition ${
                    active
                      ? "bg-[#167ac6] text-white shadow-xs"
                      : "text-[#526d82] hover:bg-[#edf5fc] hover:text-[#234761]"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
        {/* Research Disclaimer Banner */}
        <div className="mb-6 rounded-xl border-l-4 border-[#167ac6] bg-white/90 px-4 py-3 text-xs leading-relaxed text-[#526d82] shadow-2xs">
          <strong className="text-[#234761]">Phạm vi nghiên cứu:</strong> Dữ liệu{" "}
          <strong>FedMML</strong> hoàn toàn tổng hợp (87.234 ca, 96 ID mô phỏng, không có bệnh nhân thật).
          Hệ thống phục vụ nghiên cứu học máy cổ điển và trình diễn đồ án —{" "}
          <strong>không dùng cho quyết định phân loại cấp cứu, chẩn đoán hoặc nhập viện thực tế</strong>.
        </div>

        {loading ? (
          <div className="flex min-h-[360px] flex-col items-center justify-center gap-3 rounded-2xl border border-[#d5e5f2] bg-white p-8">
            <RefreshCw className="h-7 w-7 animate-spin text-[#167ac6]" />
            <p className="text-sm font-medium text-[#234761]">
              Đang kết nối máy chủ suy luận & xác minh SHA-256...
            </p>
          </div>
        ) : loadError || !registry || !health ? (
          <div className="rounded-2xl border border-red-200 bg-white p-8 text-center shadow-xs">
            <h2 className="font-display text-xl font-semibold text-red-800">
              Chưa thể kết nối Backend API
            </h2>
            <p className="mx-auto mt-2 max-w-lg text-sm text-[#627b90]">{loadError}</p>
            <p className="mt-2 text-xs text-[#7c95aa]">
              Hãy chắc chắn FastAPI đang chạy (<code>.\run_web.ps1</code> hoặc{" "}
              <code>uvicorn web.api.main:app --port 8000</code>).
            </p>
            <button
              type="button"
              onClick={() => void loadInitial()}
              className="mt-4 inline-flex items-center gap-2 rounded-xl bg-[#167ac6] px-4 py-2 text-sm font-semibold text-white hover:bg-[#0f64a8]"
            >
              <RefreshCw className="h-4 w-4" />
              Thử kết nối lại
            </button>
          </div>
        ) : (
          <>
            {page === "triage" && (
              <TriagePage
                registry={registry}
                selectedModelId={selectedModelId}
                onSelectModel={setSelectedModelId}
              />
            )}
            {page === "experiments" && experiments && <ExperimentsPage data={experiments} />}
            {page === "audit" && (
              <AuditPage health={health} registry={registry} experiments={experiments} />
            )}
            {page === "batch" && (
              <BatchPage
                registry={registry}
                selectedModelId={selectedModelId}
                onSelectModel={setSelectedModelId}
              />
            )}
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="no-print mt-10 border-t border-[#d5e5f2] bg-white/60">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-4 text-xs text-[#6a8398] sm:px-6 lg:px-8">
          <span>
            GROUP01 HUIT · FedMML ESI 1–5 · Nguồn dữ liệu{" "}
            <a
              href="https://huggingface.co/datasets/olaflaitinen/fedmml-ed-triage"
              target="_blank"
              rel="noreferrer"
              className="font-medium text-[#167ac6] hover:underline"
            >
              FedMML (CC BY 4.0)
            </a>
          </span>
          <span>
            Bản Web {registry?.demo_version ?? "3.0-ordinal"} ·{" "}
            {health?.startup_sha256_ok
              ? `${health.models_verified_count}/${health.models_verified_count} mô hình khớp SHA-256`
              : "Chưa xác minh"}
          </span>
        </div>
      </footer>
    </div>
  );
}
export default App;
