import { CheckCircle2, Cpu, Database, FileCheck2, Lock, ShieldCheck } from "lucide-react";
import type { ExperimentsSummaryResponse, HealthResponse, RegistryResponse } from "../types/api";
import { formatIntVn, formatTimestampGmt7 } from "../utils/esi";

interface AuditPageProps {
  health: HealthResponse;
  registry: RegistryResponse;
  experiments: ExperimentsSummaryResponse | null;
}

export function AuditPage({ health, registry, experiments }: AuditPageProps) {
  return (
    <div className="space-y-6">
      {/* Cryptographic health banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-emerald-200 bg-emerald-50/80 p-5 shadow-xs">
        <div className="flex items-start gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-emerald-600 text-white">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-semibold text-emerald-950">
              Kiểm chứng SHA-256 lúc khởi động máy chủ: HỢP LỆ ({health.models_verified_count}/{health.models_verified_count} mô hình)
            </div>
            <p className="mt-0.5 text-xs text-emerald-900">
              Toàn bộ tệp <code>.joblib</code> và <code>model_registry.json</code> được xác minh hàm băm mật mã và phiên bản thư viện trước khi nạp suy luận.
            </p>
          </div>
        </div>
        <div className="text-xs text-emerald-900">
          Kiểm tra lúc: <strong>{formatTimestampGmt7(health.checked_at_utc)}</strong>
        </div>
      </div>

      {/* Model SHA-256 Table */}
      <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
        <div className="mb-3 flex items-center gap-2">
          <FileCheck2 className="h-4 w-4 text-[#167ac6]" />
          <h3 className="text-sm font-semibold text-[#234761]">
            Danh mục {health.models_verified_count} pipeline đóng băng & mã kiểm chứng SHA-256
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[640px] text-left text-xs">
            <thead>
              <tr className="border-b border-[#e2eef8] text-[#627b90]">
                <th className="py-2 pr-3 font-semibold">Mô hình</th>
                <th className="px-2 py-2 font-semibold">Thuật toán</th>
                <th className="px-2 py-2 font-semibold">Phạm vi đầu vào</th>
                <th className="px-2 py-2 text-right font-semibold">Dung lượng</th>
                <th className="px-2 py-2 font-semibold">SHA-256</th>
                <th className="pl-2 py-2 text-right font-semibold">Trạng thái</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#f0f6fb]">
              {health.verified_models.map((item) => (
                <tr key={item.model_id} className="hover:bg-[#f9fcff]">
                  <td className="py-2.5 pr-3 font-semibold text-[#234761]">
                    {item.label}
                    {item.model_id === registry.selected_model && (
                      <span className="ml-1.5 rounded bg-[#167ac6]/15 px-1.5 py-0.5 text-[10px] font-semibold text-[#0066b3]">
                        Mặc định
                      </span>
                    )}
                  </td>
                  <td className="px-2 py-2.5 text-[#526d82]">{item.algorithm}</td>
                  <td className="px-2 py-2.5">
                    {item.uses_complaint_stage4 ? (
                      <span className="rounded bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-900">
                        Cận trên: Sinh hiệu + XN + Lý do khám T4
                      </span>
                    ) : !item.uses_labs ? (
                      <span className="rounded bg-sky-100 px-2 py-0.5 text-[11px] font-medium text-sky-900">
                        Tiếp nhận T0: Chỉ sinh hiệu + proxy (Không XN)
                      </span>
                    ) : item.is_ordinal ? (
                      <span className="rounded bg-[#eef6fd] px-2 py-0.5 text-[11px] font-medium text-[#234761]">
                        Thuần số T1: Sinh hiệu + XN + 15 proxy
                      </span>
                    ) : (
                      <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-800">
                        Thuần số Nominal: 46 chiều gốc
                      </span>
                    )}
                  </td>
                  <td className="px-2 py-2.5 text-right tabular-nums text-[#627b90]">
                    {(item.size_bytes / 1024 / 1024).toFixed(2)} MB
                  </td>
                  <td className="px-2 py-2.5 font-mono text-[11px] text-[#526d82]" title={item.sha256}>
                    {item.sha256.slice(0, 14)}…{item.sha256.slice(-8)}
                  </td>
                  <td className="pl-2 py-2.5 text-right">
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-800">
                      <CheckCircle2 className="h-3 w-3" />
                      Khớp SHA-256
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Provenance & Architecture */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs space-y-4">
          <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-[#167ac6]" />
            <h3 className="text-sm font-semibold text-[#234761]">
              Nguồn gốc thực nghiệm (Provenance) & Đặc trưng
            </h3>
          </div>
          <dl className="divide-y divide-[#f0f6fb] text-xs">
            {[
              ["Run ID thực nghiệm có thứ tự & 2023", String(registry.provenance.baseline_run_id ?? "d192352c3e8b9c11")],
              ["Run ID thực nghiệm gốc (Nominal OOF)", "fd81afda6ebcb7ea"],
              ["Balancing Study ID", String(registry.provenance.study_id ?? "ceca64f75da026d8")],
              ["Lab-Free Review Study ID", experiments?.lab_free_study?.study_id ?? "6bd3b9114c4adb75"],
              ["10-Split Stability Study ID", experiments?.stability_study?.study_id ?? "ce0302bc4a643c2f"],
              ["Specialist ESI 4–5 Study ID", experiments?.specialist_45_study?.study_id ?? "2b141a247c81f58d"],
              ["Nguồn tối ưu ngưỡng quyết định", String(registry.provenance.decision_tuning_source ?? "train_oof_cv")],
              [
                "Kiến trúc đặc trưng",
                `${registry.schema.model_feature_count} đặc trưng đầu vào → ${registry.schema.encoded_feature_count} chiều + 10 chỉ số cảnh báo sớm (NEWS2/qSOFA)`,
              ],
              ["Hiệu chỉnh xác suất (Calibration)", "Chưa hiệu chỉnh (probability_calibrated = false)"],
              [
                "Kiểm chứng độc lập kép năm 2023",
                "Không tiếp xúc lịch sử (historical_test_exposure = false; 0 trùng ID, 0 trùng năm)",
              ],
            ].map(([label, val]) => (
              <div key={label} className="flex flex-wrap items-center justify-between gap-2 py-2">
                <dt className="text-[#627b90]">{label}</dt>
                <dd className="font-mono text-[11px] font-semibold text-[#234761]">{val}</dd>
              </div>
            ))}
          </dl>

          <div>
            <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-[#234761]">
              <Lock className="h-3.5 w-3.5 text-red-600" />
              6 cột bị chặn tuyệt đối trên 7 mô hình thuần bảng số (FORBIDDEN — riêng nhánh cận trên T4 mở có kiểm soát <code>chief_complaint</code>)
            </div>
            <div className="flex flex-wrap gap-1.5">
              {registry.schema.forbidden_columns.map((col) => (
                <span
                  key={col}
                  className="rounded-lg border border-red-200 bg-red-50 px-2 py-0.5 font-mono text-[11px] text-red-800"
                >
                  {col}
                </span>
              ))}
            </div>
          </div>
        </div>

        <div className="space-y-6">
          <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
            <div className="mb-3 flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[#167ac6]" />
              <h3 className="text-sm font-semibold text-[#234761]">
                Phiên bản Thư viện Runtime (Đã xác minh)
              </h3>
            </div>
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
              {Object.entries(health.runtime_versions).map(([pkg, ver]) => (
                <div key={pkg} className="rounded-xl border border-[#e2eef8] bg-[#f8fbfe] px-3 py-2">
                  <div className="text-[11px] text-[#627b90]">{pkg}</div>
                  <div className="font-mono text-xs font-semibold text-[#234761]">=={ver}</div>
                </div>
              ))}
            </div>
          </div>

          {experiments?.splits && (
            <div className="rounded-2xl border border-[#d5e5f2] bg-white p-5 shadow-xs">
              <h3 className="mb-3 text-sm font-semibold text-[#234761]">
                Chia tập cố định theo patient_id (Overlap = 0)
              </h3>
              <div className="grid grid-cols-3 gap-3 text-center text-xs">
                {(["train", "validation", "test"] as const).map((split) => {
                  const info = experiments.splits?.[split];
                  if (!info) return null;
                  return (
                    <div key={split} className="rounded-xl border border-[#e2eef8] bg-[#f8fbfe] p-3">
                      <div className="font-semibold uppercase text-[#167ac6]">{split}</div>
                      <div className="mt-1 text-base font-bold tabular-nums text-[#234761]">
                        {formatIntVn(info.rows)}
                      </div>
                      <div className="text-[11px] text-[#627b90]">{info.patients} ID mô phỏng</div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div className="rounded-2xl border border-[#d5e5f2] bg-[#f8fbfe] p-5 text-xs leading-relaxed text-[#526d82]">
            <div className="font-semibold text-[#234761]">Giới hạn phạm vi & Ghi công nguồn CC BY 4.0</div>
            <p className="mt-1.5">
              Bộ dữ liệu{" "}
              <a
                href="https://huggingface.co/datasets/olaflaitinen/fedmml-ed-triage"
                target="_blank"
                rel="noreferrer"
                className="font-semibold text-[#167ac6] underline"
              >
                FedMML Emergency Department Triage Dataset
              </a>{" "}
              (DOI <code>10.57967/hf/7825</code>, CC BY 4.0) hoàn toàn tổng hợp (87.234 ca, 96 ID mô phỏng,
              tuổi và giới tính có thể thay đổi trong cùng ID). Hệ thống chỉ dùng cho mục đích nghiên cứu học
              máy, không thay thế nhân viên y tế hay dùng cho quyết định lâm sàng.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
