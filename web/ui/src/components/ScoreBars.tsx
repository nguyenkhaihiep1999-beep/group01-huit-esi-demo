import { ESI_META, formatPctVn } from "../utils/esi";

interface ScoreBarsProps {
  scores: Record<string, number>;
  predictedEsi: number;
  decisionShifted: boolean;
  topRawEsi: number;
  topRawScore: number;
}

export function ScoreBars({
  scores,
  predictedEsi,
  decisionShifted,
  topRawEsi,
  topRawScore,
}: ScoreBarsProps) {
  return (
    <div className="space-y-3" aria-label="Điểm đầu ra thô cho năm mức ESI">
      {[1, 2, 3, 4, 5].map((level) => {
        const raw = scores[String(level)] ?? 0;
        const pct = Math.max(0, Math.min(100, raw * 100));
        const isSelected = level === predictedEsi;
        const meta = ESI_META[level];
        return (
          <div key={level} className="space-y-1">
            <div className="flex items-center justify-between text-xs sm:text-sm">
              <div className="flex items-center gap-2">
                <span className={isSelected ? "font-semibold text-[#0066b3]" : "font-medium text-[#526d82]"}>
                  ESI {level}
                </span>
                <span className="text-xs text-[#627b90] hidden sm:inline">· {meta.name}</span>
                {isSelected && (
                  <span className="rounded bg-[#167ac6]/12 px-1.5 py-0.5 text-[11px] font-semibold text-[#0066b3]">
                    Nhãn cuối
                  </span>
                )}
                {decisionShifted && level === topRawEsi && !isSelected && (
                  <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[11px] font-medium text-amber-800">
                    Điểm thô cao nhất
                  </span>
                )}
              </div>
              <span
                className={`tabular-nums ${
                  isSelected ? "font-semibold text-[#0066b3]" : "text-[#526d82]"
                }`}
              >
                {formatPctVn(raw, 2)}
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#ddebf7]">
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{
                  width: `${pct}%`,
                  backgroundColor: isSelected ? "#167ac6" : "#9bc9eb",
                }}
              />
            </div>
          </div>
        );
      })}
      {decisionShifted && (
        <p className="rounded-lg border border-amber-200 bg-amber-50/80 px-3 py-2 text-xs leading-relaxed text-amber-900">
          Thanh tô đậm là nhãn cuối <strong>ESI {predictedEsi}</strong> sau khi áp dụng hệ số ngưỡng quyết
          định học trên <strong>Train OOF CV</strong> (khác mức có điểm thô cao nhất là{" "}
          <strong>
            ESI {topRawEsi}: {formatPctVn(topRawScore, 2)}
          </strong>
          ).
        </p>
      )}
    </div>
  );
}
