import { ESI_META } from "../utils/esi";

interface EsiBadgeProps {
  level: number;
  size?: "sm" | "md" | "lg";
  showName?: boolean;
}

export function EsiBadge({ level, size = "md", showName = false }: EsiBadgeProps) {
  const meta = ESI_META[level] ?? ESI_META[3];
  const sizeClass =
    size === "lg"
      ? "px-4 py-1.5 text-base font-bold"
      : size === "sm"
      ? "px-2 py-0.5 text-xs font-semibold"
      : "px-3 py-1 text-sm font-semibold";
  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border ${meta.badgeBg} ${meta.badgeText} ${meta.badgeBorder} ${sizeClass}`}
    >
      <span className="h-2 w-2 rounded-full" style={{ backgroundColor: meta.accentHex }} />
      <span>ESI {level}</span>
      {showName && <span className="font-normal opacity-90">· {meta.name}</span>}
    </span>
  );
}
