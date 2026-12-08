export interface EsiStyleMeta {
  level: number;
  name: string;
  shortDesc: string;
  badgeBg: string;
  badgeText: string;
  badgeBorder: string;
  barColor: string;
  accentHex: string;
}

export const ESI_META: Record<number, EsiStyleMeta> = {
  1: {
    level: 1,
    name: "Hồi sức ngay",
    shortDesc: "Nguy kịch đe dọa tính mạng tức thì",
    badgeBg: "bg-red-50",
    badgeText: "text-red-800",
    badgeBorder: "border-red-300",
    barColor: "bg-red-600",
    accentHex: "#dc2626",
  },
  2: {
    level: 2,
    name: "Khẩn cấp",
    shortDesc: "Nguy cơ cao · cần ưu tiên đánh giá khẩn",
    badgeBg: "bg-amber-50",
    badgeText: "text-amber-800",
    badgeBorder: "border-amber-300",
    barColor: "bg-amber-500",
    accentHex: "#d97706",
  },
  3: {
    level: 3,
    name: "Cấp cứu thường quy",
    shortDesc: "Ổn định tạm thời · dự kiến nhiều tài nguyên",
    badgeBg: "bg-sky-50",
    badgeText: "text-sky-800",
    badgeBorder: "border-sky-300",
    barColor: "bg-[#167ac6]",
    accentHex: "#167ac6",
  },
  4: {
    level: 4,
    name: "Ít khẩn cấp",
    shortDesc: "Dự kiến một tài nguyên cận lâm sàng/thủ thuật",
    badgeBg: "bg-teal-50",
    badgeText: "text-teal-800",
    badgeBorder: "border-teal-300",
    barColor: "bg-teal-600",
    accentHex: "#0d9488",
  },
  5: {
    level: 5,
    name: "Không khẩn cấp",
    shortDesc: "Không cần tài nguyên xét nghiệm/thủ thuật",
    badgeBg: "bg-slate-100",
    badgeText: "text-slate-700",
    badgeBorder: "border-slate-300",
    barColor: "bg-slate-500",
    accentHex: "#64748b",
  },
};

export function formatNumberVn(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toLocaleString("vi-VN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatPctVn(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${formatNumberVn(value * 100, digits)}%`;
}

export function formatIntVn(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return Math.round(value).toLocaleString("vi-VN");
}

export function formatTimestampGmt7(isoUtc: string): string {
  try {
    const dt = new Date(isoUtc);
    return new Intl.DateTimeFormat("vi-VN", {
      timeZone: "Asia/Ho_Chi_Minh",
      day: "2-digit",
      month: "2-digit",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }).format(dt);
  } catch {
    return isoUtc;
  }
}

export function displayValue(value: string | number | null | undefined): string {
  if (value === null || value === undefined || value === "") return "Chưa có";
  return String(value);
}

export function localDateTimeDefaults(): { date: string; time: string } {
  const now = new Date();
  const fmt = new Intl.DateTimeFormat("sv-SE", {
    timeZone: "Asia/Ho_Chi_Minh",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(now);
  const [date, time] = fmt.split(" ");
  return { date, time };
}
