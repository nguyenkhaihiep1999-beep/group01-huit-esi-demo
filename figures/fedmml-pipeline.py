"""Quy trình phân loại ESI 1–5 trên FedMML, từ CSV đến triển khai Streamlit.

Khung nét đứt đánh dấu bước tối ưu trên dự đoán OOF của tập Train.
Tập Validation được giữ riêng trong quá trình tối ưu và dùng để chọn mô hình.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as DrawingPath
from matplotlib.transforms import Bbox


FIGURES = Path(__file__).resolve().parent
sys.path.insert(0, str(FIGURES / "style"))
import paper


stages = (
    (
        "1. Dữ liệu đầu vào (Input)",
        "#2148BE",
        (
            "CSV FedMML (87.234 ca · 96 ID)",
            "Chặn 6 cột FORBIDDEN",
            "Xác minh toàn vẹn SHA-256",
        ),
    ),
    (
        "2. Làm sạch & Chia tập",
        "#126E65",
        (
            "2.033 ngoại lai → NaN (giữ NaN)",
            "Chia cố định theo patient_id",
            "Train 58 · Val 15 · Test 23 ID",
        ),
    ),
    (
        "3. Tiền xử lý (46 đặc trưng)",
        "#075F8A",
        (
            "Fit riêng trong từng fold Train",
            "LR/RF: Clip · log1p · Median · Scale",
            "XGBoost: Giữ nguyên NaN gốc",
        ),
    ),
    (
        "4. Huấn luyện & OOF CV",
        "#A3470B",
        (
            "3-Fold GroupKFold (LR, RF, XGB)",
            "Tối ưu ngưỡng α₁..α₅ trên OOF",
            "SoftVoting (0,25 RF + 0,75 XGB)",
        ),
    ),
    (
        "5. Chọn mô hình & Kiểm tra",
        "#16753B",
        (
            "Chọn XGBoost trên Val (F1 = 0,7686)",
            "Khóa SHA-256 · Mở Test đúng 1 lần",
            "Test F1: 0,7711 · AUC: 0,9602",
        ),
    ),
    (
        "6. Đầu ra & Triển khai (Output)",
        "#6528B3",
        (
            "Dự đoán ESI 1–5 + Xác suất thô",
            "Cảnh báo xem xét & Mô hình bỏ XN",
            "Streamlit Demo (Đơn ca & Lô CSV)",
        ),
    ),
)
validation_note = "Không chạm tập Validation trong suốt quá trình tối ưu"

canvas_width, canvas_height = 1000, 430
column_x = (24, 355, 686)
row_y = (24, 246)
card_width, card_height = 290, 158
header_height, corner = 46, 11
body_line_spacing = 23
return_y = 214
arrow_color = "#34445B"
text_color = "#18263A"
page_color = paper.colors["paper"]
font_size = matplotlib.rcParams["font.size"]

matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "svg.fonttype": "path",
    "figure.constrained_layout.use": False,
})
width_inches = 7.5
fig = plt.figure(figsize=(width_inches, width_inches * canvas_height / canvas_width), dpi=300, layout="none")
ax = fig.add_axes((0, 0, 1, 1), xlim=(0, canvas_width), ylim=(canvas_height, 0))
ax.set_axis_off()
ax.add_patch(Rectangle((0, 0), canvas_width, canvas_height, facecolor=page_color, linewidth=0))

for top in row_y:
    middle = top + card_height / 2
    for left, right in zip(column_x, column_x[1:]):
        ax.add_patch(FancyArrowPatch(
            (left + card_width + 4, middle), (right - 4, middle),
            arrowstyle="-|>", shrinkA=0, shrinkB=0, mutation_scale=10,
            color=arrow_color, linewidth=1.05,
        ))

first_center = column_x[0] + card_width / 2
last_center = column_x[-1] + card_width / 2
ax.add_patch(FancyArrowPatch(
    path=DrawingPath([
        (last_center, row_y[0] + card_height), (last_center, return_y),
        (first_center, return_y), (first_center, row_y[1] - 4),
    ]),
    arrowstyle="-|>", mutation_scale=10, color=arrow_color, linewidth=1.05,
    fill=True, joinstyle="round",
))

text_regions = []
for index, (title, accent, lines) in enumerate(stages):
    x = column_x[index % 3]
    y = row_y[index // 3]
    center = x + card_width / 2
    tint = tuple(0.93 + 0.07 * value for value in to_rgb(accent))
    stroke = (0, (3, 2)) if index == 3 else "solid"
    rounding = f"round,pad=0,rounding_size={corner}"

    ax.add_patch(FancyBboxPatch(
        (x, y), card_width, card_height, boxstyle=rounding,
        facecolor=tint, edgecolor=accent, linewidth=0.95, linestyle=stroke,
    ))
    ax.add_patch(FancyBboxPatch(
        (x, y), card_width, header_height, boxstyle=rounding,
        facecolor=accent, linewidth=0,
    ))
    ax.add_patch(Rectangle(
        (x, y + header_height - corner), card_width, corner,
        facecolor=accent, linewidth=0,
    ))

    header_text = ax.text(
        center, y + header_height / 2, title, ha="center", va="center",
        color=page_color, fontsize=font_size + 1, fontweight="bold",
    )
    text_regions.append((header_text, (x + 8, y + 4, x + card_width - 8, y + header_height - 4)))

    body_center = y + (card_height + header_height) / 2
    for offset, line in enumerate(lines, start=-1):
        line_y = body_center + offset * body_line_spacing
        body_text = ax.text(
            center, line_y, line, ha="center", va="center",
            color=text_color, fontsize=font_size + 0.25,
        )
        text_regions.append((body_text, (x + 8, line_y - 10, x + card_width - 8, line_y + 10)))

note = ax.text(
    canvas_width / 2, return_y, validation_note, ha="center", va="center",
    fontsize=font_size, fontweight="bold", color=stages[3][1],
    bbox={"boxstyle": "round,pad=0.32,rounding_size=0.3", "facecolor": "#FFF8EC",
          "edgecolor": stages[3][1], "linewidth": 0.65},
)
text_regions.append((note, (first_center + 12, row_y[0] + card_height, last_center - 12, row_y[1])))

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for label, region in text_regions:
    bounds = Bbox.from_extents(*label.get_window_extent(renderer).transformed(ax.transData.inverted()).extents)
    text_left, text_right = sorted((bounds.x0, bounds.x1))
    text_top, text_bottom = sorted((bounds.y0, bounds.y1))
    left, top, right, bottom = region
    assert left <= text_left <= text_right <= right and top <= text_top <= text_bottom <= bottom, label.get_text()

outputs = FIGURES / "outputs"
outputs.mkdir(parents=True, exist_ok=True)
for extension in ("png", "pdf", "svg"):
    fig.savefig(outputs / f"fedmml-pipeline.{extension}")
plt.close(fig)
