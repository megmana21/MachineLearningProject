"""Build notebooks/01_eda_deep_dive.ipynb programmatically with rich markdown and visualizations."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3 (.venv)",
    "language": "python",
    "name": "python3",
}

cells = []


def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(
    """
# Chặng 1: Phân tích Khám phá Dữ liệu Chuyên sâu (EDA) & Định nghĩa Bài toán
**Bộ dữ liệu:** Richter's Predictor — Modeling Earthquake Damage (Động đất Gorkha 2015, Nepal)

### Triết lý thực hiện
Ở mỗi bước phân tích, chúng ta trả lời 4 câu hỏi cốt lõi:
1. **Giả thuyết / Câu hỏi:** Ta đang muốn kiểm chứng điều gì về dữ liệu?
2. **Thực nghiệm & Trực quan hóa:** Dữ liệu thực tế nói lên điều gì?
3. **Under the hood:** Bản chất toán học / thống kê / vật lý đằng sau hiện tượng đó là gì?
4. **Quyết định thiết kế:** Phát hiện này dẫn tới quyết định cụ thể nào cho Validation, Tiền xử lý, Feature Engineering và chọn Mô hình?
"""
)

code(
    """
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy

PROJECT_ROOT = Path("..").resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    load_raw_data,
    set_plot_style,
    GRADE_COLORS,
    GRADE_LABELS,
    FIGURES_DIR,
)

set_plot_style()
EDA_FIG_DIR = FIGURES_DIR / "01_eda"
EDA_FIG_DIR.mkdir(parents=True, exist_ok=True)

train, test = load_raw_data(include_test=True)
print(f"Train shape: {train.shape} | Test shape: {test.shape}")
print(f"Missing values — Train: {train.isna().sum().sum()} | Test: {test.isna().sum().sum()}")
train.head(3)
"""
)

md(
    """
## 1.1 Bản chất Biến mục tiêu (`damage_grade`): Mất cân bằng & Tính thứ tự (Ordinal)

- Biến mục tiêu `damage_grade` gồm 3 mức:
  - **1**: Thiệt hại thấp (*Low damage*)
  - **2**: Thiệt hại trung bình (*Medium damage*)
  - **3**: Phá hủy gần hoàn toàn (*Almost complete destruction*)
- **Under the hood về Độ đo (Metric):**
  - Trong bài toán phân loại đơn nhãn (single-label multi-class), $\\text{Micro-F1} = \\text{Accuracy}$. Khi lớp 2 chiếm tới 56.89%, một bộ phân loại ngây thơ (Majority Classifier) luôn đoán `2` đã đạt Micro-F1 = 0.5689 nhưng **Macro-F1** chỉ là $\\frac{1}{3}(0 + \\frac{2 \\times 0.5689}{1 + 0.5689} + 0) \\approx 0.2417$!
  - Ngoài ra, `damage_grade` có **thứ tự tự nhiên** ($1 < 2 < 3$): đoán nhầm 1 thành 3 nghiêm trọng hơn nhiều so với 1 thành 2. Tuy nhiên hàm mất mát chuẩn *Multi-class Cross-Entropy* và *Micro-F1* đối xử với mọi lỗi sai là như nhau. Vì vậy xuyên suốt bài tập lớn, ta sẽ theo dõi song song: **Micro-F1 (metric chính)**, **Macro-F1 (công bằng giữa các lớp)** và **Quadratic Weighted Kappa / MAE (phản ánh tính thứ tự)**.
"""
)

code(
    """
vc = train["damage_grade"].value_counts().sort_index()
pct = vc / len(train) * 100
h_y = entropy(vc / len(train), base=2)
h_max = np.log2(3)

# Majority classifier benchmark
p2 = vc[2] / len(train)
maj_micro_f1 = p2
maj_macro_f1 = (2 * p2 / (1 + p2)) / 3

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

# Panel A: Target distribution
ax = axes[0]
bars = ax.bar(
    [1, 2, 3],
    vc.values,
    color=[GRADE_COLORS[1], GRADE_COLORS[2], GRADE_COLORS[3]],
    width=0.58,
    edgecolor="#222222",
    linewidth=0.8,
)
for bar, count, p in zip(bars, vc.values, pct.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 3500,
        f"{count:,}\\n({p:.2f}%)",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
    )
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(["Grade 1\\n(Thấp)", "Grade 2\\n(Trung bình)", "Grade 3\\n(Gần như phá hủy)"])
ax.set_ylabel("Số lượng công trình")
ax.set_ylim(0, vc.max() * 1.24)
ax.set_title("A. Phân phối biến mục tiêu damage_grade (N = 260,601)")
ax.text(
    0.03,
    0.95,
    f"Entropy H(Y) = {h_y:.3f} bits\\nMax Uniform = {h_max:.3f} bits\\nTỉ lệ mất cân bằng max/min = {vc[2]/vc[1]:.1f}x",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=9.3,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
)

# Panel B: Majority Baseline trap (Micro-F1 vs Macro-F1)
ax2 = axes[1]
metrics = ["Micro-F1\\n(= Accuracy)", "Macro-F1\\n(Trung bình 3 lớp)"]
vals = [maj_micro_f1, maj_macro_f1]
b2 = ax2.bar(metrics, vals, color=["#5B8E7D", "#BC4B51"], width=0.48, edgecolor="#222222")
for bar, v in zip(b2, vals):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        v + 0.025,
        f"{v:.4f}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )
ax2.set_ylim(0, 0.78)
ax2.set_ylabel("Điểm số (0 - 1)")
ax2.set_title("B. Bẫy Imbalance: Mô hình luôn đoán Grade 2")
ax2.annotate(
    "Lớp 1 & 3 có F1 = 0\\nnhưng Micro-F1 vẫn đạt 0.569!",
    xy=(1, maj_macro_f1 + 0.065),
    xytext=(0.72, 0.50),
    ha="center",
    fontsize=9.5,
    arrowprops=dict(arrowstyle="->", color="#BC4B51", lw=1.5),
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF3F3", edgecolor="#BC4B51"),
)

plt.tight_layout()
plt.savefig(EDA_FIG_DIR / "01_target_and_metrics.png")
plt.show()
"""
)

md(
    """
## 1.2 Cấu trúc Phân cấp Địa lý (`geo_level_1_id` → `2` → `3`): Tín hiệu Khủng & Bẫy High-Cardinality

Kiểm tra hai câu hỏi quan trọng:
1. Ba cấp độ địa lý có tạo thành **cây phân cấp nghiêm ngặt (strict tree)** không?
2. Mức độ phân hóa thiệt hại giữa các vùng địa lý mạnh tới đâu, và phân phối cỡ mẫu ở cấp `geo_level_2` và `geo_level_3` có hiện tượng "đuôi dài" (long-tail) hay nhãn chưa từng thấy (*unseen categories*) ở tập test không?
"""
)

code(
    """
g2_per_g1 = train.groupby("geo_level_2_id")["geo_level_1_id"].nunique().max()
g3_per_g2 = train.groupby("geo_level_3_id")["geo_level_2_id"].nunique().max()
unseen_g2 = len(set(test["geo_level_2_id"]) - set(train["geo_level_2_id"]))
unseen_g3 = len(set(test["geo_level_3_id"]) - set(train["geo_level_3_id"]))
print(f"Strict hierarchy check -> max geo1/geo2 = {g2_per_g1}, max geo2/geo3 = {g3_per_g2}")
print(f"Cardinality (train): geo1={train['geo_level_1_id'].nunique()}, geo2={train['geo_level_2_id'].nunique()}, geo3={train['geo_level_3_id'].nunique()}")
print(f"Unseen in test: geo1=0, geo2={unseen_g2}, geo3={unseen_g3}")

# Prepare geo_level_1_id stacked distribution sorted by mean damage grade
g1_ct = pd.crosstab(train["geo_level_1_id"], train["damage_grade"], normalize="index")
g1_mean = train.groupby("geo_level_1_id")["damage_grade"].mean().sort_values(ascending=False)
g1_cnt = train["geo_level_1_id"].value_counts()
g1_ct = g1_ct.loc[g1_mean.index]

fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.5, 1.0]})

# Panel A: 100% stacked bar across all 31 geo_level_1 regions
ax = axes[0]
x = np.arange(len(g1_ct))
ax.bar(x, g1_ct[3] * 100, color=GRADE_COLORS[3], label=GRADE_LABELS[3], width=0.8)
ax.bar(x, g1_ct[2] * 100, bottom=g1_ct[3] * 100, color=GRADE_COLORS[2], label=GRADE_LABELS[2], width=0.8)
ax.bar(x, g1_ct[1] * 100, bottom=(g1_ct[3] + g1_ct[2]) * 100, color=GRADE_COLORS[1], label=GRADE_LABELS[1], width=0.8)

ax.set_xticks(x)
ax.set_xticklabels([str(i) for i in g1_ct.index], rotation=90, fontsize=8.5)
ax.set_xlabel("geo_level_1_id (sắp xếp giảm dần theo mức thiệt hại trung bình)")
ax.set_ylabel("Tỷ lệ phân bố thiệt hại (%)")
ax.set_ylim(0, 108)
ax.set_title("A. Phân hóa thiệt hại cực mạnh theo 31 vùng geo_level_1_id")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9)

# Annotate extremes
ax.annotate(
    f"Vùng 17 (n={g1_cnt[17]:,})\\n80.8% Grade 3!",
    xy=(0, 80.8),
    xytext=(3.2, 87),
    fontsize=9,
    fontweight="bold",
    color="#7A1C0A",
    arrowprops=dict(arrowstyle="->", color="#7A1C0A", lw=1.3),
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF0EE", edgecolor="#C73E1D"),
)
ax.annotate(
    f"Vùng 26 (n={g1_cnt[26]:,})\\n35.5% Grade 1, chỉ 8.6% Grade 3",
    xy=(len(g1_ct) - 1, 91.4),
    xytext=(18.5, 92),
    fontsize=9,
    fontweight="bold",
    color="#1A5276",
    arrowprops=dict(arrowstyle="->", color="#1A5276", lw=1.3),
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#EBF5FB", edgecolor="#2E86AB"),
)

# Panel B: Long-tail sample size distribution for geo_level_2 & geo_level_3
ax2 = axes[1]
g2_sizes = train["geo_level_2_id"].value_counts().values
g3_sizes = train["geo_level_3_id"].value_counts().values
bins = np.logspace(0, np.log10(max(g2_sizes.max(), g3_sizes.max()) + 1), 35)
ax2.hist(g3_sizes, bins=bins, alpha=0.72, color="#C73E1D", label=f"geo_level_3 (K=11,595; median={int(np.median(g3_sizes))})")
ax2.hist(g2_sizes, bins=bins, alpha=0.68, color="#2E86AB", label=f"geo_level_2 (K=1,414; median={int(np.median(g2_sizes))})")
ax2.axvline(10, color="#333333", linestyle="--", lw=1.3, label="Ngưỡng cỡ mẫu nhỏ (n = 10)")
ax2.set_xscale("log")
ax2.set_xlabel("Số công trình trong mỗi vùng (thang Log10)")
ax2.set_ylabel("Số lượng vùng (tần suất)")
ax2.set_title("B. Phân phối cỡ mẫu đuôi dài ở geo_level_2 & geo_level_3")
ax2.legend(fontsize=8.8, loc="upper right")

small_g3_pct = (g3_sizes <= 10).mean() * 100
ax2.text(
    0.42,
    0.50,
    f"• {small_g3_pct:.1f}% số mã geo_level_3 có ≤ 10 mẫu!\\n"
    f"• Test có {unseen_g3} mã geo_level_3 chưa từng thấy.\\n"
    f"→ Cần Hierarchical Empirical Bayes\\n"
    f"  Smoothing (geo3 → geo2 → geo1 → global)\\n"
    f"  thay vì Target Encoding thô dễ overfit!",
    transform=ax2.transAxes,
    fontsize=8.6,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFBEA", edgecolor="#D4AC0D"),
)

plt.tight_layout()
plt.savefig(EDA_FIG_DIR / "02_geo_hierarchy_signal.png")
plt.show()
"""
)

md(
    """
## 1.3 Giải phẫu Bẫy Dị thường `age = 995`: Tại sao KHÔNG ĐƯỢC Clip về 200?

Khi kiểm tra thống kê mô tả của `age`, ta phát hiện:
- Tất cả các giá trị đều là bội số của 5 từ `0` đến `200`, sau đó nhảy vọt lên **`995`** ở đúng **1,390 căn (train)** và **461 căn (test)** (đều chiếm đúng **0.53%**!).
- **Câu hỏi đặt ra:** `995` là nhà siêu cổ (>200 tuổi) hay là **mã quy ước cho dữ liệu bị khuyết (sentinel value = Unknown)**?
- Ta kiểm chứng bằng cách vẽ tỷ lệ `damage_grade` theo từng nhóm tuổi!
"""
)

code(
    """
age_normal = train.loc[train["age"] <= 200, "age"]
print(f"All age (incl 995): mean={train['age'].mean():.2f}, std={train['age'].std():.2f}, median={train['age'].median():.1f}")
print(f"Age <= 200 only   : mean={age_normal.mean():.2f}, std={age_normal.std():.2f}, median={age_normal.median():.1f}")
print(f"Count age == 995  : train={(train['age']==995).sum():,} ({(train['age']==995).mean()*100:.2f}%), test={(test['age']==995).sum():,} ({(test['age']==995).mean()*100:.2f}%)")

bins = [-1, 0, 10, 20, 40, 80, 200, 1000]
labels = ["0\\n(Mới)", "5–10", "15–20", "25–40", "45–80", "85–200\\n(Rất cũ)", "995\\n(Sentinel)"]
age_bin = pd.cut(train["age"], bins=bins, labels=labels)
ct_age = pd.crosstab(age_bin, train["damage_grade"], normalize="index") * 100
cnt_age = age_bin.value_counts().sort_index()

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})

# Panel A: Distribution of age showing the gap 200 -> 995
ax = axes[0]
ax.hist(age_normal, bins=41, color="#4A7C59", alpha=0.82, edgecolor="white", label="age ∈ [0, 200]")
ax.set_xlabel("Tuổi công trình (age, bội số của 5)")
ax.set_ylabel("Số lượng công trình (thang Log)")
ax.set_yscale("log")
ax.set_xlim(-10, 260)
ax.bar([240], [(train["age"] == 995).sum()], width=12, color="#C73E1D", edgecolor="#222222", label="age = 995 (vẽ nén tại x=240)")
ax.text(240, (train["age"] == 995).sum() * 1.35, "age = 995\\nn = 1,390", ha="center", color="#C73E1D", fontweight="bold", fontsize=9.5)
ax.axvline(218, color="#888888", linestyle=":", lw=1.2)
ax.text(218, 25, "Khoảng trống\\n205..990\\n(0 mẫu)", ha="center", fontsize=8.5, color="#555555",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BBBBBB"))
ax.set_title("A. Phân phối tuổi công trình & cú nhảy vọt lên 995")
ax.legend(loc="upper right", fontsize=9)
ax.text(
    0.04, 0.12,
    f"Có 995:  Mean = {train['age'].mean():.1f}, Std = {train['age'].std():.1f}\\n"
    f"Bỏ 995:  Mean = {age_normal.mean():.1f}, Std = {age_normal.std():.1f}\\n"
    f"→ 0.53% dữ liệu làm méo Std gấp {train['age'].std()/age_normal.std():.1f}x!",
    transform=ax.transAxes,
    fontsize=9,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor="#C73E1D"),
)

# Panel B: Damage grade rate across age bins proving 995 is NOT "super old"
ax2 = axes[1]
x = np.arange(len(labels))
for g, marker in [(1, "o"), (2, "s"), (3, "^")]:
    ax2.plot(
        x[:-1],
        ct_age[g].values[:-1],
        marker=marker,
        lw=2.3,
        ms=7,
        color=GRADE_COLORS[g],
        label=GRADE_LABELS[g],
    )
    # Dashed connection to sentinel 995
    ax2.plot(
        x[-2:],
        ct_age[g].values[-2:],
        linestyle="--",
        marker=marker,
        lw=1.8,
        ms=8,
        color=GRADE_COLORS[g],
    )

ax2.axvspan(5.6, 6.4, color="#FFEAEA", alpha=0.65)
ax2.set_xticks(x)
ax2.set_xticklabels([f"{lbl}\\n(n={cnt_age.iloc[i]:,})" for i, lbl in enumerate(labels)], fontsize=8.5)
ax2.set_ylabel("Tỷ lệ phần trăm (%)")
ax2.set_ylim(0, 72)
ax2.set_title("B. Bằng chứng age = 995 là mã Unknown (KHÔNG phải nhà siêu cổ)")
ax2.legend(loc="upper right", fontsize=8.8)

# Annotate the monotonic drop vs sudden jump at 995
ax2.annotate(
    "Grade 1 giảm đơn điệu\\ntừ 27.7% → 1.1%",
    xy=(5, ct_age[1].iloc[5]),
    xytext=(2.1, 16.5),
    fontsize=8.8,
    color="#1A5276",
    arrowprops=dict(arrowstyle="->", color="#1A5276", lw=1.3),
)
ax2.annotate(
    "Nhảy vọt ngược lên 12.9%!\\n(gấp 11.7x nhóm 85–200)\\n→ Clip 995→200 là SAI!",
    xy=(6, ct_age[1].iloc[6]),
    xytext=(3.5, 20.5),
    fontsize=8.6,
    fontweight="bold",
    color="#900C3F",
    arrowprops=dict(arrowstyle="->", color="#900C3F", lw=1.5),
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF0F5", edgecolor="#900C3F"),
)

plt.tight_layout()
plt.savefig(EDA_FIG_DIR / "03_age_sentinel_anomaly.png")
plt.show()
"""
)

md(
    """
## 1.4 Vật lý Kết cấu Công trình: Móng, Mái, Sàn & Vật liệu chịu lực

Trong kỹ thuật động đất, lực quán tính tác động lên công trình tỉ lệ thuận với khối lượng ($F = m \\cdot a$), trong khi khả năng kháng cắt và biến dạng dẻo phụ thuộc mạnh vào vật liệu khung chịu lực (`has_superstructure_*`), nền móng (`foundation_type`), và kết cấu mái/sàn.
Hãy trực quan hóa sự phân hóa thiệt hại theo từng nhóm kết cấu!
"""
)

code(
    """
# Panel 1-4: Key categorical structural features + Panel 5: 11 Superstructure flags
fig = plt.figure(figsize=(15.5, 9.5))
gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)

cat_cols = [
    ("foundation_type", "Loại nền móng (foundation_type)"),
    ("roof_type", "Loại mái (roof_type)"),
    ("ground_floor_type", "Sàn tầng trệt (ground_floor_type)"),
    ("other_floor_type", "Kết cấu tầng trên (other_floor_type)"),
]

for idx, (col, title) in enumerate(cat_cols):
    ax = fig.add_subplot(gs[0, idx])
    order = train.groupby(col)["damage_grade"].mean().sort_values(ascending=False).index
    ct = pd.crosstab(train[col], train["damage_grade"], normalize="index").loc[order] * 100
    cnt = train[col].value_counts().loc[order]
    y_pos = np.arange(len(order))

    ax.barh(y_pos, ct[3], color=GRADE_COLORS[3], height=0.65, label="Grade 3" if idx == 0 else "")
    ax.barh(y_pos, ct[2], left=ct[3], color=GRADE_COLORS[2], height=0.65, label="Grade 2" if idx == 0 else "")
    ax.barh(y_pos, ct[1], left=ct[3] + ct[2], color=GRADE_COLORS[1], height=0.65, label="Grade 1" if idx == 0 else "")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{k}\\n({cnt[k]/1000:.1f}k)" for k in order], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Tỷ lệ (%)")
    ax.set_title(title, fontsize=10.5)
    for i, k in enumerate(order):
        if ct.loc[k, 3] >= 12:
            ax.text(ct.loc[k, 3] / 2, i, f"{ct.loc[k, 3]:.0f}%", va="center", ha="center", color="white", fontsize=8, fontweight="bold")
        if ct.loc[k, 1] >= 15:
            ax.text(100 - ct.loc[k, 1] / 2, i, f"{ct.loc[k, 1]:.0f}%", va="center", ha="center", color="white", fontsize=8, fontweight="bold")

# Bottom row spanning all 4 columns: Superstructure flags
ax_bot = fig.add_subplot(gs[1, :])
super_cols = [c for c in train.columns if c.startswith("has_superstructure_")]
rows = []
for c in super_cols:
    sub = train[train[c] == 1]
    dist = sub["damage_grade"].value_counts(normalize=True) * 100
    rows.append({
        "name": c.replace("has_superstructure_", ""),
        "count": len(sub),
        "pct": len(sub) / len(train) * 100,
        "g1": dist.get(1, 0),
        "g2": dist.get(2, 0),
        "g3": dist.get(3, 0),
        "mean": sub["damage_grade"].mean(),
    })
sup_df = pd.DataFrame(rows).sort_values("mean", ascending=False).reset_index(drop=True)
y_pos = np.arange(len(sup_df))

ax_bot.barh(y_pos, sup_df["g3"], color=GRADE_COLORS[3], height=0.68, label=GRADE_LABELS[3])
ax_bot.barh(y_pos, sup_df["g2"], left=sup_df["g3"], color=GRADE_COLORS[2], height=0.68, label=GRADE_LABELS[2])
ax_bot.barh(y_pos, sup_df["g1"], left=sup_df["g3"] + sup_df["g2"], color=GRADE_COLORS[1], height=0.68, label=GRADE_LABELS[1])

ax_bot.set_yticks(y_pos)
ax_bot.set_yticklabels([f"{r['name']}  ({r['pct']:.1f}% mẫu)" for _, r in sup_df.iterrows()], fontsize=9.5)
ax_bot.invert_yaxis()
ax_bot.set_xlim(0, 108)
ax_bot.set_xlabel("Phân bố tỷ lệ damage_grade (%) trong nhóm công trình có kết cấu tương ứng")
ax_bot.set_title("Phân hóa vật lý rõ rệt theo 11 loại kết cấu chịu lực (has_superstructure_*)", fontsize=12)
ax_bot.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9.5)

for i, r in sup_df.iterrows():
    ax_bot.text(101.2, i, f"Mean: {r['mean']:.2f}", va="center", ha="left", fontsize=9, fontweight="bold", color="#333333")
    if r["g3"] >= 8:
        ax_bot.text(r["g3"] / 2, i, f"{r['g3']:.1f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
    if r["g1"] >= 10:
        ax_bot.text(100 - r["g1"] / 2, i, f"{r['g1']:.1f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")

plt.savefig(EDA_FIG_DIR / "04_structural_signals.png")
plt.show()
"""
)

md(
    """
## 1.5 Tương quan Biến số & Tương tác Phi tuyến (Địa lý × Kết cấu)

Tại sao các mô hình tuyến tính (như Logistic Regression) thường yếu thế mạnh trước các mô hình cây (Tree-based models) trên dữ liệu bảng?
Hãy kiểm chứng trực quan hai hiện tượng:
1. **Đa cộng tuyến & Hình học công trình:** `count_floors_pre_eq` và `height_percentage` có tương quan Spearman $r = 0.755$, nhưng tỷ số `height / floors` và độ mảnh công trình lại chứa tín hiệu hình học riêng.
2. **Tương tác phi tuyến (Interaction Effect):** Tác động của vật liệu (`mud_mortar_stone` vs `rc_engineered`) thay đổi **không cộng tính (non-additive)** khi đặt ở vùng tâm chấn (`geo_level_1_id = 17`) so với vùng xa tâm chấn (`geo_level_1_id = 26`).
"""
)

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.2]})

# Panel A: Spearman correlation matrix (age==995 masked to NaN)
num_cols = ["count_floors_pre_eq", "height_percentage", "area_percentage", "age", "count_families", "damage_grade"]
df_num = train[num_cols].copy()
df_num.loc[df_num["age"] == 995, "age"] = np.nan
corr = df_num.corr(method="spearman")

labels_short = ["Số tầng", "Chiều cao (%)", "Diện tích (%)", "Tuổi (≤200)", "Số hộ GĐ", "damage_grade"]
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    vmin=-0.8,
    vmax=0.8,
    center=0,
    square=True,
    linewidths=0.6,
    xticklabels=labels_short,
    yticklabels=labels_short,
    ax=axes[0],
    cbar_kws={"shrink": 0.8},
)
axes[0].set_title("A. Ma trận tương quan Spearman (bỏ age=995)")

# Panel B: Non-linear interaction: Geo region x Superstructure type
ax2 = axes[1]
selected_geos = [17, 21, 8, 6, 20, 26]
geo_labels = [f"Vùng {g}" for g in selected_geos]

sub_mud = train[(train["has_superstructure_mud_mortar_stone"] == 1) & (train["has_superstructure_rc_engineered"] == 0)]
sub_rc = train[(train["has_superstructure_rc_engineered"] == 1) | (train["has_superstructure_cement_mortar_brick"] == 1)]

mud_g3 = [sub_mud.loc[sub_mud["geo_level_1_id"] == g, "damage_grade"].eq(3).mean() * 100 for g in selected_geos]
rc_g3 = [sub_rc.loc[sub_rc["geo_level_1_id"] == g, "damage_grade"].eq(3).mean() * 100 for g in selected_geos]

x = np.arange(len(selected_geos))
w = 0.36
b1 = ax2.bar(x - w / 2, mud_g3, width=w, color="#C73E1D", edgecolor="#222222", label="Đá vữa bùn (mud_mortar_stone)")
b2 = ax2.bar(x + w / 2, rc_g3, width=w, color="#2E86AB", edgecolor="#222222", label="Bê tông/Gạch xi măng (RC / Cement)")

for bars in [b1, b2]:
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels(geo_labels)
ax2.set_ylim(0, 96)
ax2.set_ylabel("Tỷ lệ bị phá hủy gần hoàn toàn — Grade 3 (%)")
ax2.set_title("B. Tương tác Địa lý × Kết cấu: Hiệu ứng KHÔNG cộng tính")
ax2.legend(loc="upper right", fontsize=9)
diff_17 = mud_g3[0] - rc_g3[0]
diff_26 = mud_g3[-1] - rc_g3[-1]
ax2.text(
    0.40,
    0.63,
    f"Tại vùng tâm chấn (17): chênh lệch = {diff_17:.1f} điểm %\\n"
    f"Tại vùng xa (26): chênh lệch chỉ = {diff_26:.1f} điểm %\\n"
    "→ Hiệu ứng phụ thuộc lẫn nhau (Interaction)\\n"
    "  là lợi thế tự nhiên của mô hình Cây!",
    transform=ax2.transAxes,
    fontsize=8.8,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F7", edgecolor="#5D6D7E"),
)

plt.tight_layout()
plt.savefig(EDA_FIG_DIR / "05_numeric_interactions.png")
plt.show()
"""
)

md(
    """
## 1.6 Xếp hạng Tín hiệu bằng Lý thuyết Thông tin (Theil's U + Hiệu chỉnh Miller-Madow), Kiểm tra Covariate Shift & Trần Bayes

### Giải phẫu Under the hood:
1. **Theil's Uncertainty Coefficient** $U(Y \\mid X) = \\frac{I(X; Y)}{H(Y)} = 1 - \\frac{H(Y \\mid X)}{H(Y)}$ đo chính xác phần trăm độ bất định (Entropy) của `damage_grade` giảm đi khi biết đặc trưng $X$.
2. **Bẫy ước lượng mẫu hữu hạn (Finite-Sample Bias):** Với biến có rất nhiều giá trị $K$ (như `geo_level_3_id` có $K = 11,595$), ước lượng plug-in $\\hat{I}(X; Y)$ bị thổi phồng bởi lượng bias **Miller-Madow**:
   $$\\text{Bias}_{\\text{MM}} \\approx \\frac{(K - 1)(C - 1)}{2 N \\ln 2}$$
   Tính cả giá trị thô lẫn giá trị đã hiệu chỉnh Miller-Madow giúp ta thấy rõ *tại sao* biến nhiều giá trị vừa giàu tín hiệu vừa cực kỳ dễ overfit!
3. **Covariate Shift Check (Train vs Test):** So sánh phân phối vùng địa lý giữa Train và Test để chọn chiến lược Cross-Validation đúng bản chất.
4. **Trần lý thuyết Bayes (Irreducible Error):** Tính tỷ lệ trùng lặp đặc trưng tuyệt đối nhưng khác nhãn `damage_grade` để chứng minh giới hạn lý thuyết của bộ dữ liệu.
"""
)

code(
    """
def compute_theil_u(x, y):
    n = len(y)
    p_y = y.value_counts(normalize=True)
    h_y = entropy(p_y, base=2)
    ct = pd.crosstab(x, y)
    k = ct.shape[0]
    c = ct.shape[1]
    row_sums = ct.sum(axis=1).values
    probs = ct.values / row_sums[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 0, np.log2(probs), 0.0)
    h_cond = np.sum((row_sums / n) * (-np.sum(probs * log_p, axis=1)))
    mi_raw = h_y - h_cond
    # Miller-Madow finite-sample bias correction (in bits)
    mm_bias = ((k - 1) * (c - 1)) / (2 * n * np.log(2))
    mi_corr = max(0.0, mi_raw - mm_bias)
    return mi_raw / h_y * 100, mi_corr / h_y * 100, mm_bias / h_y * 100

y = train["damage_grade"]
u_rows = []
for col in train.columns:
    if col in ["building_id", "damage_grade"]:
        continue
    u_raw, u_corr, bias_pct = compute_theil_u(train[col], y)
    u_rows.append({"feature": col, "nunique": train[col].nunique(), "u_raw": u_raw, "u_corr": u_corr, "bias_pct": bias_pct})

u_df = pd.DataFrame(u_rows).sort_values("u_corr", ascending=False).head(16).reset_index(drop=True)
print(u_df.round(3).to_string(index=False))

# Covariate shift check on geo_level_1_id
g1_tr = train["geo_level_1_id"].value_counts(normalize=True).sort_index() * 100
g1_te = test["geo_level_1_id"].value_counts(normalize=True).sort_index() * 100
max_shift = (g1_tr - g1_te).abs().max()

# Bayes ceiling on exact-duplicate feature rows
feat_cols = [c for c in train.columns if c not in ["building_id", "damage_grade"]]
vc_dup = train.groupby(feat_cols)["damage_grade"].value_counts().unstack(fill_value=0)
vc_dup = vc_dup[vc_dup.sum(axis=1) > 1]
bayes_ceil = vc_dup.max(axis=1).sum() / vc_dup.sum().sum()
n_dup_rows = int(vc_dup.sum().sum())
n_dup_groups = len(vc_dup)
print(f"\\nTrain-Test max abs geo_level_1 diff: {max_shift:.3f}%")
print(f"Exact-duplicate feature groups: {n_dup_groups:,} groups covering {n_dup_rows:,} rows | Bayes accuracy ceiling = {bayes_ceil:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

# Panel A: Top 16 features by Theil's U (Raw vs Miller-Madow Bias-Corrected)
ax = axes[0]
y_pos = np.arange(len(u_df))
ax.barh(y_pos, u_df["u_corr"], color="#2E86AB", height=0.68, label="Theil's U đã hiệu chỉnh Miller-Madow (tín hiệu thực)")
ax.barh(y_pos, u_df["u_raw"] - u_df["u_corr"], left=u_df["u_corr"], color="#F4A261", alpha=0.85, height=0.68, label="Finite-sample bias (nguy cơ overfit do nhiều nhãn)")
ax.set_yticks(y_pos)
ax.set_yticklabels([f"{r['feature']} (K={r['nunique']})" for _, r in u_df.iterrows()], fontsize=8.8)
ax.invert_yaxis()
ax.set_xlabel("% Entropy của damage_grade được giải thích — Theil's U (%)")
ax.set_xlim(0, 47)
ax.set_title("A. Top 16 đặc trưng theo Theil's U & Bẫy Finite-Sample Bias")
ax.legend(loc="lower right", fontsize=8.6)
for i, r in u_df.iterrows():
    ax.text(r["u_raw"] + 0.5, i, f"{r['u_corr']:.1f}% (+{r['bias_pct']:.1f}% bias)" if r["bias_pct"] >= 0.2 else f"{r['u_corr']:.1f}%", va="center", fontsize=8.2)

# Panel B: Train vs Test geo_level_1_id distribution (IID check)
ax2 = axes[1]
ax2.scatter(g1_tr.values, g1_te.values, s=65, color="#2E86AB", edgecolor="#1B4F72", alpha=0.85, zorder=3)
lim = max(g1_tr.max(), g1_te.max()) * 1.08
ax2.plot([0, lim], [0, lim], linestyle="--", color="#C73E1D", lw=1.6, label="Đường y = x (Phân phối đồng nhất)")
ax2.set_xlim(0, lim)
ax2.set_ylim(0, lim)
ax2.set_xlabel("Tỷ lệ vùng geo_level_1_id trong tập Train (%)")
ax2.set_ylabel("Tỷ lệ vùng geo_level_1_id trong tập Test (%)")
ax2.set_title("B. Kiểm chứng Train vs Test Shift (Covariate Shift)")
ax2.legend(loc="upper left", fontsize=9)
ax2.text(
    0.97,
    0.06,
    f"• Chênh lệch lớn nhất Train–Test: {max_shift:.2f}%\\n"
    f"  → Train/Test chia IID (cùng phân phối vùng)!\\n"
    f"  → Chọn Stratified K-Fold (KHÔNG dùng GroupKFold).\\n\\n"
    f"• Nhiễu nhãn nội tại (Irreducible Error):\\n"
    f"  {n_dup_rows:,} dòng ({n_dup_groups:,} tổ hợp) trùng 100% 38 biến\\n"
    f"  nhưng Oracle Bayes chỉ đạt tối đa {bayes_ceil*100:.2f}%!",
    transform=ax2.transAxes,
    ha="right",
    va="bottom",
    fontsize=8.8,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8F9FA", edgecolor="#5D6D7E"),
)

plt.tight_layout()
plt.savefig(EDA_FIG_DIR / "06_information_theory_and_shift.png")
plt.show()
"""
)

md(
    """
## 1.7 Tổng kết Chặng 1 & Danh sách Quyết định Chuyển sang Chặng 2

| Phát hiện thực nghiệm (EDA) | Giải thích Under the hood | Quyết định kỹ thuật cho Chặng 2+ |
|---|---|---|
| `damage_grade` mất cân bằng (9.6% / 56.9% / 33.5%) & có thứ tự | Majority baseline đạt Micro-F1 = 0.569 nhưng Macro-F1 = 0.242 | Theo dõi **Micro-F1**, **Macro-F1** và **QWK** song song; thử nghiệm cả class weights và post-processing threshold |
| `geo_level_1 → 2 → 3` là cây phân cấp chặt, giải thích >31% entropy; test có 266 mã `geo_3` unseen | Cardinality 11,595 gây finite-sample bias ~4.9% entropy nếu encode thô | Áp dụng **Out-of-Fold Hierarchical Empirical Bayes Target Encoding** (lùi `geo3 → geo2 → geo1 → global`) + Frequency Encoding |
| `age = 995` (0.53%) có Grade 1 = 12.9% (gấp 11.7× nhóm 85–200 tuổi) | `995` là sentinel code (Unknown), làm méo `std(age)` gấp 3.8× | **KHÔNG clip 995 → 200**; tạo cờ `is_age_995 = 1`, đặt `age = NaN` (Tree) hoặc impute theo vùng (Linear) |
| Tương tác phi tuyến Địa lý × Kết cấu & đa cộng tuyến `floors–height` ($r=0.755$) | Mô hình cộng tính tuyến tính không biểu diễn được hiệu ứng phụ thuộc vùng | Tạo đặc trưng hình học (`height_per_floor`, `area_to_height`, tổng kết cấu hiện đại/truyền thống); ưu tiên họ Tree/GBDT |
| Train/Test đồng nhất vùng (`max diff = 0.28%`), `building_id` tương quan 0.001 | Dữ liệu được chia IID, `building_id` là ID ngẫu nhiên | Loại bỏ `building_id`; dùng **5-Fold Stratified Cross-Validation** cố định chung cho mọi mô hình |
| 28,544 dòng trùng 100% đặc trưng nhưng Oracle Bayes tối đa 85.66% | Irreducible Error (vi địa chất, thi công không quan sát được) | Hiểu giới hạn trần thực tế của mô hình và tránh overfit cố ép train accuracy lên 100% |
"""
)

nb["cells"] = cells
out_path = Path("notebooks/01_eda_deep_dive.ipynb")
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {out_path} with {len(cells)} cells.")
