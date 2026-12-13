"""Build notebooks/02_validation_and_fe.ipynb with rich explanations and visualizations."""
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
# Chặng 2: Chiến lược Validation, Tiền xử lý & Feature Engineering (Ablation Study)

Ở Chặng 1, EDA đã chỉ ra 4 bài toán kỹ thuật cốt lõi:
1. **Validation & Metrics:** Train/Test phân bố IID (`max shift = 0.28%`), nhãn mất cân bằng $5.9\\times$ và có thứ tự $\\Rightarrow$ dùng **5-Fold Stratified Cross-Validation** cố định (`seed=42`) đánh giá song song **Micro-F1**, **Macro-F1**, **QWK** và **Log-Loss**.
2. **High-Cardinality Geo Hierarchy (`geo_1 → geo_2 → geo_3`):** Giải thích >31% Entropy nhưng có $K=11{,}595$ nhãn, $41.4\\%$ nhóm $\\le 10$ mẫu và $266$ nhãn unseen ở Test.
3. **Dị thường `age = 995`:** Mã Unknown bị nhầm thành tuổi siêu lớn, bẻ cong độ lệch chuẩn $3.8\\times$.
4. **Kỹ thuật tạo đặc trưng (Feature Engineering):** Liệu đặc trưng vật lý, ngữ cảnh không gian (*X-only*) và Target Encoding phân tầng có thực sự cải thiện mô hình — và có hiện tượng bất ngờ nào khi kết hợp chúng không?

Toàn bộ kết quả thực nghiệm trên $N = 260{,}601$ mẫu được tái lập từ pipeline chuẩn hóa trong `src/features.py` và `src/run_stage2_experiments.py`.
"""
)

code(
    """
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path("..").resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import set_plot_style, FIGURES_DIR, load_raw_data
from src.features import EarthquakeFeaturePipeline

set_plot_style()
FE_FIG_DIR = FIGURES_DIR / "02_fe"
FE_FIG_DIR.mkdir(parents=True, exist_ok=True)

with open(FE_FIG_DIR / "stage2_results.json", "r", encoding="utf-8") as f:
    res = json.load(f)

print("Loaded Stage 2 benchmark results:")
print("  - Exp 2.1 keys:", list(res["exp1_leakage_smoothing"].keys()))
print("  - Exp 2.2 keys:", list(res["exp2_age_995"].keys()))
print("  - Exp 2.3 steps:", len(res["exp3_ablation_5fold"]), "+ pruning checks:", len(res["exp3_pruning_followup"]))
"""
)

md(
    """
## 2.1 Thí nghiệm Đối chứng Data Leakage: Ảo giác CV của Naive Target Encoding

### Cơ chế Under the hood
Khi mã hóa biến `geo_level_3_id` ($K = 11{,}595$) bằng xác suất trung bình của nhãn mục tiêu $y$:
- **Cách làm sai phổ biến (Naive Full-Train TE):** Tính tỷ lệ `damage_grade` của từng `geo_3` trên **toàn bộ tập train** rồi mới chia K-Fold CV. Khi đó, với các cụm `geo_3` chỉ có $n = 1\\dots 5$ mẫu, **nhãn của chính mẫu validation đã rò rỉ trực tiếp vào đặc trưng của nó**. Cây quyết định lập tức "nghiện" cột bị leak này, bỏ bê các đặc trưng kết cấu và dự báo xác suất tự tin thái quá ($\\hat{p} \\to 0$ hoặc $1$).
- **Chuẩn mực vàng (Nested Inner Out-of-Fold + Hierarchical Empirical Bayes Smoothing):**
  - Bên trong mỗi outer training fold, ta chia tiếp **5 inner folds**: mỗi mẫu train chỉ nhận ước lượng target encoding tính từ $4/5$ inner folds *không chứa nó*.
  - Tập validation/test nhận ước lượng tính từ toàn bộ outer training fold, và áp dụng công thức **co Bayes phân tầng (Hierarchical Empirical Bayes Shrinkage)** bám sát cây hành chính `geo_3 → geo_2 → geo_1 → global`:
    $$\\hat{p}^{(1)}_{g_1,c} = \\frac{S_{g_1,c} + m_1 p^{\\text{global}}_c}{n_{g_1} + m_1}, \\quad \\hat{p}^{(2)}_{g_2,c} = \\frac{S_{g_2,c} + m_2 \\hat{p}^{(1)}_{\\text{parent}(g_2),c}}{n_{g_2} + m_2}, \\quad \\hat{p}^{(3)}_{g_3,c} = \\frac{S_{g_3,c} + m_3 \\hat{p}^{(2)}_{\\text{parent}(g_3),c}}{n_{g_3} + m_3}$$
"""
)

code(
    """
comp = res["exp1_leakage_smoothing"]["comparison"]
n_small = res["exp1_leakage_smoothing"]["n_small_slice"]

rows = []
for item in comp:
    rows.append({
        "Phương pháp": item["label"],
        "CV Micro-F1": item["cv"]["micro_f1"],
        "Hidden-Test Micro-F1": item["hid"]["micro_f1"],
        "Gap (CV - Test)": item["cv"]["micro_f1"] - item["hid"]["micro_f1"],
        "CV LogLoss": item["cv"]["log_loss"],
        "Hidden-Test LogLoss": item["hid"]["log_loss"],
        f"Small/Unseen geo3 LogLoss (n={n_small:,})": item["hid_small_geo3"]["log_loss"],
    })
df_leak = pd.DataFrame(rows)
display(df_leak.round(4))

fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.5), gridspec_kw={"width_ratios": [1.12, 1.0]})

labels_short = ["A. Raw Geo IDs\\n(Không TE)", "B. Naive Full-Train\\nTE (BỊ LEAKAGE!)", "C. OOF TE\\n(Không mịn m=0)", "D. OOF Hierarchical\\nEB (m3=30)"]
x = np.arange(len(labels_short))
w = 0.35

# Panel A: CV vs Hidden-Test Micro-F1
ax = axes[0]
cv_f1 = [c["cv"]["micro_f1"] for c in comp]
hi_f1 = [c["hid"]["micro_f1"] for c in comp]
b1 = ax.bar(x - w/2, cv_f1, width=w, color="#4A90E2", edgecolor="#222222", label="3-Fold CV trên Dev (80%)")
b2 = ax.bar(x + w/2, hi_f1, width=w, color="#2E7D32", edgecolor="#222222", label="Hidden Test thực chiến (20%)")

# Highlight leaky bar in red
b1[1].set_color("#E74C3C")
b2[1].set_color("#922B21")

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.0012, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(labels_short, fontsize=9)
ax.set_ylim(0.715, 0.774)
ax.set_ylabel("Micro-F1 Score")
ax.set_title("A. Ảo giác CV của Data Leakage vs Thực chiến (Hidden Test)")
ax.legend(loc="upper right", fontsize=9)
ax.annotate(
    "CV ảo vọt lên 0.7620\\nnhưng Test rớt 0.7473!\\n(Thua OOF sạch 0.7509)",
    xy=(1 - w/2, cv_f1[1]),
    xytext=(2.25, 0.761),
    fontsize=8.8,
    fontweight="bold",
    color="#922B21",
    arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.5),
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FDEDEC", edgecolor="#C0392B"),
)

# Panel B: Log-Loss explosion on Hidden Test (Global vs Small/Unseen geo3 slice)
ax2 = axes[1]
hi_ll = [c["hid"]["log_loss"] for c in comp]
sm_ll = [c["hid_small_geo3"]["log_loss"] for c in comp]
c1 = ax2.bar(x - w/2, hi_ll, width=w, color="#5D6D7E", edgecolor="#222222", label="Hidden Test — Toàn cục")
c2 = ax2.bar(x + w/2, sm_ll, width=w, color="#F39C12", edgecolor="#222222", label=f"Lát cắt vùng nhỏ geo3 ≤ 10 (n={n_small:,})")
c1[1].set_color("#C0392B")
c2[1].set_color("#7B241C")

for bars in (c1, c2):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax2.axhline(np.log(3), color="#8E44AD", linestyle="--", lw=1.4, label=f"Ngưỡng đoán ngẫu nhiên ln(3) = {np.log(3):.3f}")
ax2.set_xticks(x)
ax2.set_xticklabels(labels_short, fontsize=9)
ax2.set_ylim(0, 1.48)
ax2.set_ylabel("Multi-class Log-Loss (càng thấp càng tốt)")
ax2.set_title("B. Hậu quả Overconfidence: Log-Loss NỔ TUNG ở vùng nhỏ!")
ax2.legend(loc="upper right", fontsize=8.4)
ax2.annotate(
    "Log-Loss = 1.293!\\nTỆ HƠN ĐOÁN NGẪU NHIÊN!\\n(Overconfident do leak)",
    xy=(1 + w/2 + 0.05, sm_ll[1] - 0.05),
    xytext=(2.35, 0.86),
    ha="center",
    fontsize=8.5,
    fontweight="bold",
    color="#7B241C",
    arrowprops=dict(arrowstyle="->", color="#7B241C", lw=1.5),
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FDEDEC", edgecolor="#7B241C"),
)

plt.tight_layout()
plt.savefig(FE_FIG_DIR / "01_leakage_vs_oof_trap.png")
plt.show()
"""
)

md(
    """
## 2.2 Đánh đổi Bias–Variance của Tham số Làm mịn ($m_3$) trong Hierarchical Empirical Bayes

Trọng số tin cậy dành cho trung bình thực nghiệm ở `geo_level_3` là $w(n) = \\frac{n}{n + m_3}$, còn trọng số kéo về vùng cha `geo_level_2` là $1 - w(n) = \\frac{m_3}{n + m_3}$:
- Khi $m_3 \\to 0$: Giữ trọn biến động cục bộ $\\Rightarrow$ **Phương sai cao (High Variance)** ở các cụm dân cư ít mẫu.
- Khi $m_3 \\to \\infty$: Ép mọi cụm `geo_3` về giống hệt xã/phường cha `geo_2` $\\Rightarrow$ **Thiên vị cao (High Bias)**, đánh mất tín hiệu vi địa chất đặc thù của từng cụm!
- Thực nghiệm quét $m_3 \\in \\{0, 2, 5, 15, 30, 60, 150\\}$ tìm chính xác "điểm vàng" cân bằng Bias–Variance!
"""
)

code(
    """
sweep = res["exp1_leakage_smoothing"]["smoothing_sweep"]
m_vals = [s["m3"] for s in sweep]
hid_f1 = [s["hid"]["micro_f1"] for s in sweep]
hid_ll = [s["hid"]["log_loss"] for s in sweep]
cv_f1 = [s["cv"]["micro_f1"] for s in sweep]

fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.0))

# Panel A: Mathematical Shrinkage Weight Curve w(n) = n / (n + m)
ax = axes[0]
n_grid = np.logspace(0, 3, 200)
for m, col in [(2, "#2E86AB"), (10, "#27AE60"), (30, "#C73E1D"), (100, "#8E44AD")]:
    w_n = n_grid / (n_grid + m) * 100
    lw = 2.6 if m == 30 else 1.8
    ax.plot(n_grid, w_n, lw=lw, color=col, label=f"m3 = {m}" + (" (chọn)" if m == 30 else ""))

ax.axvline(14, color="#555555", linestyle=":", lw=1.3)
ax.text(15.5, 14, "Trung vị cỡ mẫu\\ngeo_level_3 (n = 14)", fontsize=8.8, color="#444444")
ax.scatter([14], [14 / (14 + 30) * 100], color="#C73E1D", s=60, zorder=5)
ax.annotate(
    "Tại n=14, m3=30:\\n32% tín hiệu geo_3\\n+ 68% prior từ geo_2",
    xy=(14, 31.8),
    xytext=(42, 34),
    fontsize=8.6,
    arrowprops=dict(arrowstyle="->", color="#C73E1D", lw=1.3),
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F3", edgecolor="#C73E1D"),
)
ax.set_xscale("log")
ax.set_xlabel("Cỡ mẫu trong cụm geo_level_3 (n, thang Log)")
ax.set_ylabel("Trọng số tin vào dữ liệu cục bộ geo_3 (%)")
ax.set_title("A. Cơ chế Co Bayes phân tầng: w(n) = n / (n + m3)")
ax.legend(loc="upper left", fontsize=9)

# Panel B: Empirical Bias-Variance U-curve across m3
ax2 = axes[1]
x_idx = np.arange(len(m_vals))
l1 = ax2.plot(x_idx, hid_f1, marker="o", lw=2.3, ms=7, color="#1F618D", label="Hidden-Test Micro-F1 (trục trái ↑)")
ax2.set_xticks(x_idx)
ax2.set_xticklabels([str(int(m)) for m in m_vals])
ax2.set_xlabel("Siêu tham số làm mịn m3 (ưu tiên kéo về geo_level_2)")
ax2.set_ylabel("Hidden-Test Micro-F1 (cao hơn tốt hơn)", color="#1F618D")
ax2.tick_params(axis="y", labelcolor="#1F618D")
ax2.set_ylim(0.7488, 0.7515)

ax2_r = ax2.twinx()
l2 = ax2_r.plot(x_idx, hid_ll, marker="s", lw=2.2, ms=6.5, linestyle="--", color="#C0392B", label="Hidden-Test Log-Loss (trục phải ↓)")
ax2_r.set_ylabel("Hidden-Test Log-Loss (thấp hơn tốt hơn)", color="#C0392B")
ax2_r.tick_params(axis="y", labelcolor="#C0392B")
ax2_r.set_ylim(0.5554, 0.5590)
ax2_r.grid(False)

best_i = m_vals.index(30.0)
ax2.axvline(best_i, color="#27AE60", linestyle=":", lw=1.8)
ax2.annotate(
    "Điểm vàng m3 = 30\\nMicro-F1 = 0.7509 (max)\\nLog-Loss = 0.5561 (min)",
    xy=(best_i, hid_f1[best_i]),
    xytext=(best_i - 2.35, 0.75105),
    fontsize=8.6,
    fontweight="bold",
    color="#1E8449",
    arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.4),
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#EAFAF1", edgecolor="#27AE60"),
)
ax2.text(0.05, 0.08, "← High Variance\\n(nhiễu mẫu nhỏ)", transform=ax2.transAxes, fontsize=8.4, color="#666666")
ax2.text(0.73, 0.08, "High Bias →\\n(mờ tín hiệu geo3)", transform=ax2.transAxes, fontsize=8.4, color="#666666")

lines = l1 + l2
ax2.legend(lines, [l.get_label() for l in lines], loc="lower center", fontsize=8.4)
ax2.set_title("B. Thực nghiệm Bias–Variance Trade-off theo m3")

plt.tight_layout()
plt.savefig(FE_FIG_DIR / "02_smoothing_bias_variance.png")
plt.show()
"""
)

md(
    """
## 2.3 Giải phẫu Dị thường `age = 995`: Slice Evaluation trên Linear vs Tree

Nếu chỉ nhìn điểm trung bình toàn cục (Global F1), vì `age == 995` chỉ chiếm **0.53%** mẫu nên tác động của nó dễ bị che khuất. Khi ta thực hiện **Slice Evaluation** (đánh giá riêng trên nhóm `age == 995`) và soi vào trọng số $w_{\\text{age}}$ của Logistic Regression, cơ chế toán học hiện ra rõ như ban ngày:
- **Raw (`age = 995` nguyên bản):** Do $z_{995} = +13.17$ và nhóm này lại có tỷ lệ Grade 1 cao (13.6%), thuật toán tối ưu Cross-Entropy buộc phải **bóp nghẹt trọng số $w_{\\text{age, G1}}$ từ `-0.401` xuống `-0.018` (giảm 22.8×!)** $\\Rightarrow$ làm mô hình tuyến tính bị "mù" đặc trưng tuổi trên $99.5\\%$ công trình bình thường!
- **Naive `clip(upper=200)`:** Phục hồi phần nào độ lớn trọng số (`-0.242`), nhưng vì ép sai nhóm Unknown thành nhà 200 tuổi ($z = +7.56$), logit của Grade 1 bị trừ mạnh $-0.242 \\times 7.56 = -1.83$ $\\Rightarrow$ **tỷ lệ dự đoán Grade 1 trên lát cắt `age==995` sập về đúng 0.0% (`F1_G1 = 0.000`!)**, Log-Loss nổ lên **`0.989`**!
- **`is_age_995` + `NaN`/Impute:** Giải phóng hoàn toàn đòn bẩy ($z_{995} = 0$), trọng số thật $w_{\\text{age, G1}} = -0.401$ được khôi phục nguyên vẹn, thắng tuyệt đối ở **cả Global lẫn Slice** (`Slice Macro-F1: 0.426 → 0.555`, `Slice Log-Loss: 0.989 → 0.742`)!
"""
)

code(
    """
age_lr = res["exp2_age_995"]["logistic"]
age_lgb = res["exp2_age_995"]["lightgbm"]

rows_age = []
for m_name, items in [("Logistic Regression", age_lr), ("LightGBM", age_lgb)]:
    for it in items:
        rows_age.append({
            "Model": m_name,
            "Cách xử lý age=995": it["mode"],
            "Global Micro-F1": it["global"]["micro_f1"],
            "Slice995 Micro-F1": it["slice_995"]["micro_f1"],
            "Slice995 Macro-F1": it["slice_995"]["macro_f1"],
            "Slice995 F1(G1)": it["slice_995"]["f1_g1"],
            "Slice995 LogLoss": it["slice_995"]["log_loss"],
            "Pred G1% (True=13.6%)": it["pred_g1_rate_995"] * 100,
        })
display(pd.DataFrame(rows_age).round(4))

fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))
modes = ["Raw\\n(giữ 995)", "Naive Clip\\n(995 → 200)", "Indicator + NaN\\n(Chuẩn bản chất)"]
x = np.arange(3)

# Panel A: Under-the-hood Coefficient Attenuation vs Leverage on Logistic Regression
ax = axes[0]
abs_coefs = [abs(it["age_coef_g1"]) for it in age_lr]
z_vals = [it["z_value_of_995"] for it in age_lr]

bars = ax.bar(x - 0.18, abs_coefs, width=0.35, color=["#E67E22", "#C0392B", "#2E86AB"], edgecolor="#222222", label="|Trọng số w_age cho Grade 1| (trục trái)")
for bar, val in zip(bars, abs_coefs):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax.set_ylabel("Độ lớn trọng số |w_age, Grade 1| (Logistic Regression)", color="#1B4F72")
ax.set_ylim(0, 0.49)
ax.set_xticks(x)
ax.set_xticklabels(modes, fontsize=9.5)

ax_r = ax.twinx()
bars_z = ax_r.bar(x + 0.18, z_vals, width=0.35, color="#BDC3C7", hatch="//", edgecolor="#555555", alpha=0.85, label="Điểm đòn bẩy Z-score của age=995 (trục phải)")
for bar, val in zip(bars_z, z_vals):
    ax_r.text(bar.get_x() + bar.get_width()/2, val + 0.35, f"z = {val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#444444")
ax_r.set_ylabel("Z-score đòn bẩy tại age = 995", color="#555555")
ax_r.set_ylim(0, 15.8)
ax_r.grid(False)
ax.set_title("A. Under the hood (LogReg): Bóp nghẹt trọng số vs Đòn bẩy Z")

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax_r.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.3)

# Panel B: Slice Evaluation on age == 995 (Logistic Regression)
ax2 = axes[1]
w = 0.26
sl_macro = [it["slice_995"]["macro_f1"] for it in age_lr]
sl_f1g1 = [it["slice_995"]["f1_g1"] for it in age_lr]
sl_ll = [it["slice_995"]["log_loss"] for it in age_lr]

b_m = ax2.bar(x - w, sl_macro, width=w, color="#2E86AB", edgecolor="#222222", label="Slice Macro-F1 (↑)")
b_g1 = ax2.bar(x, sl_f1g1, width=w, color="#27AE60", edgecolor="#222222", label="Slice F1 Grade 1 (↑)")
b_ll = ax2.bar(x + w, sl_ll, width=w, color="#C73E1D", edgecolor="#222222", label="Slice Log-Loss (↓)")

for bars in (b_m, b_g1, b_ll):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels(modes, fontsize=9.5)
ax2.set_ylim(0, 1.18)
ax2.set_ylabel("Giá trị độ đo trên lát cắt age == 995 (n = 280)")
ax2.set_title("B. Slice Evaluation (age == 995): Clip 200 'giết chết' Grade 1!")
ax2.legend(loc="upper right", fontsize=8.6)
ax2.annotate(
    "Clip → 200 đẩy Pred G1 = 0.0%!\\nF1(G1) sập về 0.000, LogLoss = 0.989",
    xy=(1, 0.08),
    xytext=(0.82, 0.60),
    ha="center",
    fontsize=8.3,
    fontweight="bold",
    color="#922B21",
    arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.5),
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDEDEC", edgecolor="#C0392B"),
)

plt.tight_layout()
plt.savefig(FE_FIG_DIR / "03_age_995_linear_vs_tree.png")
plt.show()
"""
)

md(
    """
## 2.4 Ablation Study 5-Fold Stratified CV & Giải phẫu Hiện tượng Feature Synergy / Split Budget

Chúng ta cộng dồn từng cụm đặc trưng trên **cùng 5-Fold Stratified CV ($N = 260{,}601$)** với cùng cấu hình LightGBM cố định (`350 cây, num_leaves=63, lr=0.08`):
- **S0:** Raw Baseline ($38$ features gốc)
- **S1:** `+ Fix age=995` (`is_age_995` + `NaN`)
- **S2:** `+ Physics & Structural FE` ($+20$ đặc trưng tỷ số hình học, tổng hợp kết cấu và 3 tương tác categorical)
- **S3:** `+ Spatial Context` ($+23$ đặc trưng mật độ & trung bình hàng xóm theo `geo_2/geo_3`, **hoàn toàn không dùng nhãn `y`**!)
- **S4:** `+ Hierarchical OOF Target Encoding` ($+14$ đặc trưng xác suất hậu nghiệm Bayes phân tầng `m=(10, 15, 30)`, kỳ vọng & entropy cục bộ)

### Phát hiện bất ngờ & Giải phẫu Under the hood:
Tại sao bước **S2 đứng riêng** lại làm giảm nhẹ Micro-F1 (`0.7363 → 0.7343`), nhưng khi đi cùng **S3 + S4** thì **`S4_full` (`0.7513`, LogLoss `0.5569`) lại nhỉnh hơn `S4_no_S2` (`0.7512`, LogLoss `0.5572`)**?
- **Hiệu ứng Cạnh tranh Ngân sách Chia nhánh (*Split Budget Competition*):** Khi chưa có Spatial Context & Target Encoding (ở bước S2), tín hiệu địa lý mạnh nhất bị "nhốt" trong 3 số nguyên rời rạc `geo_level_1/2/3_id`. Với số cây cố định, LightGBM phải tốn rất nhiều nhát cắt để cô lập hàng nghìn mã vùng. Việc thêm 20 biến vật lý/tổ hợp kết cấu tương quan chặt với biến gốc đã **cướp các nhát cắt sớm** từ nhánh địa lý $\\Rightarrow$ làm giảm điểm `-0.0020`.
- **Hiệu ứng Cộng hưởng (*Feature Synergy*):** Khi S3 + S4 đã nén toàn bộ bản đồ địa lý vào vài đặc trưng liên tục cực mịn (`te_geo3_p*`, `geo3_mean_*`), cây chỉ tốn rất ít nhát cắt để xử lý địa lý, từ đó **giải phóng ngân sách split** để khai thác tinh tế các đặc trưng vật lý trong S2!
"""
)

code(
    """
abl = res["exp3_ablation_5fold"]
prun = res["exp3_pruning_followup"]

# Summary table
all_rows = []
for item in abl + prun:
    m = item["metrics"]
    all_rows.append({
        "Cấu hình Feature": item["step"],
        "Số cột": item["n_features"],
        "Micro-F1": m["micro_f1"],
        "Macro-F1": m["macro_f1"],
        "QWK": m["qwk"],
        "F1 (G1)": m["f1_g1"],
        "Log-Loss": m["log_loss"],
    })
df_abl = pd.DataFrame(all_rows)
display(df_abl.round(4))

# Main 5 progressive steps S0..S4
main_steps = abl[:5]
step_labels = ["S0: Raw\\n(38 cols)", "S1: +Age Fix\\n(39 cols)", "S2: +Physics\\n& Struct (59)", "S3: +Spatial\\nX-only (82)", "S4: +Hier OOF\\nTE (96 cols)"]
micros = [s["metrics"]["micro_f1"] for s in main_steps]
macros = [s["metrics"]["macro_f1"] for s in main_steps]
qwks = [s["metrics"]["qwk"] for s in main_steps]
lls = [s["metrics"]["log_loss"] for s in main_steps]

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

# Panel A: Progressive Ablation Study across 3 metrics
ax = axes[0]
x = np.arange(len(step_labels))
ax.plot(x, micros, marker="o", lw=2.5, ms=8, color="#1F618D", label="Micro-F1 (chính)")
ax.plot(x, macros, marker="s", lw=2.3, ms=7.5, color="#D35400", label="Macro-F1 (công bằng 3 lớp)")
ax.plot(x, qwks, marker="^", lw=2.3, ms=7.5, color="#1E8449", label="QWK (phản ánh tính thứ tự)")

for i in range(len(x)):
    ax.text(i, micros[i] + 0.005, f"{micros[i]:.4f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#1F618D")
    ax.text(i, macros[i] + 0.005, f"{macros[i]:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#D35400")
    ax.text(i, qwks[i] - 0.012, f"{qwks[i]:.4f}", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#1E8449")

ax.annotate(
    "Giảm -0.0020\\n(Cạnh tranh split\\nvới Raw Geo IDs!)",
    xy=(2, micros[2]),
    xytext=(1.15, 0.712),
    ha="center",
    fontsize=8.3,
    color="#922B21",
    arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.3),
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDEDEC", edgecolor="#C0392B"),
)
ax.annotate(
    "Cú nhảy +1.45% từ\\nSpatial Context (X-only!)",
    xy=(3, micros[3]),
    xytext=(2.95, 0.717),
    ha="center",
    fontsize=8.4,
    fontweight="bold",
    color="#154360",
    arrowprops=dict(arrowstyle="->", color="#154360", lw=1.4),
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#EBF5FB", edgecolor="#2E86AB"),
)

ax.set_xticks(x)
ax.set_xticklabels(step_labels, fontsize=9)
ax.set_ylim(0.565, 0.775)
ax.set_ylabel("Điểm số 5-Fold Stratified CV (N = 260,601)")
ax.set_title("A. Ablation Study: Đóng góp thực tế của từng nhóm Feature")
ax.legend(loc="lower right", fontsize=8.8)

# Panel B: Feature Synergy & Split Budget Diagnosis (Delta Log-Loss)
ax2 = axes[1]
diag_names = [
    "Trước Spatial+TE:\\nS1 → S2 (Full)",
    "Trước Spatial+TE:\\nS1 → S2 (bỏ 3 cat inter)",
    "Sau Spatial+TE:\\nS4(no S2) → S4(pruned)",
    "Sau Spatial+TE:\\nS4(no S2) → S4(Full)",
]
s1_ll = abl[1]["metrics"]["log_loss"]
s2_ll = abl[2]["metrics"]["log_loss"]
s2c_ll = prun[0]["metrics"]["log_loss"]
s4_no_s2_ll = prun[1]["metrics"]["log_loss"]
s4_pruned_ll = prun[2]["metrics"]["log_loss"]
s4_full_ll = abl[4]["metrics"]["log_loss"]

deltas = [
    (s2_ll - s1_ll) * 1000,
    (s2c_ll - s1_ll) * 1000,
    (s4_pruned_ll - s4_no_s2_ll) * 1000,
    (s4_full_ll - s4_no_s2_ll) * 1000,
]
colors = ["#C0392B" if d > 0 else "#27AE60" for d in deltas]
y_pos = np.arange(len(diag_names))
bars = ax2.barh(y_pos, deltas, color=colors, height=0.55, edgecolor="#222222")
ax2.axvline(0, color="#222222", lw=1.1)

for bar, d in zip(bars, deltas):
    offset = 0.12 if d > 0 else -0.12
    ha = "left" if d > 0 else "right"
    ax2.text(d + offset, bar.get_y() + bar.get_height()/2, f"{d:+.2f} (×10⁻³)", va="center", ha=ha, fontsize=9, fontweight="bold")

ax2.set_yticks(y_pos)
ax2.set_yticklabels(diag_names, fontsize=8.8)
ax2.invert_yaxis()
ax2.set_xlim(-1.4, 4.6)
ax2.set_xlabel("Thay đổi Log-Loss × 10⁻³  (Âm = TỐT HƠN ↓  |  Dương = TỆ HƠN ↑)")
ax2.set_title("B. Giải phẫu Split Budget: Khi nào S2 gây hại vs có ích?")
ax2.text(
    0.97,
    0.06,
    "Kết luận chốt bộ Feature S4 (96 cols):\\n"
    "• Micro-F1: 0.7363 → 0.7513 (+1.50%)\\n"
    "• Macro-F1: 0.6784 → 0.7047 (+2.63%)\\n"
    "• QWK:      0.5946 → 0.6260 (+3.14%)\\n"
    "• Log-Loss: 0.5936 → 0.5569 (-0.0367)",
    transform=ax2.transAxes,
    ha="right",
    va="bottom",
    fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.38", facecolor="#EAFAF1", edgecolor="#27AE60"),
)

plt.tight_layout()
plt.savefig(FE_FIG_DIR / "04_ablation_and_synergy.png")
plt.show()
"""
)

md(
    """
## 2.5 Tổng kết Chặng 2 & Chốt Pipeline Đặc trưng cho Chặng 3

1. **Validation & Anti-Leakage:** Đã chứng minh thực nghiệm `Naive TE` tạo ảo giác CV `0.7620` nhưng phá nát xác suất thực chiến (`Hidden-Test Log-Loss = 0.6901`, và trên nhóm vùng nhỏ `1.2928 > ln(3)`!). Đóng gói **Nested Inner 5-Fold OOF + Hierarchical Empirical Bayes Smoothing (`m1=10, m2=15, m3=30`)** trong `src/features.py` đảm bảo zero-leakage tuyệt đối.
2. **Tiền xử lý `age = 995`:** Chứng minh qua hệ số $w_{\\text{age, G1}}$ (`-0.018 → -0.242 → -0.401`) và Slice Evaluation (`Slice F1_G1: 0.000 → 0.369`) rằng tách `is_age_995` + `NaN`/Impute là lựa chọn duy nhất đúng bản chất cho cả họ Linear lẫn Tree.
3. **Bộ đặc trưng cuối cùng (`S4` — 96 features):**
   - Mang lại bước nhảy lớn ngay trên cùng một mô hình LightGBM cố định: **Micro-F1 `+1.50%` (`0.7363 → 0.7513`)**, **Macro-F1 `+2.63%` (`0.6784 → 0.7047`)**, **QWK `+3.14%` (`0.5946 → 0.6260`)**, **Log-Loss `-0.0367` (`0.5936 → 0.5569`)**.
   - Đặc biệt, riêng cụm **Spatial Context không giám sát (*X-only*, không hề dùng nhãn `y`)** đã đóng góp tới **`+1.25%` Micro-F1** so với dữ liệu thô bằng cách biến các mã định danh `geo_level_2/3_id` vô nghĩa thành tọa độ vật lý-địa chất liên tục của khu dân cư!
"""
)

nb["cells"] = cells
out_path = Path("notebooks/02_validation_and_fe.ipynb")
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {out_path} with {len(cells)} cells.")
