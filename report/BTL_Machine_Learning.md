# BÀI TẬP LỚN HỌC MÁY: DỰ ĐOÁN MỨC ĐỘ THIỆT HẠI CÔNG TRÌNH SAU ĐỘNG ĐẤT (RICHTER'S PREDICTOR)

> **Triết lý nghiên cứu:** Không coi mô hình Học máy như "hộp đen". Mọi quyết định về độ đo, chia tập kiểm định, tiền xử lý, kỹ thuật đặc trưng (Feature Engineering), chọn thuật toán và tinh chỉnh đều được dẫn dắt bởi **bằng chứng trực quan** và **giải phẫu cơ chế toán học bên dưới (*under the hood*)**.

---

## Chương 1. Định nghĩa Bài toán & Phân tích Khám phá Dữ liệu Chuyên sâu (EDA)

**Notebook thực nghiệm tương ứng:** [`notebooks/01_eda_deep_dive.ipynb`](../notebooks/01_eda_deep_dive.ipynb)

### 1.1 Tổng quan dữ liệu
Bộ dữ liệu **Richter's Predictor: Modeling Earthquake Damage** ghi nhận thiệt hại của các công trình sau trận động đất Gorkha (2015) tại Nepal:
- **Tập huấn luyện (`train_values.csv` + `train_labels.csv`):** $N = 260{,}601$ công trình, $38$ đặc trưng (không tính `building_id`) và $1$ biến mục tiêu `damage_grade` $\in \{1, 2, 3\}$.
- **Tập kiểm tra (`test_values.csv`):** $86{,}868$ công trình (tỷ lệ chia Train/Test đúng $75\% / 25\%$).
- **Dữ liệu khuyết bề mặt:** $0$ giá trị `NaN` ở cả Train và Test — tuy nhiên phân tích sâu ở Mục 1.3 chứng minh vẫn tồn tại **dữ liệu khuyết ẩn (disguised missingness)** dưới dạng mã quy ước `age = 995`.

38 đặc trưng chia thành 4 nhóm ngữ nghĩa:
1. **Phân cấp địa lý (3 biến số nguyên định danh):** `geo_level_1_id` ($K=31$), `geo_level_2_id` ($K=1{,}414$), `geo_level_3_id` ($K=11{,}595$).
2. **Thông số vật lý & nhân khẩu học (5 biến số):** `count_floors_pre_eq`, `age`, `area_percentage`, `height_percentage`, `count_families`.
3. **Kết cấu xây dựng dạng phân loại (8 biến categorical):** `foundation_type`, `roof_type`, `ground_floor_type`, `other_floor_type`, `land_surface_condition`, `position`, `plan_configuration`, `legal_ownership_status`.
4. **Cờ nhị phân kết cấu chịu lực & công năng phụ (22 biến binary):** 11 biến `has_superstructure_*` và 11 biến `has_secondary_use*`.

---

### 1.2 Biến mục tiêu (`damage_grade`): Bẫy Mất cân bằng & Tính thứ tự (Ordinal)

![Phân phối damage_grade và bẫy Imbalance](../figures/01_eda/01_target_and_metrics.png)

- **Phân bố thực tế:**
  - **Grade 1 (Thiệt hại thấp):** $25{,}124$ mẫu ($9.64\%$)
  - **Grade 2 (Thiệt hại trung bình):** $148{,}259$ mẫu ($56.89\%$)
  - **Grade 3 (Phá hủy gần hoàn toàn):** $87{,}218$ mẫu ($33.47\%$)
- **Under the hood — Tại sao chỉ nhìn Micro-F1 là chưa đủ?**
  - Trong bài toán phân loại đơn nhãn đa lớp, mỗi mẫu sai làm tăng đồng thời 1 False Positive và 1 False Negative trên tổng toàn cục, dẫn tới đẳng thức $\text{Micro-Precision} = \text{Micro-Recall} = \text{Micro-F1} = \text{Accuracy}$.
  - Do tỷ lệ mất cân bằng lên tới $5.9\times$ giữa lớp lớn nhất (Grade 2) và nhỏ nhất (Grade 1), một mô hình "lười" luôn đoán Grade 2 đạt ngay **Micro-F1 = 0.5689**, nhưng **Macro-F1 chỉ đạt 0.2417** (vì $F_1(\text{Grade 1}) = F_1(\text{Grade 3}) = 0$).
  - Độ bất định ban đầu (Entropy) của nhãn là $H(Y) = -\sum_{c=1}^3 p_c \log_2 p_c = 1.317\text{ bits}$, thấp hơn đáng kể so với mức cực đại đồng đều $\log_2 3 = 1.585\text{ bits}$.
  - Hơn nữa, `damage_grade` là biến **có thứ tự (Ordinal)**: nhầm Grade 1 thành Grade 3 nghiêm trọng hơn nhiều so với nhầm Grade 1 thành Grade 2.
- **Quyết định:** Xuyên suốt thực nghiệm, ta đánh giá đồng bộ 3 độ đo: **Micro-F1** (metric chính thức), **Macro-F1** (đánh giá năng lực nhận diện lớp thiểu số Grade 1), và **Quadratic Weighted Kappa (QWK)** (phạt nặng lỗi lệch 2 bậc $1 \leftrightarrow 3$).

---

### 1.3 Phân cấp địa lý (`geo_level_1 → 2 → 3`): Cây phân cấp chặt & Đuôi dài (Long-tail)

![Phân hóa địa lý và cỡ mẫu đuôi dài](../figures/01_eda/02_geo_hierarchy_signal.png)

- **Kiểm chứng cấu trúc:** Mỗi `geo_level_3_id` thuộc **duy nhất 1** `geo_level_2_id`, và mỗi `geo_level_2_id` thuộc **duy nhất 1** `geo_level_1_id` — tạo thành cây phân cấp hành chính hoàn hảo.
- **Tín hiệu vật lý cực mạnh:** Sự phân hóa thiệt hại phản ánh trực tiếp khoảng cách tới tâm chấn và điều kiện nền đất khu vực:
  - Vùng tâm chấn `geo_level_1_id = 17` ($21{,}813$ công trình): **$80.75\%$ ở Grade 3**, chỉ $1.31\%$ ở Grade 1 ($\bar{y} = 2.795$).
  - Vùng xa tâm chấn `geo_level_1_id = 26` ($22{,}615$ công trình): chỉ **$8.59\%$ ở Grade 3**, tới **$35.50\%$ ở Grade 1** ($\bar{y} = 1.731$).
- **Under the hood — Hai rào cản chết người của High-Cardinality IDs:**
  1. Dù lưu dạng `int64`, mã vùng là **biến định danh không có thứ tự** (vùng 17 không "lớn hơn" vùng 6). Đưa thẳng vào Logistic Regression hay MLP sẽ áp đặt giả định tuyến tính vô nghĩa; còn One-Hot Encoding cho `geo_level_3_id` tạo ra $11{,}595$ cột siêu thưa (sparse).
  2. **Đuôi dài & Unseen categories:** **$41.4\%$** số mã `geo_level_3_id` có $\le 10$ mẫu huấn luyện (trung vị chỉ $14$ mẫu), và tập Test chứa **$266$ mã `geo_level_3_id` + $4$ mã `geo_level_2_id` chưa từng xuất hiện trong Train**. Nếu ước lượng xác suất mục tiêu theo trung bình thô $\hat{p} = \frac{\sum y_i}{n}$, phương sai ước lượng $\frac{p(1-p)}{n}$ sẽ bùng nổ ở các vùng nhỏ và hoàn toàn bó tay với vùng unseen.
- **Quyết định:** Thiết kế **Out-of-Fold Hierarchical Empirical Bayes Target Encoding** co dần ước lượng theo đúng cây phân cấp (`geo_3 → geo_2 → geo_1 → global`) kết hợp với Frequency Encoding.

---

### 1.4 Giải phẫu Dị thường `age = 995`: Tại sao Clip về 200 là Quyết định Sai lầm?

![Bóc trần dị thường age = 995](../figures/01_eda/03_age_sentinel_anomaly.png)

- **Phát hiện:** Toàn bộ giá trị tuổi `age` là bội số của $5$ chạy liên tục từ `0` đến `200`, sau đó bỏ trống hoàn toàn khoảng `[205..990]` và xuất hiện cột đột biến tại **`age = 995`** ở đúng $1{,}390$ công trình tập Train ($0.53\%$) và $461$ công trình tập Test ($0.53\%$).
- **Tác động méo thống kê:** Chỉ $0.53\%$ giá trị `995` kéo độ lệch chuẩn $\sigma(\text{age})$ tăng vọt từ **$19.6$** lên **$73.6$ (gấp $3.8\times$)**. Với mô hình tuyến tính chuẩn hóa bằng Z-score, nhóm `age = 995` nhận giá trị $z \approx +13.2$, tạo đòn bẩy (leverage) bẻ cong siêu phẳng và nén chặt $99.5\%$ nhà bình thường vào một dải hẹp.
- **Bằng chứng bản chất của `age = 995`:**
  - Trên miền `[0, 200]`, tỷ lệ công trình bền vững (Grade 1) **giảm đơn điệu tuyệt đối** theo tuổi: từ **$27.7\%$** (nhà mới `0` tuổi) $\to$ **$13.7\%$** (`5–10`) $\to$ **$7.1\%$** (`15–20`) $\to$ **$3.8\%$** (`25–40`) $\to$ **$2.0\%$** (`45–80`) $\to$ chỉ còn **$1.1\%$** (`85–200`).
  - Trái ngược hoàn toàn, nhóm `age = 995` có tỷ lệ Grade 1 nhảy vọt ngược lên **$12.9\%$** (cao gấp **$11.7\times$** nhóm `85–200` tuổi!), tương đương mặt bằng nhà 5–10 tuổi.
  - $\Rightarrow$ `995` **không phải nhà siêu cổ**, mà là **mã quy ước (sentinel code) cho "không rõ tuổi công trình"** trong phiếu điều tra thực địa.
- **Quyết định:** **Tuyệt đối không dùng `clip(upper=200)`** vì sẽ gán sai bản chất vật lý thành nhà 200 tuổi. Thay vào đó: tách thành biến chỉ báo `is_age_995 = (age == 995)` và đặt `age = NaN` (tận dụng cơ chế học nhánh tối ưu cho giá trị khuyết của LightGBM/XGBoost, hoặc impute theo trung vị vùng cho Linear Model).

---

### 1.5 Tín hiệu Vật lý Kết cấu & Tương tác Phi tuyến Địa lý × Vật liệu

![Phân hóa thiệt hại theo kết cấu công trình](../figures/01_eda/04_structural_signals.png)

![Tương quan biến số và tương tác phi tuyến Địa lý × Kết cấu](../figures/01_eda/05_numeric_interactions.png)

- **Vật lý kết cấu chịu lực:**
  - Nhà xây bằng vật liệu truyền thống không giằng chống chấn chiếm đa số và chịu thiệt hại nặng nề: `mud_mortar_stone` (đá vữa bùn — **$76.2\%$** toàn tập dữ liệu) có $38.2\%$ ở Grade 3 và chỉ $4.4\%$ ở Grade 1; `stone_flag` có tới $47.3\%$ ở Grade 3.
  - Ngược lại, kết cấu hiện đại chống chấn rất tốt: `rc_engineered` (bê tông cốt thép có thiết kế kỹ thuật) có tới **$64.3\%$ ở Grade 1** và chỉ **$1.8\%$ ở Grade 3**; nền móng loại `i` đạt $56.8\%$ Grade 1 (Grade 3 chỉ $2.1\%$); mái loại `x` đạt $47.3\%$ Grade 1 (Grade 3 chỉ $4.5\%$).
  - **$32.5\%$ công trình có từ 2 loại kết cấu trở lên** (nhà lai vật liệu) $\Rightarrow$ gợi ý tạo các đặc trưng đếm số kết cấu hiện đại/truyền thống và tỷ lệ hiện đại hóa.
- **Đa cộng tuyến & Hình học công trình:** `count_floors_pre_eq` và `height_percentage` có tương quan Spearman $r = 0.76$, gợi ý tạo các tỷ số hình học kháng chấn như `height_per_floor` và độ mảnh `slenderness = height / sqrt(area)`.
- **Under the hood — Bằng chứng tương tác phi tuyến (Non-Additive Interaction):**
  - Tại vùng tâm chấn `geo_level_1_id = 17`, nhà đá vữa bùn có tỷ lệ Grade 3 là **$84.4\%$** so với **$19.9\%$** ở nhà bê tông/xi măng (chênh lệch **$64.5$ điểm %**).
  - Tại vùng xa tâm chấn `geo_level_1_id = 26`, hai nhóm này lần lượt là **$14.7\%$** và **$1.3\%$** (chênh lệch chỉ còn **$13.3$ điểm %**).
  - Một mô hình tuyến tính thuần túy (chỉ cộng trọng số độc lập $w_{\text{geo}} + w_{\text{material}}$ trong không gian logit) khó biểu diễn linh hoạt hiệu ứng tương tác bậc cao này cho hàng nghìn vùng địa lý, trong khi các mô hình cây quyết định (Decision Trees / GBDT) tự động học tương tác qua các nhánh phân hoạch lồng nhau (*nested axis-aligned splits*).

---

### 1.6 Xếp hạng Tín hiệu bằng Lý thuyết Thông tin, Covariate Shift & Trần Lý thuyết Bayes

![Theil's U, Miller-Madow Bias, Covariate Shift và Trần Bayes](../figures/01_eda/06_information_theory_and_shift.png)

- **Theil's Uncertainty Coefficient & Hiệu chỉnh Miller-Madow:**
  - Dùng hệ số bất định $U(Y \mid X) = \frac{I(X; Y)}{H(Y)}$ để xếp hạng công bằng mọi kiểu biến, ta thấy 3 tầng địa lý áp đảo tuyệt đối, tiếp theo là `foundation_type` ($7.8\%$), `ground_floor_type` ($5.9\%$), `has_superstructure_mud_mortar_stone` ($5.4\%$), `other_floor_type` ($5.2\%$), `roof_type` ($4.5\%$).
  - **Phát hiện Under the hood về Finite-Sample Bias:** Với biến nhiều giá trị ($K$ lớn), ước lượng Mutual Information thô bị cộng thêm lượng thiên vị dương Miller-Madow:
    $$\text{Bias}_{\text{MM}} = \frac{(K - 1)(C - 1)}{2 N \ln 2}$$
    Với `geo_level_3_id` ($K = 11{,}595$), lượng bias mẫu hữu hạn lên tới **$4.9\%$ Entropy** ($36.6\%$ thô $\to$ **$31.7\%$** thực sau hiệu chỉnh). Điều này lý giải trực tiếp về mặt toán học tại sao `geo_level_3_id` vừa là "mỏ vàng" thông tin, vừa là **nguồn gây overfitting mạnh nhất** nếu không điều chuẩn (regularization/smoothing).
- **Kiểm chứng Covariate Shift (Train vs Test):**
  - Phân phối tỷ lệ 31 vùng `geo_level_1_id` giữa Train và Test nằm khít trên đường chéo $y = x$ với độ lệch cực đại chỉ **$0.28\%$**.
  - `building_id` phân bố đan xen ngẫu nhiên ở Train và Test với tương quan tuyến tính $r = 0.001$ với `damage_grade` $\Rightarrow$ **loại bỏ hoàn toàn** để tránh rò rỉ nhiễu.
  - **Quyết định Validation:** Vì Train/Test tuân theo phân phối IID, ta dùng **5-Fold Stratified Cross-Validation** (giữ nguyên tỷ lệ lớp ở mọi fold), **không dùng GroupKFold** theo tỉnh vì sẽ đo sai bài toán thực tế.
- **Giới hạn Trần Bayes (Irreducible Error):**
  - Toàn bộ tập Train có **$12{,}353$ tổ hợp đặc trưng** xuất hiện $\ge 2$ lần (bao phủ **$28{,}544$ công trình** — $10.95\%$ tập Train) nhưng vẫn tồn tại nhiều công trình **trùng khớp 100% ở tất cả 38 đặc trưng lại mang `damage_grade` khác nhau**.
  - Ngay cả một bộ phân loại lý tưởng **Oracle Bayes** biết trước phân phối thực cũng chỉ đạt độ chính xác tối đa **$85.66\%$** trên nhóm trùng lặp này. Đây là **sai số bất khả kháng (*Irreducible Error*)** xuất phát từ các biến ẩn không được đo đạc (vi địa chất cục bộ, chất lượng thi công thực tế, hướng truyền sóng địa chấn) — lời giải thích chặt chẽ vì sao không một mô hình hợp lệ nào có thể chạm mức $95\text{--}100\%$ mà không bị overfitting/data leakage.


---

## Chương 2. Chiến lược Validation, Tiền xử lý & Kỹ thuật Đặc trưng (Feature Engineering)

**Notebook thực nghiệm:** [`notebooks/02_validation_and_fe.ipynb`](../notebooks/02_validation_and_fe.ipynb) | **Module nguồn:** [`src/features.py`](../src/features.py), [`src/metrics.py`](../src/metrics.py)

### 2.1 Chiến lược Validation & Cơ chế Chống Data Leakage

Dựa trên bằng chứng phân phối IID giữa Train và Test từ Chương 1 (`max geo_level_1 diff = 0.28%`), toàn bộ các thực nghiệm mô hình sử dụng chung một bộ **5-Fold Stratified Cross-Validation** (`shuffle=True, random_state=42`). Mọi bước biến đổi phụ thuộc thống kê tập huấn luyện (Spatial Context Aggregations, Imputation, Scaling, Target Encoding) đều được đóng gói tuân thủ nghiêm ngặt quy tắc `fit` trên *train fold* và `transform` trên *validation fold*.

#### Thí nghiệm đối chứng Data Leakage trên `geo_level_3_id`
Để kiểm chứng hậu quả toán học của Data Leakage khi mã hóa đặc trưng high-cardinality ($K = 11{,}595$), ta tách độc lập **80% Dev / 20% Hidden Test** và so sánh 4 chiến lược mã hóa trên cùng cấu hình LightGBM:

![Data Leakage vs Out-of-Fold Hierarchical Target Encoding](../figures/02_fe/01_leakage_vs_oof_trap.png)

| Chiến lược mã hóa địa lý | CV Micro-F1 (Dev) | Hidden-Test Micro-F1 | Gap (CV − Test) | Hidden-Test Log-Loss | Small/Unseen `geo3` Log-Loss ($n \le 10$) |
|---|---:|---:|---:|---:|---:|
| A. Raw Geo IDs (Không TE) | 0.7303 | 0.7350 | −0.0047 | 0.5961 | 0.6318 |
| **B. Naive Full-Train TE (BỊ LEAKAGE!)** | **0.7620** | **0.7473** | **+0.0148** | **0.6901** | **1.2928 (> $\ln 3$!)** |
| C. OOF TE (Không làm mịn, $m=0$) | 0.7433 | 0.7505 | −0.0072 | 0.5562 | 0.5800 |
| **D. OOF Hierarchical EB ($m_3=30$)** | **0.7440** | **0.7509** | **−0.0069** | **0.5561** | **0.5854** |

- **Giải phẫu Under the hood:**
  - Với mô hình sạch (A, C, D), điểm Hidden Test nhỉnh hơn CV (~`+0.005..0.007`) là hiện tượng bình thường do Hidden Test hưởng lợi từ tổ hợp trung bình xác suất của 3 fold (*ensemble variance reduction*).
  - Trái lại, ở **B (Naive Full-Train TE)**, việc tính trung bình nhãn trên toàn tập Dev trước khi chia fold làm rò rỉ trực tiếp nhãn $y_i$ của chính mẫu validation vào đặc trưng `te_geo3_p*` (đặc biệt nghiêm trọng ở $41.4\%$ cụm `geo_3` có $\le 10$ mẫu). CV bị thổi phồng ảo lên **0.7620** (`Log-Loss = 0.5138`), nhưng cây quyết định trở nên **"nghiện" đặc trưng rò rỉ** và dự báo xác suất tự tin thái quá ($\hat{p} \to 0$ hoặc $1$). Khi ra Hidden Test thực chiến, Micro-F1 rơi xuống **0.7473** (thua OOF sạch `0.7509`), Log-Loss toàn cục tăng vọt lên **0.6901**, và riêng trên lát cắt vùng nhỏ `geo_3 <= 10` ($n = 6{,}630$), **Log-Loss nổ tung lên `1.2928` — tệ hơn cả một bộ đoán ngẫu nhiên đồng đều ($\ln 3 = 1.0986$)**!
  - **Cơ chế Nested Inner Out-of-Fold + Hierarchical Empirical Bayes Smoothing:** Bên trong mỗi outer train fold, ta chia tiếp 5 inner folds để tạo đặc trưng OOF sạch cho train fold, đồng thời áp dụng co ước lượng Bayes phân cấp theo đúng cây hành chính đã chứng minh ở Chương 1 (`geo_3 → geo_2 → geo_1 → global`):
    $$\hat{p}^{(1)}_{g_1,c} = \frac{S_{g_1,c} + m_1 p^{\text{global}}_c}{n_{g_1} + m_1}, \qquad \hat{p}^{(2)}_{g_2,c} = \frac{S_{g_2,c} + m_2 \hat{p}^{(1)}_{\text{parent}(g_2),c}}{n_{g_2} + m_2}, \qquad \hat{p}^{(3)}_{g_3,c} = \frac{S_{g_3,c} + m_3 \hat{p}^{(2)}_{\text{parent}(g_3),c}}{n_{g_3} + m_3}$$
    Cơ chế này xử lý mượt 266 mã `geo_level_3_id` unseen ở tập Test bằng cách tự động lùi về xác suất của xã/phường cha `geo_level_2_id` thay vì tụt về trung bình toàn quốc.

![Đánh đổi Bias-Variance theo siêu tham số làm mịn m3](../figures/02_fe/02_smoothing_bias_variance.png)

- **Chốt siêu tham số làm mịn $m_3 = 30$:** Quét $m_3 \in \{0, 2, 5, 15, 30, 60, 150\}$ tạo ra đường cong đánh đổi Bias–Variance rõ rệt: tại $m_3 = 30$ (xấp xỉ $2\times$ trung vị cỡ mẫu $n=14$ của `geo_level_3`), Hidden-Test Micro-F1 đạt đỉnh **0.7509** và Log-Loss chạm đáy **0.5561**; khi tăng tới $m_3 = 150$, High Bias xóa nhòa dị biệt địa phương làm Micro-F1 tụt về `0.7493` và Log-Loss tăng lên `0.5582`.

---

### 2.2 Giải phẫu Tiền xử lý `age = 995`: Slice Evaluation trên Linear vs Tree

![Tác động của age = 995 trên Logistic Regression và Slice Evaluation](../figures/02_fe/03_age_995_linear_vs_tree.png)

Đánh giá đồng thời toàn cục (**Global**) và trên lát cắt riêng nhóm `age == 995` (**Slice Evaluation**, $n = 280$ trong tập validation) vạch trần sự khác biệt sâu sắc giữa họ tuyến tính và họ cây:
- **Trên Logistic Regression (nhạy với Scale & Leverage):**
  - **Raw (`age = 995` nguyên bản):** Điểm đòn bẩy cực đoan $z_{995} = +13.17$ kết hợp với tỷ lệ Grade 1 cao (13.6% — ngược chiều với nhà già) ép thuật toán cực tiểu hóa Cross-Entropy phải **bóp nghẹt trọng số $w_{\text{age, G1}}$ xuống chỉ còn `-0.018`** (nhỏ hơn **$22.8\times$** giá trị thực!). Hậu quả: mô hình trở nên gần như "mù" với đặc trưng tuổi trên $99.5\%$ nhà bình thường (`Global Micro-F1 = 0.6742`).
  - **Naive `clip(upper=200)`:** Phục hồi một phần trọng số (`-0.242`), nhưng vì ép sai nhóm Unknown thành nhà 200 tuổi ($z = +7.56$), logit của Grade 1 bị trừ thêm $-0.242 \times 7.56 = -1.83$, khiến **tỷ lệ dự đoán Grade 1 trên lát cắt `age == 995` sập về đúng `0.0%` (`Slice F1_G1 = 0.000`, `Slice Log-Loss = 0.989`)**!
  - **`is_age_995` + `NaN`/Impute:** Triệt tiêu hoàn toàn đòn bẩy ($z_{995} = 0.0$), khôi phục trọn vẹn trọng số thật **$w_{\text{age, G1}} = -0.401$**, thắng tuyệt đối ở cả toàn cục (`Global F1 = 0.6767`) lẫn lát cắt `age == 995` (**`Slice Macro-F1: 0.426 → 0.555`**, **`Slice F1_G1: 0.000 → 0.369`**, **`Slice Log-Loss: 0.989 → 0.742`**).
- **Trên LightGBM (họ cây):** Do tính bất biến với biến đổi đơn điệu và khả năng cô lập riêng `age > 200` bằng 1 nhát cắt, chênh lệch trên GBDT nhỏ hơn nhiều, nhưng `indicator_nan` vẫn đạt Global Micro-F1 cao nhất (`0.7362` vs `0.7354` raw vs `0.7348` clip). Ta thống nhất chuẩn `is_age_995` + `NaN` xuyên suốt pipeline.

---

### 2.3 Ablation Study 5-Fold CV & Giải phẫu Hiện tượng Feature Synergy / Split Budget

Ta đo đóng góp thực tế của từng nhóm đặc trưng trên cùng **5-Fold Stratified CV ($N = 260{,}601$)** với cấu hình LightGBM cố định (`350 cây, num_leaves=63, lr=0.08`):

![Ablation Study 5-Fold CV và Giải phẫu Split Budget](../figures/02_fe/04_ablation_and_synergy.png)

| Bước Ablation | Số cột | Micro-F1 | Macro-F1 | QWK | F1 (G1) | Log-Loss | Ghi chú Under the hood |
|---|---:|---:|---:|---:|---:|---:|---|
| S0: Raw Baseline | 38 | 0.7363 | 0.6784 | 0.5946 | 0.5729 | 0.5936 | Dữ liệu gốc (bỏ `building_id`) |
| S1: + Fix `age = 995` | 39 | 0.7363 | 0.6786 | 0.5948 | 0.5733 | 0.5942 | Cây đã tự tách được `995` |
| S2: + Physics & Structural FE | 59 | 0.7343 | 0.6759 | 0.5911 | 0.5700 | 0.5976 | Giảm `-0.0020` do **Split Budget Competition** |
| **S3: + Spatial Context (*X-only*)** | **82** | **0.7488** | **0.6977** | **0.6186** | **0.6029** | **0.5671** | **Cú nhảy +1.25% Micro-F1 không cần nhãn `y`!** |
| **S4: + Hierarchical OOF TE** | **96** | **0.7513** | **0.7047** | **0.6260** | **0.6177** | **0.5569** | **Tốt nhất: +1.50% Micro-F1, +2.63% Macro-F1** |
| *Kiểm chứng S4_no_S2 (bỏ S2)* | 76 | 0.7512 | 0.7044 | 0.6255 | 0.6172 | 0.5572 | Sau Spatial+TE, S2 lại đóng góp tích cực nhẹ |
| *Kiểm chứng S4b (bỏ Raw Geo IDs)* | 93 | 0.7512 | 0.7045 | 0.6262 | 0.6172 | 0.5571 | Spatial + TE đã trích xuất gần trọn thông tin địa lý |

- **Hai bài học sâu sắc rút ra từ Ablation Study:**
  1. **Sức mạnh của Spatial Context không giám sát (*X-only*, S3):** Riêng các thống kê mật độ và đặc trưng hàng xóm theo `geo_2 / geo_3` (tỷ lệ nhà đá bùn, nhà bê tông, tuổi trung bình, độ lệch diện tích/chiều cao so với khu vực) — **hoàn toàn không đụng tới nhãn `damage_grade`** — đã đẩy Micro-F1 vọt từ `0.7363` lên **`0.7488` (+1.25 điểm %)** và QWK tăng `+2.40%`. Lý do: nó biến mã định danh số nguyên rời rạc vô nghĩa thành **tọa độ liên tục trong không gian đặc trưng địa-xã hội**, cho phép cây gom hàng trăm cụm dân cư tương đồng chỉ với một nhát cắt.
  2. **Hiệu ứng Cạnh tranh Ngân sách Chia nhánh (*Split Budget Competition*) & Cộng hưởng (*Feature Synergy*) ở S2:**
     - Trước khi có Spatial + TE (`S1 → S2`), tín hiệu địa lý mạnh nhất nằm rải rác trong 3 cột ID rời rạc đòi hỏi phần lớn ngân sách lá của 350 cây để phân tách. Việc bổ sung 20 biến vật lý/tổ hợp kết cấu tương quan chặt với biến gốc (đặc biệt là 3 biến categorical tổ hợp `found_x_roof`, `found_x_ground`, `other_x_roof`) cướp đi các nhát cắt sớm của cây, làm Log-Loss tăng `+3.42 × 10⁻³` và Micro-F1 giảm `-0.0020`.
     - Ngược lại, sau khi có Spatial + TE (`S4_no_S2 → S4`), bản đồ địa lý đã được nén siêu gọn nên ngân sách chia nhánh được giải phóng — lúc này cụm đặc trưng S2 quay ngược trở lại **cải thiện đồng thời mọi độ đo** (`Log-Loss: 0.5572 → 0.5569`, `QWK: 0.6255 → 0.6260`, `Macro-F1: 0.7044 → 0.7047`).

**Chốt Chặng 2:** Pipeline đặc trưng **S4 (96 features, leak-free)** trong [`src/features.py`](../src/features.py) được cố định làm nền tảng chung để so sánh công bằng các họ mô hình Học máy ở Chặng 3.
