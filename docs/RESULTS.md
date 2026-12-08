# Tổng hợp Kết quả Thực nghiệm FedMML ESI 1–5 (`v2.5.0`)

Tài liệu này tổng hợp đầy đủ kết quả đã xác minh từ cả hai nhánh thực nghiệm:
1. **Nhánh Phân loại Có Thứ Tự, Kiểm chứng Bệnh nhân–Năm 2023 & Thực nghiệm Mở rộng (`run_id = e43cedaa8d6009c4`, `version = 2.5.0`).**
2. **Nhánh Đa lớp Độc lập (Nominal OOF CV) trên phép chia cố định lịch sử (`run_id = fd81afda6ebcb7ea`) cùng 4 nghiên cứu đối chứng sâu.**

> **Ghi chú phạm vi:** FedMML là tập dữ liệu hoàn toàn tổng hợp (87.234 lượt khám, 96 mã `patient_id` mô phỏng; SHA-256 `94b159291b158728ef789e1ec2aef6b81f1fae19b2bd4970abdc2ab897835e0e`), chưa xác nhận lâm sàng.

---

## 1. Kết quả khẳng định trên Tập năm 2023 (`patient_year_holdout_2023` · `4.729` ca · `16` ID)

Tất cả **8 mô hình** đóng gói trong `demo/artifacts/models/` đều được huấn luyện trên `data/processed_v2/train_temporal_2020_2022.csv` (`45.354` ca, 58 ID, năm 2020–2022) và thẩm định trên `val_temporal_2020_2022.csv` (`5.640` ca, 15 ID). Khoảng tin cậy 95% ước lượng bằng Patient-Cluster Bootstrap (1.000 lần trên 16 cụm bệnh nhân).

### 1.1. Nhóm mô hình thuần bảng số (0% văn bản)

| Mô hình & Vai trò thống nhất | QWK [Cluster 95% CI] | Chi phí $C_{ij}$ [95% CI] | 4-Tier F1 / Acc | 5-Tier F1 / F1_5 | Rec ESI 1 / ESI 2 | 1–2→3–5 | ECE / Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Nominal_LR` [Mốc tuyến tính] | 0,9037 [0,8944; 0,9103] | 0,2368 [0,2204; 0,2563] | 0,9548 / 95,22% | 0,7447 / 0,0000 | 90,91% / 97,13% | 26 | 0,0094 / 0,1561 |
| `Nominal_RF` [Đối chứng đa lớp] | 0,8847 [0,8772; 0,8891] | 0,3178 [0,3018; 0,3420] | 0,9627 / 95,07% | 0,7792 / 0,2320 | 100,00% / 96,25% | 33 | 0,1410 / 0,2328 |
| `Nominal_XGBoost` [Đối chứng đa lớp] | 0,8923 [0,8832; 0,8981] | 0,2802 [0,2606; 0,3079] | 0,9683 / 95,81% | 0,7862 / 0,2339 | 100,00% / 97,13% | 25 | 0,0334 / 0,2042 |
| `Nominal_SoftVoting` [Đối chứng tổ hợp] | 0,8911 [0,8805; 0,8982] | 0,2873 [0,2630; 0,3248] | 0,9677 / 95,45% | 0,7829 / 0,2099 | 100,00% / 95,92% | 37 | 0,0574 / 0,2068 |
| `Ordinal_Cascade_T0` [Không xét nghiệm] | 0,8880 [0,8782; 0,8964] | 0,3617 [0,3292; 0,3889] | 0,9484 / 93,42% | 0,7483 / 0,0506 | 100,00% / 88,41% | 105 | 0,0236 / 0,2372 |
| **`Ordinal_Cascade_T1`** [Mặc định Demo*] | **0,9046** [0,8965; 0,9120] | **0,2215** [0,2028; 0,2396] | **0,9707 / 95,83%** | 0,7711 / 0,0884 | **100,00% / 97,35%** | 24 | 0,0283 / 0,1983 |
| **`Cumulative_Ordinal_Cost`** [Chốt tối ưu chi phí**] | **0,9056** [0,8961; 0,9137] | **0,1992** [0,1771; 0,2226] | 0,9677 / 95,45% | 0,7550 / 0,0000 | **100,00% / 97,90%** | **19** | **0,0097 / 0,1482** |

- **0 ca hạ bậc ESI 1–2 xuống ESI 4–5** trên toàn bộ 8 mô hình.
- **Phân tích cận trên tách riêng (`Clinical_Cascade_Hybrid`, bổ sung `chief_complaint` chỉ tại Tầng 4):** `QWK = 0,9595`, `Cost = 0,1503`, `5-Tier Macro F1 = 0,9676`, `F1 ESI 5 = 0,9564`, `Recall ESI 1 = 100,00%`, `24` ca `1–2 → 3–5`. Kiểm định **LOCO ngoài từ vựng** rơi xuống `Accuracy = 54,25%`, `Recall ESI 5 = 0,00%` (trong khi sanity check dùng text mọi tầng = `1,0000`), khẳng định `chief_complaint` trong FedMML là ánh xạ tổng hợp 28 chuỗi rời rạc theo nhãn.

---

## 2. Kết quả thực nghiệm mở rộng (`outputs/v3_ordinal/summary_v3.json`)

- **Nested 3×3 StratifiedGroupKFold CV (`61.049` ca, `58` ID):**
  - `XGBoost_Balanced_OOF`: `Macro F1 = 0,7723 ± 0,0024` (khớp sát `0,7686` trên Validation gốc → không có độ lệch lạc quan đáng kể).
  - `XGBoost_Unweighted_Argmax`: `QWK = 0,9036 ± 0,0022`, `Cost = 0,2399 ± 0,0112`.
  - `LogisticRegression_OOF`: `Macro F1 = 0,7479 ± 0,0119`, `QWK = 0,8956 ± 0,0093`.
- **Full Factorial T1 (cùng `CANONICAL_XGB_PARAMS`: `max_depth=4`, `n_estimators=220`) & 5 Baseline đơn giản (Tập 2023):**
  - Mốc chuẩn `Nominal_XGB_Base_Argmax`: `QWK = 0,9070`, `Cost = 0,2157`, `4-Tier F1 = 0,9667`, `Rec ESI 1 = 98,2%`, `29` ca hạ bậc nặng.
  - `FrankHall_PAVA_Enr_Cost` ($\gamma = 1,0$): `QWK = 0,9056` ($\Delta = -0,0014$, $p_H = 0,936$), `Cost = 0,1992` ($\Delta = -0,0165$, $p_H = 0,070$), `19` ca hạ bậc nặng.
  - 5 Baseline đơn giản: Pain-only (`QWK=0,7741`, `Rec1=63,6%`, `345` sót), NEWS2-only (`0,6545`, `45,5%`, `245` sót), Pain+NEWS2 (`0,8487`, `72,7%`, `129` sót), DecisionTree d=3/4 (`0,8171/0,8306`, `Rec1=63,6%/78,2%`), Cumulative Logit PAVA (`QWK=0,9037`, `4-Tier F1=0,9545`, `Rec1=90,9%` → cây tăng cường khép khoảng hở an toàn ESI 1 lên `98,2%–100,0%`).
- **Độ nhạy chi phí (3 ma trận mẫu + 100 ma trận ngẫu nhiên đơn điệu):**
  - `FrankHall_PAVA` vượt `Nominal_XGB_Base_Argmax` **100/100** với dự đoán cố định (`0,00149 ± 0,00046` vs `0,00190 ± 0,00050`), và xếp **hạng 1 trên 97/100** ma trận khi tái tối ưu Bayes (`0,00119 ± 0,00053`).
- **Tương quan Spearman, VIF, Giảm chiều PCA/LDA, Phân cụm K-Means & Hiệu chỉnh xác suất:**
  - Spearman mạnh nhất với ESI: `pain_score` ($\rho = -0,8794$), `danger_vital_count` ($-0,6845$), `spo2` ($+0,6745$), `heart_rate` ($-0,6245$).
  - Đa cộng tuyến huyết động cao: `MAP` (`VIF = 5.295,19`), `DBP` (`5.030,06`), `pulse_pressure` (`2.155,56`), `SBP` (`1.614,26`).
  - PCA 26 chiều (95,43% phương sai) & LDA 4 chiều (84,67% / 11,02% / 4,28% / 0,02%) đều làm giảm Recall ESI 1 của XGBoost (`98,18% → 92,73%` ở PCA và `76,36%` ở LDA) → giữ đủ 46 đặc trưng gốc. Khoảng cách tâm 4D LDA sụp từ `5,8046` (1–2) → `4,1402` (2–3) → `2,9345` (3–4) xuống `0,1153` (4–5).
  - K-Means trên PCA 26 chiều cho riêng nhóm ESI 4–5 (`n = 1.506`, `k = 2`): `Silhouette = 0,5601`, nhưng **`ARI = 0,0056`**, **`NMI = 0,0002`** → không tồn tại 2 cụm tự nhiên ESI 4 vs 5 trên không gian bảng số.
  - Hiệu chỉnh Isotonic OOF: giảm ECE của Frank–Hall từ `0,0097 → 0,0079` (`Cost = 0,2003`, `QWK = 0,9058`, ghép cặp với bản gốc $\gamma=1,0$ cho `p = 0,678` — không khác biệt có ý nghĩa vì bản Frank–Hall PAVA vốn đã rất sát hiệu chỉnh).
- **Kiểm định ESI 4 vs 5 (Train 2020–2022, `n = 14.565` ca ESI 4–5 trên 53 ID):**
  - KS hai mẫu 12 biến số: mọi $|d| \le 0,0256$, toàn bộ `p_Holm = 1,0000`.
  - Đa biến 5-fold StratifiedGroupKFold (46 đặc trưng): `LR AUC = 0,5143` (hoán vị cụm 200 lần `p = 0,0149`), `XGB AUC = 0,5198`.

---

## 3. Kết quả nhánh đa lớp lịch sử (`run_id = fd81afda6ebcb7ea` · Tập Test `13.061` ca, `23` ID)

| Thuật toán | Val Macro F1 | Test Macro F1 | Test Macro Recall | Test ROC-AUC OvR | Test Accuracy | Recall ESI 1 | Recall ESI 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LogisticRegression` | 0,7407 | 0,7466 | 0,7534 | **0,9618** | **0,9024** | 90,74% | **96,68%** |
| `RandomForest` | 0,7641 | 0,7700 | 0,7687 | 0,9608 | 0,8522 | **99,38%** | 96,60% |
| `XGBoost` (Chốt Val) | **0,7686** | 0,7711 | 0,7673 | 0,9602 | 0,8579 | **99,38%** | 95,72% |
| `SoftVoting` | 0,7684 | **0,7742** | **0,7707** | 0,9606 | 0,8666 | **99,38%** | 96,08% |

- **Đối chứng cân bằng lớp OOF (`study = ceca64f75da026d8`):** Không phương án nào vượt baseline trên Validation → giữ `XGBoost / baseline`. Chi tiết: [BALANCING_RESULTS.md](BALANCING_RESULTS.md).
- **Chuyên biệt nhị phân ESI 4–5 (`study = 2b141a247c81f58d`):** 4 bộ phân loại nhị phân đều chỉ đạt `Binary ROC-AUC = 0,501–0,518`.
- **Ổn định 10-Split GroupShuffleSplit (`study = ce0302bc4a643c2f`):** `SoftVoting` `0,7722 ± 0,0021` (thắng 5/10), `XGBoost` `0,7709 ± 0,0035`.
- **Ablation Không xét nghiệm (`study = 6bd3b9114c4adb75`):** Trên `11.982` ca Validation hợp lệ (loại `1.142` ca thiếu sinh hiệu/bất nhất huyết áp trong `13.124` ca gốc), giảm lỗi hạ bậc nặng `1–2 → 3–5` từ `141 → 115` ca.
