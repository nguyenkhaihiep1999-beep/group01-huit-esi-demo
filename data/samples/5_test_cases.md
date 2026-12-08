# 5 ca đối chiếu mô hình FedMML (Tập test lịch sử `run=fd81afda6ebcb7ea` · tương thích Demo v2.5.0)

Các ca lấy từ tập test lịch sử hiện có: một ca cho mỗi nhãn ESI 1–5. Chọn `encounter_id` đầu tiên có tuổi 18–100, đủ dấu hiệu sinh tồn và `systolic_bp > diastolic_bp`, trước khi đối chiếu dự đoán. Không chọn riêng những ca dự đoán đúng.

Dùng để kiểm tra thao tác và đối chiếu đầu vào/đầu ra. Năm ca này không đủ để kiểm định chất lượng mô hình; tập test lịch sử của dự án cũng đã được sử dụng trong quá trình phát triển (`historical_test_exposure = True`).

## Lưu ý cách thử trên Demo v2.5.0 (`run_id = e43cedaa8d6009c4`)

1. Trong Demo v2.5.0 (Streamlit `demo/app.py` và Web React), mục **Nhập thủ công** khóa nhập 11 trường xét nghiệm tùy ý vì dữ liệu nguồn không xác nhận đơn vị; khi nhập thủ công từ bảng bên dưới, chỉ nhập thông tin tiếp nhận và dấu hiệu sinh tồn rồi chọn **`Ordinal Cascade T0 · Tiếp nhận (Không xét nghiệm)`** (`ordinal_cascade_t0`) hoặc so sánh thêm với 7 mô hình còn lại.
2. Để đối chiếu đầy đủ cả 11 xét nghiệm với 8 mô hình đóng gói 2020–2022 (`ordinal_cascade_t1`, `cumulative_ordinal_cost`, `ordinal_cascade_t0`, `ordinal_cascade_clinical` và 4 mô hình Nominal), dùng trực tiếp tệp JSON cùng thư mục (`5_test_cases.json`) qua `demo.inference.predict_case` hoặc chế độ **Tải tệp CSV**.
3. Dự đoán tham khảo lịch sử bên dưới lấy trực tiếp từ các tệp `.npz` đã khóa SHA-256 trong `outputs/experiments/fd81afda6ebcb7ea/`.

## TEST_01 · ESI thực tế 1 → XGBoost dự đoán 1

### Thông tin tiếp nhận

- Tuổi: **66**
- Giới tính: **Nam**
- Cơ sở: **1**
- Quốc gia: **Denmark**
- Tiếp nhận: **2020-12-12 23:17:00**

### Dấu hiệu sinh tồn

- Huyết áp tâm thu (mmHg): **180**
- Huyết áp tâm trương (mmHg): **112**
- Nhịp tim (lần/phút): **50**
- Nhịp thở (lần/phút): **15**
- Nhiệt độ (°C): **39.3**
- SpO₂ (%): **84**
- Điểm đau (0–10): **9**

### Xét nghiệm (lưu đối chiếu từ tập test; khóa nhập thủ công trên UI Demo 2.2)

- WBC: **11.2**
- Hemoglobin: **9.9**
- Tiểu cầu: **176**
- Natri: **147.1**
- Kali: **2.89**
- Creatinine: **1**
- Glucose: **184**
- Troponin: **0**
- BNP: **448**
- Lactate: **4.32**
- INR: **1.94**

### Đối chiếu dự đoán đã lưu (`run=fd81afda6ebcb7ea`, đủ xét nghiệm)

- XGBoost · OOF anti-overfit: **ESI 1**
- Soft Voting · RF + XGBoost: **ESI 1**
- Random Forest · OOF anti-overfit: **ESI 1**
- Logistic Regression · OOF anti-overfit: **ESI 1**

## TEST_02 · ESI thực tế 2 → XGBoost dự đoán 2

### Thông tin tiếp nhận

- Tuổi: **71**
- Giới tính: **Nam**
- Cơ sở: **1**
- Quốc gia: **Denmark**
- Tiếp nhận: **2022-11-20 10:34:00**

### Dấu hiệu sinh tồn

- Huyết áp tâm thu (mmHg): **122**
- Huyết áp tâm trương (mmHg): **108**
- Nhịp tim (lần/phút): **99**
- Nhịp thở (lần/phút): **24**
- Nhiệt độ (°C): **38.1**
- SpO₂ (%): **89.1**
- Điểm đau (0–10): **8**

### Xét nghiệm (lưu đối chiếu từ tập test; khóa nhập thủ công trên UI Demo 2.2)

- WBC: **13.7**
- Hemoglobin: **10.6**
- Tiểu cầu: **159**
- Natri: **138.6**
- Kali: **4.67**
- Creatinine: **1.1**
- Glucose: **141**
- Troponin: **0**
- BNP: **211**
- Lactate: **1.58**
- INR: **1.05**

### Đối chiếu dự đoán đã lưu (`run=fd81afda6ebcb7ea`, đủ xét nghiệm)

- XGBoost · OOF anti-overfit: **ESI 2**
- Soft Voting · RF + XGBoost: **ESI 2**
- Random Forest · OOF anti-overfit: **ESI 2**
- Logistic Regression · OOF anti-overfit: **ESI 2**

## TEST_03 · ESI thực tế 3 → XGBoost dự đoán 3

### Thông tin tiếp nhận

- Tuổi: **100**
- Giới tính: **Nữ**
- Cơ sở: **1**
- Quốc gia: **Denmark**
- Tiếp nhận: **2021-08-29 01:34:00**

### Dấu hiệu sinh tồn

- Huyết áp tâm thu (mmHg): **136**
- Huyết áp tâm trương (mmHg): **81**
- Nhịp tim (lần/phút): **61**
- Nhịp thở (lần/phút): **18**
- Nhiệt độ (°C): **38**
- SpO₂ (%): **95.9**
- Điểm đau (0–10): **6**

### Xét nghiệm (lưu đối chiếu từ tập test; khóa nhập thủ công trên UI Demo 2.2)

- WBC: **6.93**
- Hemoglobin: **13.3**
- Tiểu cầu: **279**
- Natri: **143.8**
- Kali: **3.75**
- Creatinine: **1**
- Glucose: **89**
- Troponin: **0**
- BNP: **93**
- Lactate: **1.77**
- INR: **0.86**

### Đối chiếu dự đoán đã lưu (`run=fd81afda6ebcb7ea`, đủ xét nghiệm)

- XGBoost · OOF anti-overfit: **ESI 3**
- Soft Voting · RF + XGBoost: **ESI 3**
- Random Forest · OOF anti-overfit: **ESI 3**
- Logistic Regression · OOF anti-overfit: **ESI 3**

## TEST_04 · ESI thực tế 4 → XGBoost dự đoán 4

### Thông tin tiếp nhận

- Tuổi: **63**
- Giới tính: **Nam**
- Cơ sở: **1**
- Quốc gia: **Denmark**
- Tiếp nhận: **2022-06-10 16:00:00**

### Dấu hiệu sinh tồn

- Huyết áp tâm thu (mmHg): **120**
- Huyết áp tâm trương (mmHg): **71**
- Nhịp tim (lần/phút): **76**
- Nhịp thở (lần/phút): **19**
- Nhiệt độ (°C): **37.3**
- SpO₂ (%): **97.5**
- Điểm đau (0–10): **4**

### Xét nghiệm (lưu đối chiếu từ tập test; khóa nhập thủ công trên UI Demo 2.2)

- WBC: **4.82**
- Hemoglobin: **14.3**
- Tiểu cầu: **231**
- Natri: **142.2**
- Kali: **3.82**
- Creatinine: **0.93**
- Glucose: **81**
- Troponin: **0**
- BNP: **52**
- Lactate: **1.21**
- INR: **0.9**

### Đối chiếu dự đoán đã lưu (`run=fd81afda6ebcb7ea`, đủ xét nghiệm)

- XGBoost · OOF anti-overfit: **ESI 4**
- Soft Voting · RF + XGBoost: **ESI 4**
- Random Forest · OOF anti-overfit: **ESI 4**
- Logistic Regression · OOF anti-overfit: **ESI 4**

## TEST_05 · ESI thực tế 5 → XGBoost dự đoán 5

### Thông tin tiếp nhận

- Tuổi: **25**
- Giới tính: **Nữ**
- Cơ sở: **1**
- Quốc gia: **Denmark**
- Tiếp nhận: **2022-12-12 12:27:00**

### Dấu hiệu sinh tồn

- Huyết áp tâm thu (mmHg): **124**
- Huyết áp tâm trương (mmHg): **84**
- Nhịp tim (lần/phút): **84**
- Nhịp thở (lần/phút): **18**
- Nhiệt độ (°C): **37.1**
- SpO₂ (%): **98.6**
- Điểm đau (0–10): **4**

### Xét nghiệm (lưu đối chiếu từ tập test; khóa nhập thủ công trên UI Demo 2.2)

- WBC: **6.81**
- Hemoglobin: **15.5**
- Tiểu cầu: **189**
- Natri: **139.8**
- Kali: **4.1**
- Creatinine: **0.89**
- Glucose: **93**
- Troponin: **0**
- BNP: **122**
- Lactate: **1.26**
- INR: **0.89**

### Đối chiếu dự đoán đã lưu (`run=fd81afda6ebcb7ea`, đủ xét nghiệm)

- XGBoost · OOF anti-overfit: **ESI 5**
- Soft Voting · RF + XGBoost: **ESI 5**
- Random Forest · OOF anti-overfit: **ESI 4**
- Logistic Regression · OOF anti-overfit: **ESI 4**
