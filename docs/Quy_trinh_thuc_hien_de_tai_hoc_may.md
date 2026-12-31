# QUY TRÌNH CHUẨN THỰC HIỆN MỘT ĐỀ TÀI HỌC MÁY (MACHINE LEARNING)

Sau khi nhận đề tài học máy, không nên bắt đầu ngay bằng việc lựa chọn thuật toán hoặc viết code huấn luyện mô hình. Một đề tài học máy hoàn chỉnh cần đi từ xác định bài toán, nghiên cứu lý thuyết, phân tích dữ liệu, xây dựng mô hình đến đánh giá và triển khai thực tế.

Một trong những phương pháp nền tảng được sử dụng phổ biến là **CRISP-DM (Cross-Industry Standard Process for Data Mining)**, gồm 6 giai đoạn: hiểu bài toán, hiểu dữ liệu, chuẩn bị dữ liệu, xây dựng mô hình, đánh giá và triển khai. Đây là quy trình có tính lặp, cho phép quay lại các bước trước để cải thiện kết quả [1].

Đối với đề tài học máy ở bậc đại học, có thể cụ thể hóa thành **14 bước** nhằm đảm bảo kiến thức chuyên môn và đáp ứng yêu cầu nghiên cứu, lập trình, thực nghiệm và báo cáo đồ án.

## I. Sơ đồ tổng quan quy trình

```mermaid
flowchart TD
    A["Giai đoạn 1: Xác định và nghiên cứu bài toán<br/>1. Phân tích đề tài và xác định mục tiêu<br/>2. Nghiên cứu cơ sở lý thuyết"] --> B["Giai đoạn 2: Dữ liệu<br/>3. Thu thập dữ liệu<br/>4. EDA<br/>5. Phân chia dữ liệu<br/>6. Tiền xử lý<br/>7. Kỹ thuật đặc trưng"]
    B --> C["Giai đoạn 3: Xây dựng mô hình<br/>8. Lựa chọn thuật toán và thiết kế thực nghiệm<br/>9. Cài đặt và huấn luyện<br/>10. Tối ưu siêu tham số"]
    C --> D["Giai đoạn 4: Đánh giá<br/>11. Đánh giá và so sánh<br/>12. Phân tích sai số và cải tiến"]
    D --> E["Giai đoạn 5: Hoàn thiện đề tài<br/>13. Triển khai demo<br/>14. Viết báo cáo và kết luận"]
    D -. "Cải tiến trên tập Validation" .-> B
    D -. "Điều chỉnh mô hình" .-> C
```

| Giai đoạn | Các bước |
|---|---|
| 1. Xác định và nghiên cứu | 1. Phân tích đề tài và xác định mục tiêu; 2. Nghiên cứu cơ sở lý thuyết và công trình liên quan |
| 2. Dữ liệu | 3. Thu thập; 4. EDA; 5. Phân chia; 6. Tiền xử lý; 7. Trích xuất và lựa chọn đặc trưng |
| 3. Xây dựng mô hình | 8. Lựa chọn thuật toán và thiết kế thực nghiệm; 9. Cài đặt và huấn luyện; 10. Tối ưu siêu tham số |
| 4. Đánh giá | 11. Đánh giá và so sánh; 12. Phân tích sai số và cải tiến |
| 5. Hoàn thiện | 13. Triển khai demo; 14. Viết báo cáo và kết luận |

Đây là quy trình triển khai đề xuất cho đồ án học máy, không phải một trình tự cứng nhắc bắt buộc cho mọi bài toán.

## II. Chi tiết từng bước thực hiện

### Giai đoạn 1. Xác định và nghiên cứu bài toán

#### Bước 1. Phân tích đề tài và xác định bài toán (Problem Definition)

Đọc kỹ yêu cầu của giảng viên và xác định:

- Lý do thực hiện đề tài.
- Vấn đề thực tế cần giải quyết.
- Mục tiêu nghiên cứu.
- Đối tượng và phạm vi nghiên cứu.
- Dữ liệu đầu vào (Input).
- Kết quả đầu ra (Output).
- Tiêu chí đánh giá mức độ thành công.

Tiếp theo, xác định dạng bài toán hoặc hướng tiếp cận:

| Dạng bài toán/hướng tiếp cận | Ví dụ |
|---|---|
| Classification | Phân loại cảm xúc giọng nói |
| Regression | Dự đoán giá nhà |
| Clustering | Phân nhóm khách hàng |
| Object Detection | Phát hiện đối tượng trong ảnh |
| Segmentation | Phân đoạn vùng ảnh |
| Time Series Forecasting | Dự báo doanh thu |
| Multi-task Learning | Học đồng thời nhiều nhiệm vụ |
| Multimodal Learning | Học từ nhiều loại dữ liệu đầu vào |

Multi-task và Multimodal là các hướng tổ chức học tập, có thể kết hợp với bài toán phân loại, hồi quy hoặc các nhiệm vụ khác.

Việc xác định bài toán và tiêu chí thành công cần được thực hiện trước khi huấn luyện mô hình [2].

**Kết quả cần đạt:** Phát biểu được bài toán học máy một cách rõ ràng.

#### Bước 2. Nghiên cứu cơ sở lý thuyết và công trình liên quan (Literature Review)

Tìm kiếm tài liệu từ Google Scholar, IEEE Xplore, ScienceDirect, Springer, arXiv và các giáo trình chuyên ngành.

Nội dung nghiên cứu gồm:

- Cơ sở lý thuyết của bài toán.
- Các phương pháp giải quyết hiện có.
- Các thuật toán đã được sử dụng.
- Những bộ dữ liệu liên quan.
- Ưu điểm và nhược điểm của từng phương pháp.
- Hạn chế của các nghiên cứu trước.
- Hướng tiếp cận của đề tài.

Nên lập bảng tổng hợp các nghiên cứu:

| Tác giả, năm | Dataset | Phương pháp | Kết quả | Hạn chế |
|---|---|---|---|---|
| Nghiên cứu 1 | ... | ... | ... | ... |
| Nghiên cứu 2 | ... | ... | ... | ... |

Đối với từng thuật toán dự kiến sử dụng, cần tìm hiểu:

- Nguyên lý hoạt động.
- Công thức toán học.
- Các bước thực hiện thuật toán.
- Các tham số và siêu tham số.
- Ưu, nhược điểm và điều kiện áp dụng.

**Kết quả cần đạt:** Có cơ sở khoa học để đề xuất và lựa chọn phương pháp giải quyết bài toán.

---

### Giai đoạn 2. Thu thập và xử lý dữ liệu

#### Bước 3. Thu thập dữ liệu (Data Collection)

Tìm kiếm hoặc xây dựng bộ dữ liệu phù hợp với đề tài.

Các nguồn dữ liệu phổ biến:

- Kaggle.
- UCI Machine Learning Repository.
- Hugging Face.
- Bộ dữ liệu từ các bài báo khoa học.
- Dữ liệu tự thu thập.

Cần mô tả đầy đủ:

- Nguồn gốc và quyền sử dụng dữ liệu.
- Số lượng mẫu.
- Số lượng thuộc tính.
- Kiểu và định dạng dữ liệu.
- Các đặc trưng đầu vào.
- Nhãn hoặc biến mục tiêu (nếu có).
- Ý nghĩa của từng thuộc tính.
- Phương pháp thu thập và gán nhãn.

**Kết quả cần đạt:** Bộ dữ liệu gốc (Raw Dataset) và tài liệu mô tả dữ liệu (Data Dictionary).

#### Bước 4. Khám phá và phân tích dữ liệu (EDA – Exploratory Data Analysis)

Mục đích của EDA là hiểu rõ đặc điểm dữ liệu trước khi đưa ra phương án xử lý.

##### 4.1. Khảo sát tổng quan

- Kiểm tra kích thước dữ liệu.
- Kiểm tra kiểu dữ liệu.
- Xem các mẫu dữ liệu đại diện.
- Thống kê các thuộc tính.

##### 4.2. Kiểm tra chất lượng dữ liệu

- Giá trị bị thiếu (Missing Values).
- Dữ liệu trùng lặp (Duplicates).
- Giá trị ngoại lệ (Outliers).
- Dữ liệu sai định dạng.
- Nhãn sai hoặc không nhất quán.

##### 4.3. Phân tích thống kê

- Mean, Median, Mode.
- Standard Deviation.
- Min, Max.
- Phân vị.
- Phân phối dữ liệu.
- Mức độ tương quan giữa các thuộc tính.

##### 4.4. Trực quan hóa dữ liệu

| Biểu đồ | Mục đích |
|---|---|
| Histogram | Phân tích phân phối của dữ liệu |
| Boxplot | Khảo sát độ phân tán và phát hiện các giá trị ngoại lệ tiềm năng |
| Heatmap | Trực quan hóa tương quan giữa các thuộc tính |
| Bar Chart | Phân tích số lượng mẫu theo lớp hoặc nhóm |

##### 4.5. Rút ra nhận xét

Không chỉ vẽ biểu đồ mà phải giải thích:

- Dữ liệu đang gặp vấn đề gì?
- Có mất cân bằng giữa các lớp không?
- Những thuộc tính nào có khả năng hữu ích?
- Dữ liệu có cần chuẩn hóa không?
- Cần áp dụng những phương pháp tiền xử lý nào?

Có thể kiểm tra cấu trúc và chất lượng tổng quan trên dữ liệu gốc, nhưng nên thực hiện EDA chuyên sâu phục vụ lựa chọn mô hình trên tập Train để tránh khai thác thông tin từ tập Test.

**Kết quả cần đạt:** Báo cáo EDA và đề xuất phương án tiền xử lý dữ liệu.

#### Bước 5. Phân chia dữ liệu (Data Splitting)

Chia dữ liệu thành các tập độc lập phục vụ quá trình xây dựng mô hình.

Ví dụ tỷ lệ 70:15:15:

| Tập dữ liệu | Tỷ lệ | Mục đích |
|---|---:|---|
| Training Set | 70% | Huấn luyện mô hình |
| Validation Set | 15% | Điều chỉnh và lựa chọn mô hình |
| Testing Set | 15% | Đánh giá cuối cùng trên dữ liệu chưa thấy |

Các phương pháp phân chia và kiểm định:

- Random Split: Chia ngẫu nhiên.
- Stratified Split: Duy trì tỷ lệ các lớp.
- Group Split: Chia theo nhóm, người dùng hoặc bệnh nhân.
- Time-based Split: Chia theo thứ tự thời gian.
- K-Fold Cross Validation: Kiểm định chéo trong quá trình phát triển mô hình.

Tỷ lệ 70:15:15 hoặc 80:10:10 chỉ mang tính tham khảo, tùy thuộc vào kích thước và đặc điểm dữ liệu. Có thể dùng kiểm định chéo trên tập phát triển thay cho tập Validation cố định.

**Lưu ý:** Chia dữ liệu trước khi thực hiện các phép tiền xử lý cần học tham số từ dữ liệu để tránh Data Leakage [3, 5].

**Kết quả cần đạt:** Các tập dữ liệu độc lập, có phương pháp chia và random seed được ghi lại.

#### Bước 6. Tiền xử lý dữ liệu (Data Preprocessing)

Tùy vào kết quả EDA và loại dữ liệu mà lựa chọn phương pháp phù hợp.

| Loại dữ liệu | Phương pháp tiền xử lý |
|---|---|
| Dữ liệu dạng bảng | Xử lý thiếu, mã hóa, chuẩn hóa |
| Hình ảnh | Resize, normalization, augmentation |
| Âm thanh | Resampling, padding, xử lý nhiễu |
| Văn bản | Làm sạch, tokenization, mã hóa |
| Chuỗi thời gian | Resampling, xử lý thiếu, tạo cửa sổ thời gian |

Một số kỹ thuật phổ biến:

- Missing Value Imputation.
- One-Hot Encoding.
- Standardization.
- Min-Max Normalization.
- Data Augmentation.
- Oversampling, Undersampling, SMOTE.

Nguyên tắc thực hiện:

- `fit_transform()` trên tập Train đối với các phép biến đổi cần học tham số.
- `transform()` trên tập Validation và Test.
- Chỉ tăng cường dữ liệu hoặc tái lấy mẫu phục vụ huấn luyện trên tập Train.
- Khi kiểm định chéo, thực hiện tiền xử lý riêng trong mỗi fold huấn luyện.
- Lưu lại cấu hình và bộ tiền xử lý để sử dụng khi triển khai.

**Kết quả cần đạt:** Bộ dữ liệu đã được xử lý và sẵn sàng đưa vào mô hình.

#### Bước 7. Trích xuất và lựa chọn đặc trưng (Feature Engineering)

##### Feature Extraction – Trích xuất đặc trưng

Chuyển đổi dữ liệu gốc thành các đặc trưng có ích cho mô hình.

Ví dụ:

- Âm thanh: MFCC, Mel-spectrogram, Chroma.
- Hình ảnh: HOG, LBP, CNN embeddings.
- Văn bản: TF-IDF, Word Embeddings.
- Dữ liệu dạng bảng: Tạo thuộc tính mới từ các thuộc tính hiện có.

##### Feature Selection – Lựa chọn đặc trưng

Lựa chọn các đặc trưng hữu ích, loại bỏ đặc trưng dư thừa hoặc ít liên quan.

Các phương pháp:

- Correlation Analysis.
- Chi-Square.
- Mutual Information.
- Recursive Feature Elimination (RFE).

##### Dimensionality Reduction – Giảm chiều dữ liệu

- PCA.
- LDA (Linear Discriminant Analysis).
- Autoencoder.

Không phải đề tài nào cũng cần cả ba nhóm kỹ thuật. Chẳng hạn, các mô hình Deep Learning có thể tự học đặc trưng trong quá trình huấn luyện. Chỉ học tham số của các phép lựa chọn và giảm chiều từ tập Train hoặc fold huấn luyện.

**Kết quả cần đạt:** Tập đặc trưng đầu vào phù hợp với thuật toán.

---

### Giai đoạn 3. Xây dựng và huấn luyện mô hình

#### Bước 8. Lựa chọn thuật toán và thiết kế thực nghiệm (Experimental Design)

Không nên chỉ chọn một thuật toán rồi huấn luyện. Cần lựa chọn các mô hình có cơ sở để so sánh.

| Bài toán | Thuật toán/phương pháp tham khảo |
|---|---|
| Phân loại | KNN, Naive Bayes, SVM, Decision Tree, Random Forest |
| Hồi quy | Linear Regression, Ridge, Random Forest, XGBoost |
| Phân cụm | K-Means, DBSCAN, Hierarchical Clustering |
| Hình ảnh | CNN, ResNet, Vision Transformer |
| Âm thanh | SVM, CNN, LSTM, Transformer |
| Đa phương thức | Early Fusion, Late Fusion, Feature Fusion |

Thiết lập kế hoạch thực nghiệm:

- Xây dựng mô hình cơ sở (Baseline).
- Xác định các mô hình cần so sánh.
- Thiết kế kiến trúc mô hình.
- Lựa chọn hàm mất mát (Loss Function).
- Lựa chọn thuật toán tối ưu (Optimizer), nếu phù hợp.
- Lựa chọn các chỉ số đánh giá.
- Thiết lập điều kiện thực nghiệm nhất quán.

**Kết quả cần đạt:** Sơ đồ kiến trúc mô hình và kế hoạch thực nghiệm rõ ràng.

#### Bước 9. Cài đặt và huấn luyện mô hình (Model Implementation & Training)

Đối với môn học máy có yêu cầu hiểu bản chất thuật toán, nên triển khai theo hai hướng:

**Hướng 1 – Cài đặt thuật toán thủ công (From Scratch)**

- Trình bày công thức toán học.
- Xây dựng mã giả (Pseudocode).
- Viết các hàm tính toán.
- Cài đặt phương pháp huấn luyện.
- Cài đặt phương pháp dự đoán.
- Kiểm tra thuật toán với dữ liệu đơn giản trước khi chạy trên dữ liệu chính.

**Hướng 2 – Sử dụng thư viện (Library Implementation)**

- Scikit-learn.
- TensorFlow/Keras.
- PyTorch.
- XGBoost.

Hai cách triển khai cần sử dụng điều kiện thực nghiệm phù hợp và tương đương để so sánh.

Trong quá trình huấn luyện cần lưu:

- Training Loss và Validation Loss (nếu có).
- Các chỉ số đánh giá.
- Thời gian huấn luyện.
- Cấu hình mô hình.
- Trọng số hoặc mô hình đã huấn luyện.

**Kết quả cần đạt:** Các mô hình đã được huấn luyện và có thể thực hiện dự đoán.

#### Bước 10. Tối ưu siêu tham số (Hyperparameter Tuning)

Tìm cấu hình phù hợp nhằm cải thiện khả năng tổng quát hóa của mô hình.

| Mô hình | Siêu tham số |
|---|---|
| KNN | K, Distance Metric |
| SVM | C, Gamma, Kernel |
| Decision Tree | Max Depth, Min Samples Split |
| Random Forest | N Estimators, Max Depth |
| Neural Network | Learning Rate, Batch Size, Epochs |
| CNN | Số lớp, số bộ lọc, Kernel Size, Dropout |

Các phương pháp tối ưu:

- Manual Search.
- Grid Search.
- Random Search.
- Bayesian Optimization.
- Optuna.

Quá trình lựa chọn siêu tham số phải dựa trên tập Validation hoặc Cross Validation trên tập phát triển, không sử dụng tập Test để tối ưu [4, 5].

**Kết quả cần đạt:** Bộ siêu tham số được lựa chọn và mô hình ứng viên tốt nhất.

---

### Giai đoạn 4. Đánh giá và cải tiến mô hình

#### Bước 11. Đánh giá và so sánh mô hình (Model Evaluation)

Lựa chọn các chỉ số đánh giá phù hợp với từng bài toán.

| Bài toán | Chỉ số đánh giá |
|---|---|
| Classification | Accuracy, Precision, Recall, F1-score, ROC-AUC |
| Regression | MAE, MSE, RMSE, R² |
| Clustering | Silhouette Score, Davies-Bouldin Index |
| Object Detection | IoU, mAP |
| Segmentation | Dice Score, IoU |
| Multi-task Learning | Chỉ số riêng cho từng nhiệm vụ |

Đối với bài toán phân loại, nên trình bày thêm Confusion Matrix. Ví dụ cho bài toán phân loại nhị phân:

| Nhãn thực tế / Nhãn dự đoán | Âm tính | Dương tính |
|---|---|---|
| Âm tính | TN – Đúng âm | FP – Sai dương |
| Dương tính | FN – Sai âm | TP – Đúng dương |

Confusion Matrix dùng để phân tích chi tiết những trường hợp mô hình dự đoán đúng và sai.

Ngoài ra, cần lập bảng so sánh tổng hợp kết quả.

**Ví dụ minh họa (số liệu giả định, không phải kết quả thực nghiệm):**

| Mô hình | Accuracy | F1-score | Thời gian Train |
|---|---:|---:|---:|
| KNN Scratch | 85% | 0,84 | 1,2s |
| KNN Library | 85% | 0,84 | 0,8s |
| SVM | 89% | 0,88 | 4,5s |
| Random Forest | 92% | 0,91 | 3,8s |

```text
Accuracy (minh họa)
KNN Scratch    85% | █████████████████
KNN Library    85% | █████████████████
SVM            89% | ██████████████████
Random Forest  92% | ██████████████████
```

Không chỉ so sánh độ chính xác mà còn cần xem xét tốc độ, độ phức tạp, khả năng giải thích và khả năng tổng quát hóa.

Việc lựa chọn mô hình nên được thực hiện trên Validation/Cross Validation. Tập Test được giữ độc lập để báo cáo hiệu năng cuối cùng sau khi hoàn tất lựa chọn và cải tiến.

**Kết quả cần đạt:** Bảng so sánh, biểu đồ đánh giá, kết quả và nhận xét về hiệu năng của các mô hình.

#### Bước 12. Phân tích sai số và cải tiến mô hình (Error Analysis & Improvement)

Phân tích nguyên nhân dẫn đến kết quả dự đoán sai:

- Dữ liệu chưa đủ hoặc chất lượng thấp.
- Mất cân bằng dữ liệu.
- Đặc trưng chưa phù hợp.
- Mô hình quá đơn giản.
- Mô hình quá phức tạp.
- Siêu tham số chưa tối ưu.

Đặc biệt, cần kiểm tra Underfitting và Overfitting:

| Hiện tượng | Dấu hiệu thường gặp |
|---|---|
| Underfitting | Cả Training Loss và Validation Loss đều cao |
| Overfitting | Training Loss giảm nhưng Validation Loss tăng hoặc không cải thiện |
| Good Fit | Training Loss và Validation Loss cùng giảm, chênh lệch hợp lý và kết quả ổn định |

Các phương pháp cải tiến:

- Điều chỉnh dữ liệu và đặc trưng.
- Tăng cường dữ liệu.
- Regularization.
- Dropout.
- Early Stopping.
- Điều chỉnh kiến trúc mô hình.
- Transfer Learning.
- Ensemble Learning.

Đối với đề tài nghiên cứu nâng cao, có thể bổ sung:

- **Ablation Study:** Loại bỏ từng thành phần để xác định mức độ đóng góp.
- **Robustness Testing:** Kiểm tra khả năng hoạt động khi dữ liệu thay đổi hoặc có nhiễu.
- **Explainable AI (XAI):** Giải thích kết quả dự đoán bằng SHAP, LIME, Grad-CAM.
- **Statistical Analysis:** Đánh giá độ ổn định qua nhiều lần thực nghiệm, độ lệch chuẩn và khoảng tin cậy khi phù hợp.

Phân tích sai số để cải tiến nên thực hiện trên tập Validation, tránh liên tục xem kết quả Test rồi điều chỉnh mô hình. Nếu thay đổi mô hình sau khi dùng Test, cần một tập đánh giá độc lập mới để ước lượng hiệu năng không thiên lệch.

**Kết quả cần đạt:** Mô hình cuối cùng và lập luận giải thích vì sao lựa chọn mô hình đó.

---

### Giai đoạn 5. Triển khai và hoàn thiện đề tài

#### Bước 13. Triển khai mô hình (Model Deployment)

Lưu mô hình bằng định dạng phù hợp:

- `.pkl` hoặc `.joblib`.
- `.pt` hoặc `.pth`.
- `.keras`.
- `.onnx`.

Xây dựng giao diện demo bằng Gradio, Streamlit, Flask hoặc FastAPI.

```mermaid
flowchart TD
    A[Dữ liệu người dùng nhập vào] --> B[Pipeline tiền xử lý dữ liệu]
    B --> C[Mô hình đã huấn luyện]
    C --> D[Kết quả dự đoán]
    D --> E[Hiển thị kết quả trên giao diện]
```

Cần đảm bảo dữ liệu người dùng được xử lý đúng như dữ liệu đã sử dụng để huấn luyện mô hình. Với hệ thống triển khai thực tế, cần bổ sung giám sát hiệu năng, thay đổi phân phối dữ liệu và kế hoạch bảo trì.

**Kết quả cần đạt:** Ứng dụng demo có thể tiếp nhận dữ liệu mới và trả về kết quả dự đoán.

#### Bước 14. Viết báo cáo và kết luận

Cấu trúc báo cáo đồ án học máy nên gồm:

| Chương | Nội dung |
|---|---|
| Chương 1 | Tổng quan đề tài |
| Chương 2 | Cơ sở lý thuyết và các nghiên cứu liên quan |
| Chương 3 | Phân tích và tiền xử lý dữ liệu |
| Chương 4 | Phương pháp đề xuất và xây dựng mô hình |
| Chương 5 | Thực nghiệm, đánh giá và thảo luận |
| Chương 6 | Triển khai ứng dụng |
| Chương 7 | Kết luận và hướng phát triển |

Phần kết luận cần trả lời:

- Đề tài đã giải quyết được vấn đề gì?
- Kết quả đạt được có đáp ứng mục tiêu ban đầu không?
- Tại sao lựa chọn mô hình cuối cùng?
- Đề tài còn tồn tại những hạn chế nào?
- Có thể cải tiến theo hướng nào trong tương lai?

**Kết quả cần đạt:** Báo cáo hoàn chỉnh, có minh chứng và cấu hình thực nghiệm có thể tái lập.

---

## III. Cấu trúc project học máy trên Google Colab

Nếu thực hiện đồ án bằng Google Colab, có thể chia thành các notebook như sau để dễ quản lý, kiểm tra và báo cáo:

```text
Machine_Learning_Project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Baseline_Model.ipynb
│   ├── 05_Model_From_Scratch.ipynb
│   ├── 06_Model_With_Library.ipynb
│   ├── 07_Hyperparameter_Tuning.ipynb
│   ├── 08_Model_Evaluation.ipynb
│   └── 09_Deployment_Demo.ipynb
│
├── models/
├── results/
├── figures/
├── reports/
├── requirements.txt
└── README.md
```

Cần ghi lại random seed, phiên bản thư viện, cách phân chia dữ liệu và cấu hình huấn luyện để đảm bảo khả năng tái lập kết quả.

Có thể gộp các notebook liên quan với nhau nếu đề tài không quá lớn.

## IV. Áp dụng vào đề tài Multi-task và Multimodal ViXRay

Với đề tài sử dụng ảnh X-quang, tuổi, giới tính và thực hiện đồng thời hai nhiệm vụ, có thể thiết kế thực nghiệm như sau:

| Thực nghiệm | Đầu vào | Đầu ra |
|---|---|---|
| Single-task, Unimodal | Ảnh X-quang | Một nhiệm vụ |
| Single-task, Multimodal | Ảnh, tuổi, giới tính | Một nhiệm vụ |
| Multi-task, Unimodal | Ảnh X-quang | Hai nhiệm vụ |
| Multi-task, Multimodal | Ảnh, tuổi, giới tính | Hai nhiệm vụ |

Với các cấu hình single-task, huấn luyện mô hình riêng cho từng nhiệm vụ. Cách thiết kế này giúp xác định riêng hiệu quả của việc học đa nhiệm và kết hợp đa phương thức, thay vì chỉ so sánh hai mô hình có nhiều yếu tố khác biệt cùng lúc.

Ngoài ra, cần chia dữ liệu theo bệnh nhân nếu có nhiều ảnh của cùng một bệnh nhân, đánh giá riêng từng nhiệm vụ và xác định rõ ứng dụng chỉ là demo nghiên cứu, chưa phải công cụ chẩn đoán đã được kiểm chứng lâm sàng.

## V. Checklist kiểm tra một đề tài học máy hoàn chỉnh

### Nghiên cứu

- [ ] Xác định bài toán, mục tiêu và phạm vi.
- [ ] Nghiên cứu cơ sở lý thuyết.
- [ ] Khảo sát các công trình liên quan.

### Dữ liệu

- [ ] Thu thập và mô tả dữ liệu.
- [ ] EDA và rút ra nhận xét.
- [ ] Phân chia dữ liệu, tránh Data Leakage.
- [ ] Tiền xử lý dữ liệu.
- [ ] Trích xuất hoặc lựa chọn đặc trưng nếu cần.

### Mô hình

- [ ] Thiết kế thực nghiệm và xây dựng Baseline.
- [ ] Cài đặt và huấn luyện mô hình.
- [ ] Tối ưu siêu tham số.
- [ ] Đánh giá và so sánh mô hình.
- [ ] Phân tích sai số và lựa chọn mô hình cuối cùng.
- [ ] Giữ tập Test độc lập để đánh giá cuối cùng.

### Hoàn thiện

- [ ] Lưu mô hình và cấu hình thực nghiệm.
- [ ] Xây dựng demo nếu đề tài yêu cầu.
- [ ] Viết báo cáo và kết luận.

## VI. Tài liệu chính thống tham khảo

1. [IBM – CRISP-DM Methodology](https://www.ibm.com/docs/sr/spss-modeler/saas?topic=dm-crisp-help-overview).
2. [Google – Introduction to Machine Learning Problem Framing](https://developers.google.com/machine-learning/problem-framing).
3. [Scikit-learn – Common Pitfalls and Recommended Practices](https://scikit-learn.org/stable/common_pitfalls.html).
4. [Scikit-learn – Model Selection and Evaluation](https://scikit-learn.org/stable/model_selection.html).
5. [Scikit-learn – Cross Validation](https://scikit-learn.org/stable/modules/cross_validation.html).

**Tóm lại:** Quy trình 14 bước trên là sự cụ thể hóa CRISP-DM theo hướng thực hiện đồ án đại học. Các nội dung như code tay thuật toán, xây dựng giao diện demo, Ablation Study hay Explainable AI có thể được điều chỉnh tùy theo yêu cầu của giảng viên và mức độ nghiên cứu của đề tài.
