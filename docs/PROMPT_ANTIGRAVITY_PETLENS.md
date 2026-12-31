# PetLens · Hoàn thiện notebook huấn luyện và báo cáo

Hãy trực tiếp triển khai, chạy kiểm thử và bàn giao trên workspace hiện tại. Tiếp tục từ bản Antigravity đã làm. Giữ một notebook chính là `notebooks/PetLens_Training.ipynb`, độc lập với mã Python của dự án, chạy tuần tự trên Google Colab T4. Viết tiếng Việt để sinh viên có thể dùng từng cell giải thích khi bảo vệ. Ưu tiên cao nhất là EDA có lập luận và đánh giá trung thực.

## Cách làm tiết kiệm ngữ cảnh

- Kiểm tra `git status` và giữ mọi thay đổi đang có, kể cả notebook chưa được Git theo dõi. Không reset, commit, push, xóa thư mục hay ghi đè bản demo.
- Dùng Python đọc JSON notebook, lập mục lục bằng chỉ số và dòng đầu của mỗi cell. Chỉ đọc `source` cần thiết. Không in nguyên JSON, base64, ma trận đặc trưng, CSV lớn hay log từng batch. Xem trực tiếp một số ảnh và biểu đồ tiêu biểu khi cần nhận xét.
- Đọc bài mẫu `docs/Tailieu/Học tập trên lớp và BTVN/Buoi2/24110288_Buoi2.ipynb`, tham khảo phần EDA của `notebooks/archive/Buoc0_Pet37.ipynb`, đối chiếu `docs/RUBRIC_CHAM_DIEM.md` và quy trình 14 bước trong `docs/`. Tái sử dụng các cell đúng. Giữ 5 giai đoạn, 14 bước, tách các cell dài theo từng câu hỏi. Không viết thêm bản kế hoạch, không tạo nhiều notebook hay chạy nhiều agent song song.

## 1. Khóa dữ liệu trước EDA chuyên sâu

- Đọc `data/appearance/images.csv` và `attributes.csv`, ghép bằng `image_id`. Kiểm tra nguồn, đường dẫn, tệp, ID, nội dung trùng, cặp gần trùng và nhóm cùng cá thể. Không sửa CSV gốc. Dùng gói đầu vào hiện có hoặc dữ liệu cục bộ, tải Oxford khi thiếu. Bỏ cách đưa token vào URL clone. Không phụ thuộc trọng số PetLens cũ.
- Chia riêng **7.328 ảnh Oxford** thành **5.130 train, 1.099 validation, 1.099 test**. Phân tầng theo giống và tình trạng có nhãn ngoại hình, seed 42, đủ 37 giống mỗi tập. Giữ nhóm ảnh nguyên vẹn. Với dữ liệu hiện tại, giữ hai nhóm đôi trong train, sắp các ảnh đơn theo ID và dùng `train_test_split` phân tầng hai lần trong từng nhóm có hoặc thiếu nhãn. Dành 122 ảnh đã gán nhãn và 2.076 ảnh chưa gán nhãn cho phần tạm, chia đôi thành val và test. Kiểm tra 407 ảnh có nhãn chia thành 285/61/61. Nếu gặp xung đột nhóm, báo ID cụ thể và dừng trước training.
- Trong Oxford train giữ riêng 185 ảnh chưa gán nhãn ngoại hình, 5 ảnh mỗi giống, để học bộ từ chối. Còn 4.945 ảnh cho mô hình giống. Trong validation giữ riêng 213 ảnh chưa gán nhãn để hiệu chỉnh bộ từ chối, còn 886 ảnh chọn checkpoint, C và ngưỡng đặc điểm. Phân tầng, seed 42. Giữ **350 ảnh Wikimedia** riêng theo vai trò sẵn có 100 fit, 100 calibration, 150 test. Không tách một giống lạ qua nhiều vai trò.
- Lưu danh sách ID, nhóm, nguồn, tập, vai trò và seed. Kiểm tra tái lập và không giao nhau. Chỉ dùng train để phân tích sâu. Trước khi khóa cấu hình, test chỉ được kiểm tra tính toàn vẹn và số lượng, không xem ảnh mẫu, khảo sát phân bố nhãn chi tiết hay suy luận.

## 2. EDA theo cách cô dạy ở Buổi 2

Mỗi câu hỏi có một cụm cell ngắn theo đúng thứ tự **câu hỏi → phương pháp/công thức → bảng dữ liệu → biểu đồ hoặc ảnh → nhận xét định lượng → quyết định và lý do → kiểm tra sau xử lý**. Viết nhận xét ngay dưới từng hình. Với hình nhiều ô, giải thích từng ô. Không gom nhiều biểu đồ rồi viết vài dòng kết luận chung.

Mỗi nhận xét nêu số liệu, đơn vị, mẫu số, nhóm so sánh, điểm bất thường và giới hạn của kết luận. Nếu chưa đủ bằng chứng, ghi rõ cần kiểm tra thêm gì và thực hiện kiểm tra khả thi. Không suy diễn nguyên nhân từ tương quan. Tính số liệu từ lần chạy, tránh gắn cứng kết luận cũ.

1. **Hiểu dữ liệu.** Truy vết một ảnh từ CSV đến ảnh RGB, trimap và nhãn. Trình bày từ điển biến, kiểu, đơn vị, vai trò, `head`, `shape`, `info`, `describe`, `nunique`, phân vị, trung vị và độ lệch. Giải thích nguồn nhãn ngoại hình do AI gán và nhu cầu kiểm chứng.
2. **Chất lượng.** Phân biệt chưa gán nhãn, `unclear`, sai nhãn, ảnh lỗi và mặt nạ rỗng. Thống kê số mẫu dùng được theo nhiệm vụ. Hiển thị cặp ảnh–mặt nạ bất thường. Mặt nạ rỗng làm thiếu số đo diện tích, không tự động loại ảnh khỏi bài toán giống.
3. **Từng biến.** Biểu đồ cột theo loài, 37 giống, ba thuộc tính và độ phủ nhãn. Histogram, Boxplot và bảng IQR cho chiều rộng, chiều cao, tỷ lệ khung, megapixel, RGB, độ sáng, tương phản và tỷ lệ vùng thú cưng/nền/biên. Đếm riêng hai đuôi, số ảnh duy nhất bị gắn cờ, xem ảnh cực trị và ảnh điển hình trước khi quyết định. Phân biệt mất cân bằng loài với mất cân bằng giống.
4. **Hai biến.** Scatter chiều rộng–chiều cao, độ phân giải–diện tích chủ thể trên trục thường và log, độ sáng–tương phản. So sánh diện tích chủ thể theo loài, độ sáng theo mảng trắng, tỷ lệ `unclear` theo kích thước chủ thể. Vẽ bảng chéo hoặc heatmap giống × từng thuộc tính, ghi số mẫu rõ và số giống có cả hai giá trị. Dùng phát hiện này để giải thích vì sao cần so với mốc tra theo giống.
5. **Tương quan.** So sánh Pearson và Spearman bằng heatmap và bảng các cặp đáng chú ý. Giải thích quan hệ phát sinh từ công thức. Kiểm tra VIF trên biến mô tả, so sánh ba kênh màu với độ sáng thay thế. Loại mã lớp khỏi phép tính. Không dùng VIF của biến mô tả để bỏ kênh RGB của ResNet.
6. **Xử lý và kiểm tra.** Minh họa trước/sau EXIF, RGB, resize trực tiếp và padding giữ tỷ lệ 256×256 đồng bộ Flask. So sánh Min–Max, Z-score, log rồi Z-score trên biến mô tả. Tính tay chuẩn hóa ImageNet cho một pixel. Minh họa mã hóa lớp, one-hot, augmentation chỉ khi train. Kết thúc bằng bảng vấn đề, bằng chứng, quyết định, số mẫu trước/sau và cách xác minh. Chỉ dùng RGB cho mô hình ảnh. Trimap, tên file, ID và nhãn thật không được làm đặc trưng dự đoán.

## 3. Huấn luyện, chọn mô hình và chấm điểm

- Khởi tạo ResNet-50 từ ImageNet V2, chỉ học phân loại 37 giống. Tinh chỉnh layer3, layer4 và lớp phân loại bằng AdamW, 8 epoch, batch 48, chọn checkpoint có validation loss thấp nhất. Ghi seed, phiên bản, thiết bị, thời gian, loss và accuracy train/val. Vẽ và giải thích đường học. Không dùng lại `clean.pt`, đặc trưng hoặc kết quả cũ. Từ checkpoint mới trích vector 2.048 chiều và chuẩn hóa L2.
- Giữ phần tự viết Gradient Descent + L2 cho Softmax, ba Logistic ngoại hình và Logistic từ chối, so với sklearn trên cùng dữ liệu. Tính mọi thành phần loss ở cùng trạng thái trọng số. Kiểm tra tính tay, gradient có L2 và trọng số mẫu. Phân biệt kiểm tra công thức cùng W,b với so sánh hai mô hình học độc lập.
- Giữ các mốc lớp phổ biến, tra thuộc tính theo **giống dự đoán** và Max-Softmax. Dò C trong 10, 100, 1000 bằng log-loss validation. Giữ quy tắc ngưỡng đặc điểm theo Macro-F1, độ phủ tối thiểu 80% mẫu rõ nếu khả thi. Học scaler và bộ từ chối trên fit, chọn ngưỡng trên calibration ưu tiên từ chối ít nhất 90% giống lạ. Báo cả mục tiêu chấp nhận 90% ảnh quen. Giải thích lựa chọn cuối bằng kết quả validation.
- Khóa cấu hình và trọng số trước khi đánh giá test. Báo Accuracy, Precision, Recall, Macro-F1, ma trận nhầm lẫn 37×37, Top-1 trước lọc, trên ảnh được nhận và trên toàn bộ ảnh. Báo tỷ lệ từ chối/chấp nhận theo nguồn, số ảnh đúng bị loại, chất lượng từng đặc điểm trên nhãn rõ, trong cùng giống và khi hiển thị. Nêu mẫu số, phân tích ảnh sai và hạn chế mẫu nhỏ. Không chỉnh mô hình theo test. Ghi rõ đây là phép chia mới, không so điểm trực tiếp với test Oxford cũ.

## 4. Bàn giao và nghiệm thu

- Xuất gói ZIP riêng theo lần chạy chứa `models/clean.pt`, `models/appearance/heads.npz`, danh sách chia tập, lịch sử, cấu hình, bảng EDA, biểu đồ, chỉ số và dự đoán. Giữ định dạng nạp của `petlens/model.py`, `petlens/appearance.py` và `petlens/app.py`. Không ghi đè models, results, cache hoặc website hiện hành.
- Kiểm thử nạp lại **cặp mới** trong thư mục riêng. So thứ tự lớp, tất cả trọng số và ngưỡng với bản vừa huấn luyện, đặt sai số rõ ràng. Cố ý làm lệch một trọng số trong bộ nhớ và xác nhận kiểm thử thất bại. Gọi Flask test client thật cho ảnh chấp nhận, từ chối, đặc điểm chưa chắc và tệp lỗi. Chạy `python -B -m unittest discover -s tests -v`.
- Đồng bộ README và báo cáo 7 chương trong `docs/BAO_CAO.md`. Kiểm tra notebook từ kernel sạch và xem các hình có đọc được không. Không giữ output cũ dưới code mới. Nếu không truy cập được Colab GPU, hoàn thành EDA trên CPU, kiểm thử trên mẫu nhỏ tách riêng và chuẩn bị notebook chạy Run all. Ghi rõ phần chưa chạy, không bịa số liệu, không trình bày thử nghiệm nhỏ như kết quả chính thức.
- Cuối phiên trả lời ngắn bằng tiếng Việt, liệt kê file thay đổi, số mẫu từng vai trò, kiểm thử đã chạy, thiết bị thực tế, vị trí gói xuất và phần chưa xác minh. Không chép lại code hay toàn bộ báo cáo vào chat.
