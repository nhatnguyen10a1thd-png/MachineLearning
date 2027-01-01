# PetLens V3 · Kiểm tra trước khi bảo vệ

Mốc đối chiếu là [c91e31](../runs/gpu_v3_20261231_171536_c91e31/lock.json). Các bảng mới nằm riêng trong [runs/review_v3](../runs/review_v3). Không thay trọng số hay ngưỡng dựa trên kết quả test.

| Vấn đề | Cách xử lý | Bằng chứng và giới hạn |
| --- | --- | --- |
| 407 ảnh gán nhãn bằng AI | Ẩn gợi ý, tên giống và mã ảnh trên giao diện mặc định. Lưu lịch sử mở gợi ý và báo cáo riêng các lượt mù. | [Đã duyệt 407/407](../runs/attribute_audit/human_audit_report.md), trong đó 399 lượt mù và 8 lượt có gợi ý. |
| Thiếu kết quả seed 42 | Khôi phục từ chỉ số Oxford trước lọc và dừng nếu thiếu, trùng hoặc sai miền giá trị. | [Bảng đủ ba seed](../runs/review_v3/multiseed_resnet.csv) giữ nguyên hai seed còn lại. |
| ZIP khác mã nguồn | Khóa SHA-256 nguồn và đầu vào. Kiểm tra ZIP cục bộ, định nghĩa kiểm tra GitHub cho bản clone thiếu dữ liệu. | [Bộ kiểm tra](../tests/test_colab_bundle.py). Chưa chạy lại trên Colab với gói mới. |
| Máy mới thiếu thư viện và trọng số | [Hướng dẫn cài cả hai nhóm thư viện](../README.md) và [tải đúng phiên bản](../tools/setup_gates.py). | Đã kiểm tra bốn tệp V3 và tệp mảng trắng V3.1 trên máy hiện có. Máy mới cần kết nối để tải thư viện và hai mô hình bổ sung. |
| Nhận ảnh nhưng đoán sai | Báo cáo riêng tỷ lệ nhận, đúng trên ảnh nhận và đúng trên tất cả ảnh quen. | [Bảng ngoài Oxford](../runs/review_v3/external_accuracy.csv). Trên hai vòng cũ, các tỷ lệ là 86,75%, 91,67% và 79,52%. |
| Điểm cao khi sai | Thử hiệu chuẩn chỉ trên validation, thêm giải thích tại màn hình dự đoán. | [Kết quả CPU](../runs/review_v3/calibration.csv). Log loss giảm nhưng ECE tăng, giữ nguyên demo. |
| Nhiều phiên bản cùng dùng test | Khóa mẫu bổ sung trước khi dự đoán và công bố giới hạn cùng nguồn. | [150 ảnh bổ sung](../runs/review_v3/extra_cats.csv) không thay thế kiểm tra mù khác nguồn. |
| Chó lai và ảnh không phải thú cưng quá ít | Báo khoảng Wilson cùng số đếm tại Mục 5.17. Thu thêm theo quy trình dưới đây. | Chưa có bằng chứng mới ngoài 9 và 13 ảnh test. |
| Mã thí nghiệm dài, dễ lẫn lượt | Tách [hiệu chuẩn](../petlens/calibration.py), [tổng hợp kết quả](../tools/report_v3.py) và [thử mẫu mới](../tools/check_extra_cats.py). Notebook tách cache theo RUN_TAG. | Các kết quả cũ được giữ lại. Git bỏ qua thư mục CPU chạy thử. |

## Kết quả duyệt nhãn

Đã đối chiếu đủ 407 mã ảnh và 1.221 giá trị, gồm 285 ảnh train, 61 validation và 61 test. [Kết quả huấn luyện lại](../runs/attribute_audit/verified_retrain_comparison.csv) cho thấy Macro-F1 mảng trắng tăng từ 73,16% lên 84,21% trên 57 ảnh test mù có nhãn rõ. Hai đặc điểm còn lại giảm. V3.1 chỉ thay nhánh mảng trắng và giữ V3 để so sánh. Xem [phân tích ở Mục 5.18](BAO_CAO.md#v31).

## Quy trình duyệt và tái lập

1. Chạy `python -X utf8 -B tools/review_attributes.py`. Mở [trang duyệt](http://127.0.0.1:5055), dùng bộ lọc **Chưa duyệt**. Ghi mã người duyệt, quan sát ảnh trước khi chọn và không suy diễn từ giống. Nếu bị che, ngược sáng hoặc không đủ rõ, dùng `unclear`.
2. Phím **1/2/3** chọn tai rủ, dựng hoặc khó rõ. **Q/W/E** chọn lông ngắn, dài hoặc khó rõ. **A/S/D** chọn không có mảng trắng, có hoặc khó rõ. Nhấn **Enter** để lưu. Nếu mở **H**, ảnh được đánh dấu có gợi ý cho lần lưu tiếp theo kể cả khi tải lại trang. Bộ lọc ảnh AI chưa rõ cũng gắn cờ khi lưu. Không dùng bộ lọc này trong đợt mù.
3. Giữ cả `data/appearance/human_audit.csv` và `human_audit.seen` trên máy duyệt. Mỗi ID có một bản ghi cuối. Công cụ đo AI so với người, không đo đồng thuận giữa nhiều người. Chạy `python -X utf8 -B tools/review_attributes.py --report`. Với một lớp duy nhất, κ không xác định dù đồng thuận 100%.
4. Sau khi rà đủ 285 ảnh train, 61 validation và 61 test, chạy `python -X utf8 -B tools/review_attributes.py --apply`. Nếu chạy sớm, các dòng `reviewed=False` vẫn dùng nhãn AI. Hai mô hình Logistic được chấm trên cùng các ảnh test có nhãn người rõ, mù. Thiếu một trong hai lớp thì để trống Macro-F1. Kết quả trong `runs/attribute_audit/verified_retrain_comparison.csv` không ghi đè mô hình sản phẩm.

Để kiểm tra mô hình có dựa quá nhiều vào giống, ưu tiên bổ sung các cặp ảnh **cùng giống nhưng khác đặc điểm** và so với dự đoán theo nhãn đa số của giống trên tập train. Theo nhãn AI gốc, chỉ có 2, 2 và 8 ảnh test cho ba đối chiếu này.

## Lượt đánh giá độc lập tiếp theo

- Mục tiêu đề xuất là 100 ảnh mỗi nhóm giống quen, giống lạ, chó lai và ảnh không có chó mèo. Với 100 ảnh độc lập, sai số xấp xỉ ở mức tin cậy 95% trong trường hợp bất lợi nhất là khoảng 10 điểm phần trăm. Đây là mục tiêu thu thập, chưa phải số liệu thực nghiệm.
- Lấy từ nguồn chưa dùng, ưu tiên ảnh điện thoại có quyền sử dụng. Xác nhận chó lai qua thông tin người nuôi hoặc nguồn có hồ sơ. Không tự gán nhãn lai theo vẻ ngoài. Nhóm không có chó mèo nên có động vật khác, thú nhồi bông, đồ vật và phong cảnh.
- Lưu ID, nguồn, quyền sử dụng, nhóm, giống nếu biết, mã cá thể và SHA-256. Tách theo cá thể và nguồn, rà ảnh gần trùng với train, validation, test và các vòng bổ sung. Không chọn ảnh theo kết quả dự đoán.
- Chốt danh sách trước suy luận, ghi mã băm bộ ảnh và trọng số. Chạy một lần, báo cả số đếm, khoảng tin cậy, tỷ lệ từ chối theo nhóm và độ chính xác toàn hệ thống trên giống quen. Nếu dùng lỗi để sửa mô hình, dành bộ ảnh khác cho lần xác nhận tiếp theo.

## Cách kiểm tra lại

Chạy từ thư mục dự án. Hai lệnh đầu sử dụng bảng và mã nguồn. Lệnh thứ ba kiểm tra cả trọng số. Hai lệnh cuối cần kho ảnh cục bộ đầy đủ.

```powershell
python -X utf8 -B -m tools.report_v3
python -X utf8 -B -m unittest discover -s tests -p test_colab_bundle.py -v
python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B -m petlens.calibration
python -X utf8 -B -m tools.check_extra_cats
```

Chạy lại `python -X utf8 -B -m tools.report_v3` sau khi có kết quả ảnh bổ sung. Để tái lập trên GPU, dùng notebook và ZIP đi kèm như [README](../README.md). Gói Colab chứa ảnh bổ sung, notebook tự tải Oxford.
