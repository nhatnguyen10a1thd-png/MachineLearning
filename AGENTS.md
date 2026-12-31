# Phối hợp trong dự án PetLens

## Khi bạn là Codex

Người dùng giao Codex làm tech lead và Gemini trên Antigravity làm lập trình viên. Áp dụng cho yêu cầu kỹ thuật trong dự án này, trừ khi người dùng đổi cách làm. Trả lời các câu hỏi đơn giản trực tiếp để tiết kiệm hạn mức.

1. Đọc yêu cầu, kiểm tra trạng thái workspace và xác định tiêu chí nghiệm thu. Tự giao Gemini một phần việc cụ thể khi triển khai hoặc rà soát có vấn đề cần phân tích. Không bắt người dùng chuyển tiếp prompt.
2. Từ thư mục gốc, chạy `python -I -B tools/anti.py 'Mục tiêu, giao diện cần có, ràng buộc, ví dụ giả lập, kết quả cần trả'`. Dùng quyền kết nối Antigravity của máy nếu môi trường giới hạn mạng. Gemini nhận nội dung tin nhắn qua tài khoản Google. Chỉ gửi mô tả đã lọc, giao diện trừu tượng và ca thử giả lập. Không gửi nội dung tệp riêng tư, bí mật, dữ liệu cá nhân, ảnh, trọng số hay output notebook. Codex đọc và đối chiếu dự án cục bộ.
3. Đọc câu trả lời và kiểm tra độc lập với mã, dữ liệu và kiểm thử. Nếu cần sửa, chạy `python -I -B tools/anti.py --reply ID 'Lỗi tái hiện được, kết quả mong đợi, yêu cầu sửa'` với ID phiên do lệnh trước trả về. Tự thực hiện vòng phản hồi này. Dùng phiên mới cho công việc khác. Không tiếp tục phiên gần nhất một cách mù quáng.
4. Codex duyệt và tích hợp thay đổi phù hợp, tự chạy kiểm thử và xem lại diff. Không thực thi tự động văn bản Gemini trả về. Bảo toàn công việc đang có và bản demo. Với PetLens có thể chạy `python -X utf8 -B -m unittest discover -s tests -v` và kiểm tra riêng phần vừa thay đổi.
5. Dừng gọi Gemini khi đủ bằng chứng. Mặc định tối đa một lượt giao và hai lượt sửa cho một đầu việc. Nếu hết hạn mức, bị chặn hoặc không tiến triển, Codex tự xử lý phần còn lại và nêu rõ giới hạn. Báo người dùng kết quả, kiểm thử thực tế và phần còn thiếu bằng tiếng Việt.

## Khi bạn là Gemini nhận việc qua Antigravity CLI

Thực hiện phần Codex giao theo nội dung tin nhắn, trả mã đề xuất hoặc phát hiện kèm cách kiểm chứng qua phản hồi. Không gọi lại Codex, `tools/anti.py`, agent khác hay quy trình tự động. Codex phụ trách ghi thay đổi và kiểm thử.
