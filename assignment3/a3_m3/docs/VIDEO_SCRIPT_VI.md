# Kịch bản video A3 · 11 phút

Người A và Người B là ký hiệu dùng trong bản bàn giao. Khi chuẩn bị bản nộp, nhóm tự điền danh tính và tiêu đề theo quy định trong repo riêng. Dạng tiêu đề là `<mã môn>-Semester-<học kỳ> - Group <mã nhóm> - Assignment 3`. Mỗi người có 5 phút 30 giây. Các đoạn dưới là lời dẫn và thao tác để nói tự nhiên; phần chỉ trên hình cũng nằm trong thời lượng.

## Người A · 0:00–5:30

**0:00–0:40 · Đặt câu hỏi.** Mở hình một món và che phần title. “Nếu chỉ thấy ảnh này, bạn sẽ xếp nó vào danh mục nào?” Dừng để người xem nhìn, rồi mở title. “Thêm vài chữ có thể làm đáp án rõ hơn. Nhưng nếu title chỉ là tên website, hoặc gợi nhầm món, liệu thêm text có còn giúp?” Giới thiệu đầu ra là một nhãn món, và hẹn quay lại câu hỏi khi có kết quả của từng nhánh.

**0:40–1:20 · Một mẫu nghĩa là gì.** Chỉ lần lượt vào ảnh, title tiếng Anh và nhãn gốc của cùng một trang công thức. Bộ dữ liệu nhóm dùng có 86.768 cặp thuộc 101 lớp. Giải thích một listing trên ứng dụng giao đồ ăn cũng có hai đầu vào tương tự. Khi nói về kết quả, giữ đúng phạm vi dữ liệu trang công thức. Chưa có phép đo nào ở đây cho biết mô hình chạy tốt đến đâu trên menu tiếng Việt.

**1:20–2:00 · Vì sao phải xem kỹ title.** Chỉ vào hai ví dụ từ EDA, một title có tên món và một title thiếu manh mối. Khoảng 72,08% title chứa tên lớp dưới dạng chuỗi ký tự. Một mô hình đọc title có thể đúng ngay cả khi hai ảnh rất khó phân biệt. Đọc chuỗi `#NAME?` trên slide và giải thích: trường text có dữ liệu nhưng câu chữ có thể vô ích. Đây là lý do nhóm tách subgroup, thay vì nhìn một con số tổng.

**2:00–2:45 · Hai tập test trả lời hai câu hỏi.** Bắt đầu từ official train. Nhóm giữ các ảnh trùng hoặc gần trùng trong cùng nhóm khi chia train và validation. Chỉ vào hai ảnh gần giống trong hình EDA và giải thích SHA-256 bắt bản giống hệt còn dHash đánh dấu ứng viên giống về hình ảnh. Official test có 21.683 mẫu. Khi loại các ảnh test khớp với official train, còn 18.971 mẫu. Hai bộ tiêu chí có giao nhau, nên một ảnh chỉ bị loại một lần. Khi báo cáo hai điểm này, nhóm dùng lại cùng bộ dự đoán.

**2:45–3:25 · Theo một mẫu qua pipeline.** Dùng con trỏ đi theo ảnh từ resize, center crop đến ConvNeXt. Ở nhánh còn lại, giải thích tại sao phải giải mã HTML rồi mới tokenize. Mỗi encoder cho feature 768 chiều. Nhóm lưu feature kèm thứ tự mẫu để nhiều head dùng chung. Nhấn vào khóa ghép: cùng một ID có thể gặp ở cả hai official split, nên cần cả split và ID trước khi gắn title vào ảnh.

**3:25–4:05 · Giải thích baseline bằng một quyết định.** Nếu image MLP chọn món A còn text MLP chọn món B, late average lấy trung bình hai phân bố xác suất. Concat học cách kết hợp hai vector trước khi dự đoán. Hai mô hình unimodal giúp xác định trường hợp mỗi nguồn thông tin có ích. Chỉ vào hàng tương ứng trên slide để người xem theo được vì sao nhóm cần nhiều hơn một baseline.

**4:05–4:50 · Minh họa GMU.** Chỉ vào hai vector ẩn và phép trộn. “Gate có một hệ số cho từng chiều. Con số hiển thị trong demo là trung bình các hệ số đó.” Khi train, một trong hai modality có thể được thay bằng vector học được. Xác suất là 0,15 cho từng modality và mô hình luôn còn ít nhất một đầu vào. Hai aux head buộc hai nhánh cùng nhận tín hiệu giám sát. Mời người xem lưu ý lát nữa có ablation riêng cho gate, dropout và aux loss.

**4:50–5:30 · Chuyển sang kết quả.** Trên validation curve, chỉ đúng epoch được chọn từ checkpoint. Nhắc pooling được chọn bằng trung bình ba seed, grid cho fusion chạy ở seed 42. Điền cấu hình cuối từ ⟪TBD: pooling, lr và dropout — nguồn: selection.json⟫. Kết đoạn: “Cấu hình đã khóa trước khi chấm test. Bây giờ bạn B sẽ kiểm tra xem quyết định dùng cả hai modality có thực sự giúp không.”

## Người B · 5:30–11:00

**5:30–6:20 · Trả lời câu hỏi chính bằng số.** Chỉ hai dòng chọn trên validation: ⟪TBD: best fusion và best unimodal — nguồn: evaluation_metrics.json⟫. Đọc macro-F1 của cả hai trên official test và clean test. Diễn đạt khoảng cách theo điểm phần trăm. Đưa thêm paired interval của seed 42; giải thích độ dao động qua ba seed và khoảng bootstrap đang trả lời hai câu hỏi khác nhau. Nếu fusion thua, nói thẳng nó thua ở split nào và chênh bao nhiêu. Đừng chuyển sang một metric khác để chọn lại mô hình.

**6:20–7:00 · Đọc một ablation có ý nghĩa.** Chọn hàng có khác biệt rõ nhất hoặc cho thấy khác biệt nhỏ mặc dù cấu trúc phức tạp hơn. Điền ⟪TBD: cặp cấu hình, chênh lệch và độ phân tán — nguồn: results_ablation.csv + metrics_by_seed.csv⟫. Nêu chính xác yếu tố thay đổi. Ví dụ với no-gate, mô hình cộng hai nhánh và cũng giảm số tham số. Khép phần này bằng kết quả CLS so với mean pooling trên validation.

**7:00–7:40 · Mất ảnh hay mất title.** Giữ nguyên một checkpoint và so lần lượt với paired, mất ảnh rồi mất title. Đọc ⟪TBD: hai mức giảm của GMU và concat — nguồn: metrics_by_seed.csv⟫. Luôn nói rõ modality nào bị bỏ. Nếu hai hệ thống đổi thứ hạng khi thiếu title, diễn giải theo dữ kiện này. A4 so hai hệ thống hoàn chỉnh nên chưa đủ để quy toàn bộ khác biệt cho riêng modality dropout.

**7:40–8:25 · Hai nhánh bất đồng.** Chỉ vào hàng “chỉ ảnh đúng”. Hỏi: “Khi title sai nhưng ảnh đúng, fusion giữ được bao nhiêu đáp án đúng?” Trả lời bằng ⟪TBD: số mẫu và accuracy trong nhóm — nguồn: support_conflict.csv⟫. Làm tương tự với hàng “chỉ text đúng”. Mở một ví dụ strong conflict nếu có. Hai nhánh phải chọn hai lớp khác nhau và cả hai confidence lớn hơn 0,5. Cho xem trường hợp fusion theo ảnh, theo text hoặc chọn một lớp thứ ba.

**8:25–9:05 · Một lỗi đã đọc bằng mắt.** Dùng một mẫu người trong nhóm đã review, chỉ title, ảnh, nhãn tham chiếu và dự đoán. Nói riêng điều nhìn thấy và giả thuyết giải thích. Chẳng hạn nếu ảnh có nhiều món thì có thể nói ảnh có nhiều món, còn kết luận nhãn sai cần kiểm tra thêm. Điền ⟪TBD: số lỗi được review, nhóm lỗi và tần suất — nguồn: human_error_frequency.csv⟫. Khi chưa có review, giữ phần này ở trạng thái nháp.

**9:05–9:45 · Chi phí thực tế.** Chỉ vào đồ thị F1–latency. Cache giúp giảm chi phí train các head, nhưng món mới vẫn phải qua encoder. Đọc ⟪TBD: median CPU batch 1, GPU batch 1, GPU batch 64 — nguồn: latency.csv⟫. Nói rõ đơn vị là ms cho cả batch hay cho một mẫu. Benchmark bắt đầu từ ảnh đã nằm trong bộ nhớ, không đo upload qua mạng. Nêu một đánh đổi cụ thể giữa model nhẹ hơn và model có điểm cao hơn nếu số liệu thể hiện điều đó.

**9:45–10:25 · Demo trên cùng một listing.** Chạy trước một ảnh/title, chỉ vào top-5 và gate. Bỏ title rồi chạy lại cùng ảnh. Khôi phục title, bỏ ảnh và lặp lại. Dùng đúng đầu ra thật: ⟪TBD: thay đổi top-1 và gate — nguồn: bản ghi demo từ checkpoint đã xác minh⟫. Nếu top-1 giữ nguyên, chỉ ra thứ tự hoặc xác suất có đổi hay giữ nguyên. Có thể dùng ảnh chụp từ chính lần chạy này nếu thời gian chuyển màn hình quá lâu.

**10:25–11:00 · Kết luận.** Trả lời ngắn: “Trên ⟪TBD: split — nguồn: results_main.csv⟫, dùng hai modality làm macro-F1 thay đổi ⟪TBD: số điểm — nguồn: results_main.csv⟫ so với mô hình đơn tốt nhất được chọn trên validation.” Nhắc một nhóm mẫu làm giới hạn kết luận ấy. Đề xuất một thử nghiệm kế tiếp có liên quan trực tiếp đến lỗi, ví dụ kiểm tra token-level fusion khi thông tin phân biệt chỉ xuất hiện trong vùng nhỏ của ảnh. Kết thúc trên slide kết quả, tránh thêm nhận định chưa được kiểm tra.
