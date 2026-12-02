# Kịch bản video A3 (10–11 phút)

**Tiêu đề YouTube:** `CO3133-Semester-261 - Group G-M10 - Assignment 3` · Visibility: Public hoặc Unlisted
**Slide:** `output/presentation/G-M10_A3_Slides.pdf` (12 slide). Không đọc nguyên văn slide; nói theo ý dưới đây.

| Slide | Người nói | Thời lượng |
|---|---|---|
| 1–6 | Trần Gia Lâm | ~5 phút |
| 7–12 | Nguyễn Hữu Cầu | ~5 phút |

---

### Slide 1 – Mở đầu (Lâm, 20s)
Xin chào thầy, nhóm G-M10 gồm Trần Gia Lâm và Nguyễn Hữu Cầu. Assignment 3 của nhóm là phân loại món ăn từ **ảnh và tiêu đề** trên bộ UPMC Food-101.

### Slide 2 – Bài toán (Lâm, 40s)
- Mỗi mẫu là một trang công thức: một ảnh, một title tiếng Anh, nhãn là 1 trong 101 món.
- Bài toán giống việc phân loại listing trên ứng dụng giao đồ ăn hay sàn thương mại điện tử: có ảnh và tên sản phẩm, cần gán danh mục.
- Bốn câu hỏi: modality nào mạnh hơn, fusion có giúp không, fusion kiểu nào tốt nhất, và chuyện gì xảy ra khi thiếu một input.
- Metric chính là **macro-F1** trên 101 lớp.

### Slide 3 – Dữ liệu (Lâm, 50s)
- 86,768 cặp hợp lệ, không ảnh lỗi, không title rỗng.
- Split: train 52,068, val 13,017, chia theo nhóm ảnh trùng nên **train và val không trùng ảnh nào**; test chính thức 21,683.
- Điểm đáng chú ý: **72% title chứa sẵn tên món**, nhưng phần còn lại thường chỉ là tên blog như "Recipes" hay "Indian Recipes on Pinterest".
- Test chính thức có ảnh trùng với train, nên nhóm tạo thêm **clean test** bỏ 2,712 ảnh trùng, còn 18,971.

### Slide 4 – Pipeline và model (Lâm, 60s)
- Encoder được **đóng băng**: ConvNeXt-Tiny cho ảnh, DistilBERT mean-pool cho title, mỗi bên ra vector 768 chiều, trích một lần rồi cache.
- Năm model: hai model unimodal (MLP trên ảnh, MLP trên title), concat (ghép hai vector), late averaging (trung bình xác suất), và **GMU**.
- GMU chiếu mỗi modality về 512 chiều, rồi học một **gate z**: z cao thì tin ảnh, z thấp thì tin title.
- Thêm **modality dropout**: lúc train, ngẫu nhiên bỏ ảnh hoặc title với xác suất 0.15 và thay bằng một vector "missing" học được, để model quen với việc thiếu input. Thêm auxiliary loss cho từng nhánh.
- Lý do đóng băng encoder: proposal dự tính fine-tune mất khoảng 12 GPU-giờ; cache feature giúp mỗi head train dưới 20 giây nên chạy được 3 seed cho mọi cấu hình.

### Slide 5 – Thiết lập thí nghiệm (Lâm, 40s)
- AdamW, batch 512, tối đa 30 epoch, early stopping theo val macro-F1, 3 seed 42/43/44.
- Mọi lựa chọn đều làm trên **validation**: mean-pool hơn CLS 5.4 điểm; grid learning rate và dropout.
- Khóa cấu hình rồi mới chấm test **đúng một lần**. So sánh có kiểm định McNemar và bootstrap.

### Slide 6 – Kết quả chính (Lâm, 70s)
- Ảnh một mình: 0.642. Title một mình: 0.833. Title mạnh hơn ảnh 19 điểm.
- Concat: 0.898. Late averaging: 0.909. **GMU: 0.919**, cao nhất trên cả val, test và clean test.
- GMU hơn title-only **8.62 điểm**, hơn concat **2.09 điểm**, cả 3 seed đều đồng ý; McNemar p ≈ 2·10⁻⁴³.
- Trên clean test, model ảnh tụt 2.6 điểm, tức ảnh trùng làm đẹp số của model ảnh; nhưng thứ hạng các model fusion không đổi.
- Chuyển lời: *"Phần tiếp theo Cầu sẽ trình bày vì sao GMU tốt hơn."*

### Slide 7 – Ablation và thiếu modality (Cầu, 60s)
- Bỏ modality dropout: giảm 0.6 điểm. Bỏ gate: giảm 0.6 điểm. Bỏ auxiliary loss: kết quả lên xuống theo seed, **không có tác dụng rõ**.
- Riêng cấu trúc hai nhánh (không gate) đã chiếm khoảng 2/3 phần GMU hơn concat.
- Khi **bỏ title**: concat sụp còn 0.516, GMU giữ 0.620, hơn 10.4 điểm, gần bằng model ảnh chuyên biệt 0.642. Khi bỏ ảnh: GMU 0.826, gần model title 0.833.
- Ý nghĩa: một model GMU dùng được cho cả listing đủ ảnh-title, chỉ có title, hoặc chỉ có ảnh.

### Slide 8 – Support và conflict (Cầu, 70s)
- Chia test theo việc hai model unimodal đúng hay sai.
- 54% mẫu cả hai cùng đúng: mọi kiểu fusion đều giữ đúng — đây là **support**.
- 39.5% mẫu chỉ một bên đúng — đây là **conflict**, và chính nhóm này quyết định thứ hạng.
- Khi chỉ ảnh đúng, concat chỉ đúng 73.5% vì nó nghe theo title; GMU đúng 82.3%, và **gate ảnh tăng từ 0.34 lên 0.55** đúng ở nhóm này.
- Khi cả hai cùng sai, GMU vẫn đúng 19.9%, còn late averaging chỉ 3.2%: fusion ở mức feature tạo ra thông tin mà từng nhánh không có.
- Với 1,195 mẫu xung đột mạnh, GMU đúng 91.6%, concat 85.4%.

### Slide 9 – Ví dụ (Cầu, 40s)
Chỉ 1–2 ví dụ: title "something new for family – Tesco Real Food" không có tên món; concat đoán french_fries, GMU nhìn ảnh và đoán đúng fish_and_chips. Chicken Curry: ảnh đoán spaghetti bolognese, title đúng, GMU theo title.

### Slide 10 – Phân tích lỗi (Cầu, 60s)
- Lấy ngẫu nhiên 50 lỗi của GMU: **44% do title không có thông tin**, 26% do title gây hiểu lầm (ví dụ "Pizza Omelette", "Edamame Hummus"), 12% ảnh mơ hồ hoặc nhiễu, 10% hai món trông giống nhau.
- Khi title không chứa tên món, độ chính xác giảm từ 98.2% xuống 75.2%.
- Cặp nhầm nhiều nhất: tuna tartare sang beef tartare, sushi sang sashimi, gyoza sang dumplings.
- Ít nhất 16% lỗi mẫu là do nhãn hoặc ảnh có vấn đề, ví dụ cái bát rỗng gắn nhãn takoyaki.
- Lưu ý trung thực: 9 lỗi được xem trực tiếp ảnh; phần còn lại phân loại dựa trên title, dự đoán và bảng trùng.

### Slide 11 – Chi phí tính toán (Cầu, 30s)
- Encoder 94 triệu tham số, head chỉ 0.08–1.7 triệu. Checkpoint GMU 6.9 MB, train 20 giây.
- Độ trễ end-to-end của GMU: 55 ms trên CPU, 20 ms trên GPU — **bằng concat**, tức gate gần như miễn phí.

### Slide 12 – Kết luận (Cầu, 40s)
- Title mang nhiều thông tin nhất, nhưng ảnh vẫn cộng thêm 8.6 điểm: bài toán thực sự đa phương thức.
- Cách fusion quan trọng: concat +6.5, late +7.6, GMU +8.6.
- GMU chịu được thiếu title tốt hơn hẳn mà không tốn thêm độ trễ.
- Hạn chế: encoder đóng băng, dữ liệu trang công thức tiếng Anh, có nhiễu nhãn. Hướng tiếp: fine-tune encoder ảnh, cross-attention mức token, thử trên title thực tế của merchant.
- Cảm ơn thầy đã lắng nghe.
