# CO3133-Semester-261 - Group G-M10 - Assignment 3

**Trần Gia Lâm — 2352670 (Leader) · Nguyễn Hữu Cầu — 2352129 (Member)**

Bài trình bày gồm nghiên cứu phân loại món ăn đa phương thức (Image–Text Classification) trên tập dữ liệu UPMC Food-101 (`101` lớp, `86,768` cặp ảnh–tiêu đề) với 5 cấu hình (`Image-only`, `Title-only`, `Concat`, `Late Averaging`, `GMU`), phân tích ablation, kiểm tra thiếu modality, tương tác support/conflict và phân tích lỗi. Trình chiếu song song cùng [`G-M10_A3_Slides.pdf`](../../output/presentation/G-M10_A3_Slides.pdf) (`12` slide, thời lượng ~10–11 phút).

---

## Slide 1. Mở đầu & Giới thiệu — Lâm

Dạ, em chào thầy Lê Thành Sách và các bạn. Em là **Trần Gia Lâm**, trưởng nhóm **G-M10**. Cùng thực hiện đồ án với em là bạn **Nguyễn Hữu Cầu**. Đây là bài thuyết trình **Assignment 3 — Multimodal Deep Learning** môn **Deep Learning and Its Applications (CO3133)**, học kỳ 261.

Trong Assignment 3, nhóm em thực hiện bài toán **phân loại món ăn đa phương thức từ ảnh và tiêu đề (Gated Image–Title Fusion for Food Classification)** trên tập dữ liệu **UPMC Food-101**.

---

## Slide 2. Bài toán & Câu hỏi nghiên cứu — Lâm

Về định nghĩa bài toán, mỗi mẫu dữ liệu tương ứng với một trang công thức nấu ăn, bao gồm hai modality liên kết tự nhiên: một **ảnh món ăn** và **tiêu đề tiếng Anh** của trang đó. Nhiệm vụ của mô hình là dự đoán đúng 1 trong **101 lớp món ăn**.

Bài toán này rất sát với thực tế khi phân loại các bài đăng món ăn trên ứng dụng giao đồ ăn hoặc sản phẩm trên sàn thương mại điện tử: hệ thống có đồng thời hình ảnh và tiêu đề do người bán nhập, và cần gán đúng danh mục.

Nhóm em đặt ra 4 câu hỏi nghiên cứu chính:
1. Giữa ảnh và tiêu đề, modality nào mang lại tín hiệu mạnh hơn?
2. Kết hợp hai modality (fusion) có thực sự cải thiện chất lượng so với từng nhánh đơn lẻ hay không?
3. Giữa các chiến lược fusion khác nhau, cách kết hợp nào hiệu quả nhất?
4. Điều gì xảy ra khi một trong hai đầu vào bị thiếu hoặc nhiễu ở lúc suy luận?

Thước đo đánh giá chính nhóm em sử dụng là **Macro-F1** trên cả 101 lớp.

---

## Slide 3. Dữ liệu UPMC Food-101 & Kiểm soát rò rỉ — Lâm

Qua bước EDA trên toàn bộ dữ liệu, nhóm em ghi nhận **86,768 cặp hợp lệ**, hoàn toàn không có ảnh lỗi và không có tiêu đề rỗng.

Nhóm em chia tập huấn luyện chính thức thành **52,068 mẫu Train** và **13,017 mẫu Validation**, đồng thời gom nhóm theo ảnh trùng lặp trước khi chia để đảm bảo **tập Train và Validation không trùng bất kỳ ảnh nào**. Tập **Test chính thức** gồm **21,683 mẫu** được giữ tách biệt hoàn toàn.

Có hai phát hiện rất đáng chú ý từ bước EDA:
- Thứ nhất, khoảng **72% tiêu đề** có chứa sẵn tên món ăn, nhưng **28% còn lại** lại rất chung chung hoặc nhiễu — ví dụ chỉ là tên blog như *"Recipes"* hay *"Indian Recipes on Pinterest"*.
- Thứ hai, khi kiểm tra trùng lặp ảnh giữa tập Train và Test chính thức, nhóm em phát hiện một lượng ảnh trùng sẵn trong bộ dữ liệu gốc. Vì vậy, ngoài Test chính thức, nhóm em tạo thêm tập **Clean Test** bằng cách loại bỏ **2,712 ảnh trùng**, còn lại **18,971 mẫu** để đánh giá trung thực hơn khả năng tổng quát hóa.

---

## Slide 4. Pipeline & Thiết kế Mô hình — Lâm

Về kiến trúc hệ thống, nhóm em sử dụng chiến lược **đóng băng hai bộ mã hóa (frozen encoders)**: dùng **ConvNeXt-Tiny** cho ảnh và **DistilBERT (mean-pool)** cho tiêu đề. Mỗi nhánh xuất ra vector đặc trưng **768 chiều**, được trích xuất một lần duy nhất và lưu cache.

Trên nền đặc trưng đó, nhóm em xây dựng và so sánh **5 mô hình**:
- Hai mô hình đơn phương thức (**Unimodal**): MLP trên ảnh và MLP trên tiêu đề.
- Hai mô hình fusion cơ bản: **Concat** (ghép trực tiếp hai vector 768 chiều) và **Late Averaging** (trung bình xác suất dự đoán từ hai nhánh).
- Và mô hình cải tiến **GMU (Gated Multimodal Unit)**: chiếu mỗi modality về không gian **512 chiều**, sau đó học một **cổng gate $z$** động theo từng mẫu — khi $z$ cao mô hình ưu tiên tin vào ảnh, còn khi $z$ thấp mô hình tin vào tiêu đề.

Để mô hình thích nghi với tình huống thiếu dữ liệu, nhóm em bổ sung **Modality Dropout**: trong lúc huấn luyện, hệ thống ngẫu nhiên che đi ảnh hoặc tiêu đề với xác suất **0.15** và thay bằng một **vector "missing" học được**. Nhóm cũng thêm **auxiliary loss** cho từng nhánh đơn lẻ để ổn định biểu diễn.

Lý do nhóm chọn đóng băng encoder thay vì fine-tune toàn bộ: ở Proposal ban đầu, fine-tune end-to-end dự kiến tốn khoảng **12 GPU-giờ**; trong khi nhờ cache đặc trưng, mỗi head chỉ mất **dưới 20 giây** để huấn luyện, giúp nhóm chạy đủ **3 random seed** cho toàn bộ cấu hình và ablation một cách chặt chẽ.

---

## Slide 5. Thiết lập Thí nghiệm — Lâm

Tất cả các mô hình đều được huấn luyện trên cùng một giao thức: dùng optimizer **AdamW**, **batch size 512**, tối đa **30 epoch** với lịch warmup kết hợp cosine annealing, label smoothing **0.1**, và **early stopping theo Validation Macro-F1**. Mọi cấu hình đều chạy lặp lại trên **3 seed (42, 43, 44)**.

Toàn bộ quyết định thiết kế đều được chốt trên tập **Validation** — chẳng hạn nhóm kiểm chứng **mean-pooling vượt trội hơn token `[CLS]` tới 5.4 điểm**, và tìm lưới (grid search) cho learning rate cùng tỷ lệ dropout. Chỉ sau khi khóa toàn bộ cấu hình, nhóm mới chấm điểm trên tập **Test đúng một lần duy nhất**, kèm kiểm định ý nghĩa thống kê **McNemar** và **bootstrap**.

---

## Slide 6. Kết quả Chính trên Validation, Test & Clean Test — Lâm

Nhìn vào bảng kết quả tổng hợp trung bình qua 3 seed (Macro-F1 trên Test):
- **Image-only** đạt **0.642**, trong khi **Title-only** đạt **0.833** — tức nhánh tiêu đề mạnh hơn nhánh ảnh tới **19 điểm**.
- Khi kết hợp hai modality, hiệu năng tăng rõ rệt: **Concat** đạt **0.898**, **Late Averaging** đạt **0.909**, và **GMU** đạt cao nhất là **0.919** — dẫn đầu trên cả Validation, Official Test và Clean Test.
- Cụ thể, **GMU vượt Title-only +8.62 điểm** và **vượt Concat +2.09 điểm**, nhất quán trên cả 3 seed với kiểm định McNemar rất có ý nghĩa thống kê ($p \approx 2 \times 10^{-43}$).
- Trên **Clean Test** (đã loại 2,712 ảnh trùng), mô hình **Image-only tụt 2.6 điểm** — chứng tỏ ảnh trùng trong bộ gốc từng làm đẹp điểm của nhánh ảnh. Tuy nhiên, thứ hạng giữa các mô hình fusion hoàn toàn không thay đổi.

Phần tiếp theo, em mời bạn **Cầu** trình bày phân tích ablation, kiểm tra thiếu modality, tương tác support–conflict và phân tích lỗi để lý giải vì sao GMU lại vượt trội.

---

## Slide 7. Nghiên cứu Ablation & Tình huống Thiếu Modality — Cầu

Em chào thầy và các bạn, em là **Nguyễn Hữu Cầu**. Em xin trình bày phần phân tích sâu về cơ chế hoạt động của GMU, tương tác giữa hai modality và phân tích lỗi.

Trước hết là thí nghiệm **Ablation** nhằm tách bạch đóng góp của từng thành phần trong GMU:
- Khi **bỏ Modality Dropout**, điểm giảm **0.6 điểm**.
- Khi **bỏ cổng Gate**, điểm cũng giảm **0.6 điểm**.
- Riêng khi **bỏ Auxiliary Loss**, kết quả dao động lên xuống tùy seed nên thành phần này **không có tác dụng rõ ràng**.
- Đáng chú ý, bản thân cấu trúc chiếu hai nhánh (ngay cả khi chưa có gate) đã đóng góp khoảng **2/3 mức chênh lệch** giữa GMU và Concat.

Sự khác biệt lớn nhất bộc lộ khi ta kiểm tra tình huống **thiếu modality lúc suy luận**:
- Khi **bỏ tiêu đề (chỉ còn ảnh)**: mô hình **Concat sụp đổ xuống chỉ còn 0.516**, trong khi **GMU vẫn giữ được 0.620** — hơn Concat tới **10.4 điểm** và tiệm cận mô hình chuyên biệt cho ảnh (**0.642**).
- Ngược lại, khi **bỏ ảnh (chỉ còn tiêu đề)**: **GMU đạt 0.826**, gần sát mô hình chuyên biệt cho tiêu đề (**0.833**).

Ý nghĩa thực tiễn rất rõ ràng: chỉ cần triển khai **một mô hình GMU duy nhất**, hệ thống vẫn xử lý tốt cho cả bài đăng đủ ảnh–tiêu đề, chỉ có tiêu đề, lẫn chỉ có ảnh.

---

## Slide 8. Tương tác giữa hai Modality: Support vs. Conflict — Cầu

Để hiểu rõ hai modality hỗ trợ hay xung đột nhau ra sao, nhóm em phân chia tập Test (seed 42) theo việc hai mô hình unimodal đoán đúng hay sai:
- **54% số mẫu** cả ảnh và tiêu đề đều đoán đúng: mọi mô hình fusion đều giữ đúng — đây là nhóm **Support**.
- **39.5% số mẫu** chỉ có một trong hai nhánh đúng: đây là nhóm **Conflict**, và chính nhóm này quyết định thứ hạng giữa các mô hình.
- Đặc biệt, ở nhóm **chỉ có ảnh đúng (tiêu đề sai/nhiễu)**: Concat chỉ đoán đúng **73.5%** vì bị phụ thuộc mạnh vào tiêu đề; trong khi **GMU đạt tới 82.3%**, và giá trị **cổng gate cho ảnh tự động tăng từ 0.34 lên 0.55** ngay trên nhóm mẫu này.
- Ấn tượng hơn nữa, ngay cả khi **cả hai nhánh unimodal cùng đoán sai**, GMU vẫn đoán đúng được **19.9%** số mẫu, trong khi Late Averaging chỉ đạt **3.2%** — chứng tỏ fusion ở mức biểu diễn đặc trưng tạo ra thông tin cộng hưởng mà việc lấy trung bình xác suất không làm được.
- Xét riêng **1,195 mẫu có mức độ xung đột mạnh**, GMU đoán đúng **91.6%**, vượt xa Concat (**85.4%**).

---

## Slide 9. Ví dụ Trực quan các Ca Xung đột — Cầu

Nhìn vào hai ví dụ minh họa tiêu biểu trên slide:
- Ở ví dụ thứ nhất, tiêu đề chỉ ghi chung chung *"something new for family – Tesco Real Food"*, hoàn toàn không có tên món ăn. Mô hình **Concat** bị nhiễu và đoán nhầm sang `french_fries`, trong khi **GMU** nâng trọng số cổng ảnh và đoán đúng là **`fish_and_chips`**.
- Ở ví dụ thứ hai với món **`chicken_curry`**, nhánh ảnh nhìn nhầm sang `spaghetti_bolognese` do hình thức tương đồng, nhưng tiêu đề lại ghi đúng tên món; lúc này **GMU** hạ cổng ảnh, tin vào tiêu đề và đưa ra dự đoán chính xác.

---

## Slide 10. Phân tích Lỗi (Error Analysis) — Cầu

Để nhìn rõ giới hạn của hệ thống, nhóm em lấy ngẫu nhiên **50 ca dự đoán sai** của GMU để phân loại nguyên nhân:
- **44%** đến từ tiêu đề không chứa thông tin về món ăn;
- **26%** do tiêu đề gây hiểu lầm (ví dụ các tên món lai như *"Pizza Omelette"* hay *"Edamame Hummus"*);
- **12%** do ảnh bị mờ, tối hoặc nhiễu;
- **10%** do hai món ăn có hình dáng gần giống nhau.

Thống kê trên toàn tập cũng khẳng định điều này: khi tiêu đề không chứa tên món, độ chính xác của mô hình giảm mạnh từ **98.2%** xuống còn **75.2%**. Các cặp lớp bị nhầm nhiều nhất đều là những món rất giống nhau về mặt thị giác lẫn ngữ cảnh như **`tuna_tartare` sang `beef_tartare`**, **`sushi` sang `sashimi`**, và **`gyoza` sang `dumplings`**.

Ngoài ra, ít nhất **16% lỗi** trong mẫu phân tích xuất phát từ bản thân dữ liệu gốc có nhãn hoặc ảnh bất thường — chẳng hạn ảnh chỉ chụp một chiếc bát rỗng nhưng lại được gán nhãn `takoyaki`. Nhóm em cũng xin báo cáo trung thực về phạm vi kiểm tra thủ công: có **9 lỗi** được xem trực tiếp bằng ảnh gốc, phần còn lại được phân loại dựa trên tiêu đề, dự đoán của mô hình và bảng đối chiếu trùng lặp.

---

## Slide 11. Chi phí Tính toán & Độ trễ Suy luận — Cầu

Về chi phí tài nguyên:
- Hai encoder đóng băng có tổng cộng **94.2 triệu tham số**, trong khi các head phân loại rất gọn, chỉ từ **0.08 đến 1.73 triệu tham số**.
- File checkpoint của GMU chỉ nặng **6.9 MB** và huấn luyện hoàn chỉnh trong khoảng **20 giây**.
- Khi đo độ trễ suy luận end-to-end (bao gồm cả hai encoder): **GMU mất 55 ms trên CPU và 20 ms trên GPU** — gần như **bằng hệt Concat**, tức cơ chế cổng gate mang lại mức tăng hiệu năng lớn với chi phí suy luận gần như bằng không.

---

## Slide 12. Kết luận & Hướng phát triển — Cầu

Tổng kết lại, nghiên cứu của nhóm G-M10 rút ra 3 kết luận chính:
1. Dù tiêu đề mang phần lớn tín hiệu phân loại, **hình ảnh vẫn cộng thêm tới +8.6 điểm Macro-F1** — khẳng định đây là một bài toán thực sự đa phương thức.
2. **Cách thức fusion tạo ra khác biệt lớn**: so với Title-only, Concat cộng thêm **+6.5 điểm**, Late Averaging cộng **+7.6 điểm**, còn **GMU cộng tới +8.6 điểm**.
3. Nhờ cổng gate động và Modality Dropout, **GMU chịu đựng tình huống thiếu tiêu đề vượt trội** mà không làm tăng độ trễ suy luận.

Về hạn chế, hệ thống hiện vẫn đóng băng hai bộ mã hóa, dữ liệu giới hạn ở trang công thức tiếng Anh và còn tồn tại nhiễu nhãn từ web. Trong hướng phát triển tiếp theo, nhóm đề xuất **fine-tune encoder ảnh**, thử nghiệm **cross-attention ở mức token**, và kiểm chứng trên dữ liệu tiêu đề thực tế của các đối tác nhà hàng (merchant).

Em xin thay mặt nhóm **G-M10** cảm ơn thầy Lê Thành Sách và các bạn đã lắng nghe!
