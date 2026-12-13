# Chọn hình minh hoạ C1, C2, C3 (phương pháp chính: convex_l2)

Bằng chứng 0..1 tính từ chính số liệu của hình (CI không chứa 0, tách biệt, đổi thứ hạng...); mức liên quan = hình nói thẳng khẳng định của đóng góp đến đâu (đặt trước, xem RELEVANCE); điểm = bằng chứng × liên quan. Mỗi đóng góp chọn 2 hình điểm cao nhất.

Sequence: 001_grappling2 (722 cặp), 004_grappling2 (760 cặp), 005_grappling2 (420 cặp), 008_grappling2 (618 cặp), 010_grappling2 (720 cặp), 012_grappling2 (646 cặp), 014_grappling2 (590 cặp), 016_grappling2 (760 cặp)

## C1

| hình | điểm | bằng chứng | liên quan | số liệu | cho thấy | chọn |
|---|---|---|---|---|---|---|
| c1_forest | 0.94 | 0.94 | 1.0 | ΔMG > 0 có ý nghĩa ở 34/36 ô (sequence/gộp × baseline × PA/MPJPE) | độ lớn và độ vững của lợi thế theo từng sequence, có CI | ✔ |
| c1_pair_heatmaps_pa | 0.69 | 0.69 | 1.0 | tỉ lệ cặp bị hại: convex_l2 3.7%, naive 12.1%, adaptive_naive 1.7%; thấy rõ cặp camera nào hỏng | biến thiên theo cặp camera: cặp nào bị hại, ở sequence nào | ✔ |
| c1_joints | 0.60 | 1.00 | 0.6 | 13/13 khớp tốt hơn cả hai baseline có ý nghĩa | lợi thế đến từ khớp nào |  |
| c1_gain_quantiles | 0.23 | 0.25 | 0.9 | convex_l2 có WG10 cao hơn có ý nghĩa ở 1/4 so sánh (PA, MPJPE × 2 baseline) | cả phân bố gain theo cặp; đuôi trái cho thấy trực tiếp cặp bị hại (an toàn) |  |

## C2

| hình | điểm | bằng chứng | liên quan | số liệu | cho thấy | chọn |
|---|---|---|---|---|---|---|
| c2_jitter_ratio | 1.00 | 1.00 | 1.0 | vùng r ≥ 1.2 tách rõ (CI không chồng) ở: naive; hỏng ≥ 10% ở naive | chỉ báo không cần GT tách vùng rủi ro | ✔ |
| c2_rules | 1.00 | 1.00 | 1.0 | luật tốt nhất cho convex_l2 hơn chọn ngẫu nhiên có ý nghĩa ở 2/2 chỉ số | luật chọn slave nào thật sự hơn chọn ngẫu nhiên | ✔ |

## C3

| hình | điểm | bằng chứng | liên quan | số liệu | cho thấy | chọn |
|---|---|---|---|---|---|---|
| c3_rank_flip | 1.00 | 1.00 | 1.0 | thứ hạng theo MG khác WG10/HR@1 ở 4/4 trường hợp | MG xếp hạng khác các chỉ số rủi ro | ✔ |
| c3_mask_dumbbell | 1.00 | 1.00 | 1.0 | HR@1 đổi tối đa 11.1 điểm % khi bỏ mask | chấm không mask làm thay đổi đánh giá rủi ro | ✔ |

