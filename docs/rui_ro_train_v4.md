# Rủi ro khi train `weight_model` trên v4 và các sửa đổi đã xác minh

Cập nhật: 26/11/2026. Đối chiếu mã tại nhánh `experiment/observability-aware-trust-region`, nền `fe237c7`, cùng các sửa đổi trong working tree.

Mục tiêu: giảm PA-MPJPE và MPJPE khi chuyển từ v4 sang dữ liệu sử dụng thực tế.

**Phạm vi bằng chứng:** đã đọc trainer, fusion, evaluator, cấu hình, notebook và `MODEL_CHANGES.md`; đã chạy kiểm thử tổng hợp. Chưa train lại toàn bộ v4 hay benchmark Hugging trong lần sửa này. Các con số từ Sheet và kết quả cũ bên dưới là thông tin của bản tài liệu trước, chưa được kiểm đếm lại từ nguồn dữ liệu.

## 1. Nhận xét chính

Bản cũ xác định đúng vấn đề chuyển miền, chất lượng ghép track/thời gian và loss chỉ dùng PA. Tuy nhiên, cần sửa các kết luận sau:

- Trainer đã lưu `history.json`, checkpoint từng epoch và notebook đã vẽ đường học. Thiếu dừng sớm, không phải thiếu log.
- Validation đã gọi `fuse_partwise`, bao gồm `sequence_stability`. Điểm lệch là trainer ép tắt `multi_person` và thiếu visibility/confidence từ dữ liệu chuẩn bị.
- Nhánh trọng số học cũ đã có căn xoay theo visibility và cổng chống tráo người khi bật multi-person; các bảo vệ bị bỏ qua là bias che khuất theo xương và phát hiện độ sâu bất thường.
- Một phép xoay camera cố định không bảo đảm hướng trung bình sau fusion bằng Master, cũng không bảo đảm MPJPE giảm. Đây phải là giả thuyết kiểm tra bằng thực nghiệm.
- Chỉ có 8 trọng số vẫn có thể overfit khi số sequence độc lập ít; số frame hoặc cặp camera lớn không thay thế số cảnh độc lập.
- `MODEL_CHANGES.md`, mục 6, ghi rõ held-out Hugging đã được dùng để điều chỉnh thiết kế căn theo phần thân. Có thể dùng lại để kiểm tra hồi quy, nhưng không gọi đây là test độc lập hoàn toàn.

## 2. Dữ liệu và kết quả cũ: cần xác nhận lại

Nguồn ghi trong bản trước: sheet `ThanhNT_harmony4d_test_index`, tab `v4 22/11/26`.

| Nội dung bản trước ghi nhận | Cách diễn giải hiện tại |
|---|---|
| 148 dòng, 30 sequence: 24 train, 6 val; 2–6 camera/sequence | Số liệu đầu vào lịch sử; số thực dùng phải đọc từ `protocol.json` sau prepare |
| `colmap`, `image_size`, `path_2d` trống; 7 dòng có `tracking_result` | Trainer hiện chỉ chuẩn bị đặc trưng từ khớp 3D, không nạp các cột này thành visibility/confidence |
| Không trùng sequence hoặc GT giữa train/val | Có kiểm tra bằng `validate_rows`; chưa chứng minh độc lập về người, hành động hoặc camera |
| Có Group, Single và WithDress | Cần báo cáo theo nhóm; không tự động loại nhóm khó chỉ vì lỗi cao |

Comment cấu hình cũ ghi val PA-MPJPE: learned 85.82 mm, 50–50 86.49 mm, mono 92.73 mm. Learned hơn 50–50 **0.67 mm**, chưa đủ để kết luận tổng quát hóa. Đây là PA trên **12 khớp thân** của trainer; không được coi là kết quả `coco17` của evaluator.

## 3. Quy ước MPJPE và giới hạn so sánh

Trong `evaluation_pipeline/executor.py`, chế độ `sequence` ưu tiên phép xoay camera có sẵn. Khi thiếu phép xoay camera, evaluator ước lượng **một phép xoay từ baseline `posed` cho mỗi camera/sequence**, rồi dùng chung cho các module. Khi bật extrinsics thực, quy ước chấm còn phụ thuộc chế độ extrinsics.

MPJPE đo cả sai hướng còn lại của fusion trong hệ quy chiếu cố định. Nó không bắt buộc fusion giữ hướng trung bình của Master: thay đổi hướng có thể tốt hoặc xấu tùy GT. PA-MPJPE khử xoay, tịnh tiến và scale theo frame, nên không thể dùng riêng để chọn mô hình nếu mục tiêu có cả MPJPE.

Trainer mới căn GT về hệ Master bằng một phép xoay trên **toàn bộ frame đã associate của mỗi action/camera**, dùng chung giữa các cặp và đoạn liên tục. Phép xoay này không được fit lại theo kết quả fusion. Tuy nhiên, trainer dùng 12 khớp thân và tập frame của bước chuẩn bị; evaluator có thể dùng `coco17`, identity mask và tập frame khác. Hai quy trình cùng nguyên tắc căn nhưng **chưa đồng nhất hoàn toàn về số đo**.

## 4. Rủi ro và xử lý

### R1. Chuyển miền và đảo dấu độ sâu — cao

Trọng số cũ có hệ số hiệu dụng `d_depth = -0.47934 / 2.04826 ≈ -0.234 /m`, trong khi `depth_logit` có `b/sd ≈ +1.225 /m`. `MODEL_CHANGES.md` ghi nhận đảo dấu độ sâu làm Hugging xấu đi; đây là bằng chứng lịch sử trên miền đó, không chứng minh dấu dương đúng trên mọi cảnh.

**Hiện tại:** khởi tạo tất cả hệ số bằng 0, phạt L2 kéo về 0 và chiếu tất cả hệ số về miền không âm sau mỗi bước optimizer. Đây là trọng số 50–50 trước các cổng visibility/độ sâu/tráo người. Đặc trưng hằng số trên train được đặt `std = 1`, trọng số 0 và xuất `active_features` để vẫn bị bỏ qua khi suy luận có thêm tín hiệu.

Ràng buộc dấu là prior có chủ đích cho các tín hiệu chất lượng 3D; dấu dương không được bảo đảm đúng trên mọi cảnh. Đặc trưng độ sâu bị clip ở ±3 m và mô hình không có intercept để giữ phản đối xứng. Khởi tạo zero không tái tạo `depth_logit` cũ. L2 cũng không bảo đảm hiệu quả trên miền mới; vẫn phải so với baseline độ sâu.

### R2. Validation nhỏ và đã dùng để chọn mô hình — cao

Tách sequence/GT không đồng nghĩa tách người hoặc nhóm hành động. Chưa đủ bằng chứng để khẳng định train/val cùng người hay cùng camera nếu chưa xem metadata.

**Đã sửa:** giữ log từng epoch, bổ sung MPJPE và objective kết hợp, dừng sớm theo objective validation. Checkpoint lưu trạng thái dừng sớm để resume không làm mất lịch sử.

**Còn cần dữ liệu/protocol:** dành tập test theo nhóm hành động hoặc cảnh mới trước khi chỉnh tiếp; kiểm tra cả GT ID lẫn họ hành động để tránh chia các take gần nhau sang nhiều split. Có thể chạy leave-one-family-out để xem độ nhạy giữa nhóm. Dừng sớm không làm validation trở thành test độc lập. Chưa tự đổi split trong Sheet.

### R3. Nhiễu ghép người và thời gian — cao

`associate` dùng GT để tìm timeline và nối track, có ngưỡng PA 150 mm. PA lớn có thể do WHAM kém hoặc ghép sai; riêng ngưỡng đó không phân biệt được hai nguyên nhân. `switches > 0` cũng có thể chỉ là nối các track bị phân mảnh của cùng người, không phải luôn tráo ID.

**Đã sửa:** báo cáo camera có `split`; `protocol.json` thống kê action, cặp camera có hướng, đoạn và tổng frame của đoạn theo split. Notebook đánh dấu cả chuyển track để xem lại, cùng các cờ rejection, coverage và PA đã có. Tổng frame của đoạn có lặp giữa cặp camera, không phải số frame độc lập.

**Chưa tự động làm:** siết ngưỡng, loại hoặc giảm trọng số sequence dựa riêng vào PA/switches. Cần xem phân bố, timeline và danh tính trước; lọc chỉ dựa vào lỗi GT có thể làm tập đánh giá dễ hơn và đổi câu hỏi nghiên cứu. Cần công bố số bị loại và lý do theo split.

### R4. Khác biệt giữa train và suy luận — trung bình đến cao

**Đã sửa:** không còn ép `multi_person.enabled = false` trong trainer. Validation giữ cấu hình multi-person và `sequence_stability` đã chọn. Nhánh learned dùng chung cổng chống tráo người, căn xoay theo visibility, bias che khuất và bảo vệ độ sâu bất thường với nhánh độ sâu. Khi độ sâu bất thường, trọng số learned của frame đó được thay bằng trọng số độ sâu đã qua bảo vệ.

**Cập nhật 27/11/2026:** bước chuẩn bị đã tính visibility từ mesh bằng cùng bộ phát hiện che khuất như suy luận, không cần confidence 2D. Visibility đi theo đúng track/frame đã được `associate` chọn, sau đó đồng bộ với cặp camera. Frame nội suy chỉ được coi là nhìn thấy nếu cả hai đầu mút đều nhìn thấy. Validation nhận cùng visibility này. Bước gradient hiện dùng chung `prepare_partwise_geometry` và `visibility_logit_bounds` với suy luận: cùng căn xoay, loại frame nghi tráo người, thay trọng số khi độ sâu bất thường và xử lý visibility. Các mặt nạ chỉ phụ thuộc đầu vào, không dùng GT. Gradient vẫn chưa đi qua hậu xử lý stability hoặc tùy chọn hướng camera tĩnh; validation là điểm chấm đầy đủ để chọn epoch.

Mesh phải ở hệ tọa độ camera, đơn vị mét; ưu tiên `verts_cam`, dùng `verts` theo hợp đồng dữ liệu WHAM hiện tại khi thiếu `verts_cam`. Che khuất bởi người khác lấy mesh các track khác tại đúng frame video gốc. Cần kiểm tra chất lượng mesh, danh tính và vị trí tương đối giữa người trên dữ liệu thật.

### R5. Loss chỉ tối ưu PA và cách căn target theo đoạn — trung bình

**Đã sửa:** loss dữ liệu là `PA + λ·MPJPE`, thêm phạt khi thua naive theo frame và L2 về prior khi tối ưu. Target dùng chung phép xoay mono trên action/camera thay vì fit riêng từng run. Validation ưu tiên checkpoint thắng naive ở cả PA và MPJPE, rồi mới tối thiểu hóa `PA_mm + λ·MPJPE_mm` sau `fuse_partwise`.

Mặc định mới trong `fusion.partwise.training`:

```yaml
mpjpe_weight: 0.25
prior_l2: 0.001
naive_regret_weight: 1.0
naive_margin_mm: 0.0
patience: 10
min_delta_mm: 0.01
```

Loss gradient dùng mét; điểm validation/objective báo bằng mm. L2 tính trên trọng số đã chuẩn hóa, một lần mỗi bước cập nhật action. Đây là giá trị khởi đầu chưa được xác nhận bằng benchmark; phải cố định hoặc chọn trên validation, không chỉnh bằng test. Objective tổng có thể giảm khi một thành phần tăng, nên tiêu chí chấp nhận vẫn phải xét riêng từng chỉ số.

`history.json` giữ tên cũ `train_mpjpe_mm` và `val_mpjpe_mm` cho **PA** để tương thích; MPJPE mới nằm trong `*_sequence_mpjpe_mm`. `train_objective_mm` gồm PA, MPJPE và phạt naive; `val_objective_mm` chỉ gồm PA + λ·MPJPE; cả hai không gồm L2. Log có thêm baseline naive, độ sâu, 50–50 và mono; 50–50 vẫn qua các cổng/hậu xử lý cấu hình nên không có nghĩa mọi trọng số cuối cùng đều bằng 0.5.

Phạt naive trên từng frame train là `β × [relu(PA − PA_naive + m) + λ·relu(MPJPE − MPJPE_naive + m)]`, sau đó lấy trung bình. `β = naive_regret_weight`; `m = naive_margin_mm / 1000` vì loss dùng mét. Naive được tính một lần trên đúng frame/GT/joint set của cặp, với `master_weight` và bước làm mượt lấy từ cấu hình naive/AOTR mà benchmark dùng. Không cộng loss naive như một hằng số vì cách đó không đổi gradient. Mô hình vẫn học với GT, không học sao chép tư thế naive.

`val_beats_naive` chỉ đúng khi trung bình PA và MPJPE validation đều thấp hơn naive quá margin đã đặt; đây không phải điều kiện thắng trên mọi frame hay mọi cặp. Checkpoint đạt điều kiện được ưu tiên hơn checkpoint chưa đạt, dù objective tổng có thể cao hơn. Nếu chưa có checkpoint đạt, vẫn xuất ứng viên tốt nhất cùng `val_beats_naive: false` để kiểm tra. `best_partwise.yml` vẫn bật mô hình cho thử nghiệm, không tự thay bằng một phương pháp khác.

Giữ trần `epochs` và dừng sớm khi không cải thiện, kể cả khi chưa thắng naive; không train vô hạn. Mô hình tuyến tính 8 đặc trưng không được bảo đảm có nghiệm thắng naive. Không dùng benchmark/test để tính gradient hoặc liên tục chỉnh cho đến khi thắng; việc bổ sung loss này là một thay đổi thiết kế sau khi đã xem Hugging, nên cần dữ liệu kiểm chứng mới cho kết luận độc lập.

Nhánh `_apply_static_global_orientation` đã tồn tại. Giữ `static_camera_orientation: false`; thử riêng khi camera thực sự cố định. Ước lượng `R_cam` bền vững có thể hấp thụ sai hướng cố định của một view, không bảo đảm hướng trung bình của fusion bằng Master. Phép xoay cứng từng frame giữ PA và chiều dài xương về toán học, nhưng MPJPE và Accel vẫn cần đo. Không thêm cơ chế SLERP mới trước khi đánh giá nhánh có sẵn.

### R6. Dữ liệu không đồng nhất — trung bình

Báo kết quả Group/Single, Dress/không Dress và từng nhóm camera. Không loại cảnh ngồi/đứng hoặc nhóm ít camera chỉ vì khác phần còn lại; trước hết xác định chúng có thuộc miền sử dụng hay không. Nguồn thật/tổng hợp và metadata về người chưa được xác minh trong lần sửa này.

## 5. Tiêu chí kiểm chứng sau sửa

Hugging aria02, cam03/05/17/20 là bài kiểm tra hồi quy miền đích đã dùng trước đây. Cần thêm cảnh/người chưa dùng để phát triển cho kết luận tổng quát hóa.

Chạy mono, aotr, partwise độ sâu và partwise learned với cùng cặp camera có hướng, frame hợp lệ, `joint_set: coco17`, quy ước `mpjpe_alignment`, extrinsics, identity mask và hậu xử lý. Ghi cả PA, MPJPE, MBLE và Accel. So learned với **partwise độ sâu cùng các bảo vệ**, không chỉ so với 50–50.

| Chỉ số | Tiêu chí dự kiến, cố định trước khi chạy |
|---|---|
| PA-MPJPE | Không tăng quá 1 mm so với partwise độ sâu |
| MPJPE | Giảm; báo hiệu theo cặp và độ bất định, không chỉ trung bình |
| MBLE | Bằng baseline Master trong sai số số học khi tắt anatomical calibration |
| Accel | Không tăng quá 2 mm/frame²; giữ cùng tốc độ lấy mẫu và cách tính |
| cam20 làm Master | Báo riêng và kiểm tra trường hợp xấu đi |

Nếu dùng khoảng tin cậy 95%, không coi frame hay cặp đảo chiều là quan sát độc lập. Nên resample theo sequence/cảnh độc lập, tính hiệu learned − baseline trên cùng dữ liệu. Chỉ một cảnh Hugging không đủ để ước lượng chắc chắn độ bất định qua cảnh; khi đó báo phân bố cặp như mô tả, không khẳng định ý nghĩa thống kê về tổng quát hóa.

Trong cấu hình chính, `weight_model.enabled` đã đặt **false** để chưa dùng trọng số cũ. `fusion.method` vẫn là `aotr`; muốn benchmark partwise phải chọn phương pháp tương ứng. `best_partwise.yml` và `pipeline_best.yml` xuất mô hình learned bật sẵn để thử nghiệm, không phải bằng chứng đã đạt tiêu chí. Nếu không đạt, tiếp tục dùng baseline đã kiểm chứng.

## 6. Cách dùng bản sửa và việc còn lại

- [x] Tắt trọng số learned cũ trong cấu hình chính.
- [x] Khởi tạo zero, phạt L2 về zero, ràng buộc dấu và vô hiệu hóa đặc trưng hằng số.
- [x] Kết hợp learned với các bảo vệ multi-person đã có.
- [x] Thêm MPJPE, dùng chung phép xoay target, chọn epoch bằng objective kết hợp và dừng sớm.
- [x] Thêm số liệu thực dùng theo split và đồng bộ notebook từ `build_colab_v4.py`.
- [x] Bổ sung kiểm thử trainer và fusion trên dữ liệu tổng hợp.
- [ ] Kiểm tra dữ liệu/alignment thật, định danh nhóm hành động và chốt test độc lập.
- [ ] Train lại v4, so sánh baseline và báo kết quả riêng theo nhóm.
- [ ] Benchmark miền đích theo mục 5; thử hướng toàn thân như một ablation riêng.

Mở lại `colab_train_v4.ipynb` đã tạo từ builder; thư mục mặc định mới là `run_006_shared_guards`. Dùng output mới vì signature gradient đã thay đổi; không resume checkpoint của trainer cũ. Notebook lưu cấu hình partwise và occlusion dùng để validation vào `pipeline_best.yml`, gồm mặt nạ `active_features` và cấu hình naive đối chứng. File ở thư mục gốc `OUTPUT_DIR` cũng được cập nhật nếu kết quả nằm trong thư mục con do đổi learning rate. Đặt `TRAINED_CONFIG_PATH` trong notebook benchmark theo đường dẫn notebook train in ra; không còn nhúng trọng số cũ.

Không đổi split hoặc tự sửa dữ liệu trên Drive trong lần cập nhật này. Hiệu quả thực tế của mô hình mới vẫn chờ các thí nghiệm còn lại ở trên.

## 7. Train trọng số occ khi không có confidence 2D

- Dùng `fusion.occlusion.enabled: true` (đã bật trong cấu hình chính), cài `rtree` và có SMPL torso mask. Notebook đã cài thêm `rtree`.
- Chạy lại prepare và train trong notebook mới. Cache compact có hậu tố `.occ_<hash>.joblib`, tách khỏi cache joints cũ và phụ thuộc cấu hình/bộ phát hiện occ; prepared data và checkpoint cũng có chữ ký mới.
- `alignment.json` có `occluded_joint_fraction` cho mỗi camera được chấp nhận. Kiểm tra giá trị và timeline trước khi đánh giá mô hình.
- `d_occ_joint` và `d_occ_torso` nhận visibility từ mesh; `d_conf2d` vẫn bằng 0 và tự bị loại khỏi `active_features`. Đặc trưng occ chỉ hoạt động khi có biến thiên trên tập train, không ép bật nếu dữ liệu không có tín hiệu.
- `best_weights.json` và YAML xuất ra lưu các hệ số occ đã học, chuẩn hóa và mặt nạ đặc trưng. Các quy tắc che khuất cố định hiện có vẫn được giữ khi validation/suy luận; cần benchmark đóng góp của hệ số học trên dữ liệu thật.

Đã thêm kiểm thử tổng hợp cho ray-casting, che khuất bởi track khác theo frame gốc, ghép track, đồng bộ visibility, tách cache, truyền visibility vào validation và cập nhật hai hệ số occ qua gradient khi không có confidence 2D. Đã chạy các lượt v4 trên tập train/validation gốc; kết quả và giới hạn được ghi ở mục 8. Chưa xác nhận trên test độc lập.

## 8. Thí nghiệm kiểm chứng học occ, không có confidence 2D

`ablate_train_v4.py` đọc trực tiếp `(pairs, reports)` trong file prepared và cấu hình trong `protocol.json` của run gốc. Không đổi split, GT alignment hoặc frame. Bốn cấu hình dùng cùng learning rate, khởi tạo zero, seed 42, giới hạn epoch và điều kiện dừng sớm:

| Cấu hình | Quy tắc visibility cố định ở nhánh learned | Đặc trưng occ học | Hệ số MPJPE |
|---|---|---|---|
| `matched_rules` | Giữ, đồng bộ với gradient | Có | 0.25 |
| `A_no_occ` | Bỏ | Không | 0.25 |
| `B_occ` | Bỏ | Có | 0.25 |
| `C_occ_mp1` | Bỏ | Có | 1.0 |

`multi_person.learned_visibility_rules` mặc định `true`, nên suy luận với cấu hình cũ vẫn giữ quy tắc cũ. Giá trị `false` chỉ bỏ min/max logit và bias visibility ở nhánh learned; vẫn dùng visibility khi căn xoay và chống tráo người, vẫn bảo vệ độ sâu bất thường. `training.disabled_features` lưu lựa chọn ablation thành `active_features` trong model xuất ra; không được ép bật `d_conf2d` thiếu dữ liệu.

So `matched_rules` với run gốc để đo ảnh hưởng đồng bộ gradient; so A với B để đo hai đặc trưng occ khi không có quy tắc cố định; so B với C để đo hệ số MPJPE. Không coi objective của B và C là cùng một thước đo để so trực tiếp. `per_action.json` lưu PA/MPJPE và gain so naive theo action; không coi frame hoặc hai chiều của một cặp camera là quan sát độc lập.

`--audit-weights` giữ nguyên trọng số cũ để đo khoảng cách giữa surrogate cũ, forward mới trước hậu xử lý và suy luận đầy đủ. Đây là kiểm tra lệch forward, chưa chứng minh nguyên nhân của toàn bộ lỗi validation. `--oracle-steps` tối ưu logit riêng cho từng frame/xương trên một đoạn xác định của mỗi action **train**: chỉ là nghiệm tham chiếu khả thi, không phải cận tối ưu được chứng minh, mô hình triển khai hay điểm test. Naive và oracle trong phép kiểm tra này cùng tắt stability.

Cell 7 của notebook có thể chạy cả ma trận trên prepared của `run_005_occ`, không cần tải lại mesh. Để chỉ chạy ma trận này, chạy cell 1, 2, 3 rồi cell 7 với `RUN_ABLATIONS = True`; bỏ qua các cell prepare/train 4–6. Dùng thư mục kết quả mới; không ghi đè run gốc. Checkpoint được kiểm tra lại bằng trọng số xuất ra trước khi ghi `summary.json`. Builder cũng nhúng runtime partwise hiện tại vào notebook benchmark để tùy chọn `learned_visibility_rules` được áp dụng đúng khi chạy từ bản repo trên Colab.

### Số liệu kiểm chứng ngày 27/11/2026

Nguồn: `run_005_occ` trên Drive; 178 cache khớp/visibility (37.376.041 byte), manifest, protocol và alignment gốc. Khôi phục theo đúng ratio/offset/track segments đã lưu, kiểm tra lại PA từng camera trong 0.002 mm. Không tìm lại timeline, đổi split hoặc loại thêm frame. Dữ liệu gồm 544 đoạn có hướng: 448 train (19 action, 105.794 frame theo cặp) và 96 validation (6 action, 13.410 frame theo cặp).

| Tái lập trên toàn validation | PA-MPJPE (mm) | MPJPE sequence (mm) |
|---|---:|---:|
| Naive | 86.817407 | 211.130835 |
| Trọng số best epoch 2 cũ | 85.835926 | 212.754327 |

Sai khác với giá trị không làm tròn trong log Colab dưới 0.00001 mm. File `scratch/occ_learning/reproduction.json` lưu số thực tế và tham chiếu.

Giữ nguyên trọng số cũ, đo khoảng cách Euclid của tọa độ khớp trên validation, không phải lỗi với GT:

| So sánh forward | Khoảng cách trung bình (mm/khớp) |
|---|---:|
| Surrogate cũ với suy luận trước stability | 13.766150 |
| Forward đã sửa với suy luận trước stability | 0.000252 |
| Suy luận trước và sau stability | 9.649817 |

Sai khác thành phần tọa độ lớn nhất giữa forward mới và suy luận trước stability là 0.002084 mm. Đây là bằng chứng trực tiếp rằng độ lệch forward cũ có thật và phần cổng/căn xoay đã khớp; chưa chứng minh sửa gradient sẽ cải thiện validation. Stability vẫn tạo khoảng lệch đáng kể. Chi tiết trong `scratch/occ_learning/experiments/forward_audit.json`.

Chẩn đoán trọng số tự do trên một đoạn xác định của mỗi action train (19 đoạn), 100 bước tối ưu, cùng tắt stability:

| Phương pháp trên cùng 19 đoạn train | PA-MPJPE (mm) | MPJPE (mm) |
|---|---:|---:|
| Partwise 50–50 trước các bias visibility | 62.588804 | 177.441543 |
| Naive | 60.054843 | 172.006884 |
| Logit riêng từng frame/xương, dùng GT train | 50.951434 | 169.357736 |

Tồn tại nghiệm khả thi của phép trộn tốt hơn naive trên các đoạn train được kiểm tra. Chưa chứng minh 7 đặc trưng 3D hiện có đủ dự đoán nghiệm đó, hay nghiệm sẽ tổng quát hóa. Đây không phải kết quả validation/test hoặc điểm của một mô hình triển khai. Chi tiết trong `scratch/occ_learning/experiments/oracle_train.json`.

<!-- BEGIN v4-verified-results -->
### Kết quả train/validation hoàn tất ngày 28/11/2026

Cùng prepared data, split, seed 42, learning rate 0.01 và trần 20 epoch; dừng sớm khi không cải thiện theo cấu hình gốc. Resume lượt giữ bias từ epoch 10, khôi phục cả optimizer/RNG/stale counter. Các lượt A/B/C khởi tạo zero độc lập. Cả bốn không có confidence 2D; `d_conf2d` bị vô hiệu hóa. Trong A, visibility vẫn được dùng cho căn xoay và chống tráo người; chỉ tắt hai đặc trưng occ học và các bias visibility cố định.

Điểm là trung bình validation trên 6 action, 12 khớp thân, mm. Best được chọn bằng cùng quy tắc thắng cả hai chỉ số so naive trước, sau đó xét objective của lượt đó. Mỗi bộ trọng số xuất ra đã được chấm lại từ đầu, không dùng cache validation của lúc train.

| Cấu hình | Best epoch / số epoch đã train | PA-MPJPE | MPJPE sequence | Thắng naive cả hai |
|---|---:|---:|---:|---|
| Naive | — | 86.817407 | 211.130835 | — |
| Model cũ run_005_occ | 2 / 12 | 85.835926 | 212.754327 | — |
| Đồng bộ gradient, giữ bias | 10 / 20 | 85.774599 | 212.720405 | Không |
| A: bỏ bias, không học 2 đặc trưng occ | 4 / 14 | 86.961216 | 212.807496 | Không |
| B: bỏ bias, học 2 đặc trưng occ | 2 / 12 | 86.265305 | 212.675726 | Không |
| C: như B, hệ số MPJPE = 1.0 | 2 / 12 | 86.340761 | 212.671337 | Không |

Chênh lệch dưới đây là **sau − trước**, âm nghĩa là lỗi giảm. Khoảng bootstrap là mô tả có điều kiện theo các checkpoint đã chọn: 10.000 lần lấy mẫu lại theo action, seed 42, không lấy mẫu độc lập theo frame/cặp camera và không hiệu chỉnh việc chọn mô hình.

| So sánh | ΔPA (mm) | ΔMPJPE (mm) | Khoảng bootstrap 95% ΔPA | Khoảng bootstrap 95% ΔMPJPE |
|---|---:|---:|---|---|
| Đồng bộ gradient − model cũ | -0.061327 | -0.033923 | — | — |
| B − A: thêm hai đặc trưng occ | -0.695911 | -0.131770 | [-1.355599, -0.194389] | [-0.311833, 0.043559] |
| B − giữ bias: bỏ quy tắc cố định | +0.490705 | -0.044678 | [-0.048235, 1.109178] | [-0.292202, 0.310054] |
| C − B: tăng hệ số MPJPE | +0.075456 | -0.004390 | [-0.018333, 0.219317] | [-0.092804, 0.088805] |

**Không có cấu hình nào thắng naive ở cả PA và MPJPE trung bình validation.** Các YAML đã xuất là ứng viên thí nghiệm, chưa đạt điều kiện chấp nhận ban đầu. Sửa forward giải quyết độ lệch tính toán nhưng không tạo cải thiện lớn về metric; học occ có lợi cho PA trong đối chứng A/B. Các chênh lệch ở bảng trên không thay thế kiểm chứng độc lập.

Phần stability vẫn nằm ngoài gradient: với trọng số cũ, nó làm tọa độ thay đổi trung bình 9.649817 mm/khớp. Kết quả hiện tại chưa xác định được toàn bộ nguyên nhân của hạn chế MPJPE; chưa có bằng chứng rằng thiếu confidence 2D là nguyên nhân duy nhất. Trọng số tự do dùng GT train chỉ cho thấy còn nghiệm khả thi tốt hơn trên các đoạn train đã kiểm tra.

Theo nhãn action trong manifest, cả 6 họ hành động validation đều xuất hiện ở train dưới take khác. Không suy ra danh tính người toàn cục từ nhãn HumanNN. Các khoảng bootstrap trên 6 action chỉ mô tả độ nhạy của split đang dùng, không chứng minh tổng quát hóa sang hành động/người mới.

Đã qua 35 kiểm thử trainer/ablation và 13 kiểm thử partwise. Hai notebook biên dịch được; snapshot khớp mã nguồn và builder tạo lại cùng nội dung. Chưa chạy benchmark/test độc lập coco17. Số liệu máy đọc được: `scratch/occ_learning/verification_results.json`; checkpoint, trọng số, YAML, history và từng action ở `scratch/occ_learning/experiments/<variant>/`.
<!-- END v4-verified-results -->
