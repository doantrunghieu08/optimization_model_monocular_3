# MPJPE / PA-MPJPE được tính trên frame nào? Nhiều bodyID được xử lý ra sao?

Phạm vi: code `run_method_comparison.py` và các module nó gọi, nhánh `experiment/observability-aware-trust-region`, đọc ngày 2026-12-01 (gồm cả thay đổi chưa commit).

## 1. Trả lời ngắn

- **MPJPE và PA-MPJPE không được tính trên tất cả frame của video.** Chúng chỉ được tính trên các frame thoả đủ điều kiện ở mục 3.
- `run_method_comparison.py` không tự đọc `*_person_mapping.txt`. Nó gọi pose export, fusion và evaluator. Các bước nạp WHAM đọc mapping qua `resolve_person_payload` trong `compat.py`.
- **Một người có nhiều bodyID thì các track được gộp** theo chỉ số frame tuyệt đối, không phải chỉ chọn một bodyID.
- BodyID không có trong mapping, hoặc được gán cho người khác, không được dùng cho người đang xét.

## 2. Từ mapping đến track của một người

File mapping có mỗi dòng dạng `trackID = tên người`:

- Mỗi trackID chỉ có **một nhãn cho toàn bộ thời gian tồn tại**. Không có cú pháp kiểu "id 3: frame 0–200 là aria01, 201–260 là aria02". Nếu một ID xuất hiện ở hai dòng, dòng sau ghi đè dòng trước.
- Nhiều trackID có thể cùng trỏ về một người.
- File được tìm trong đúng thư mục chứa pkl: ưu tiên `<tên pkl>_person_mapping.txt`, nếu không có thì lấy file `*person_mapping.txt` duy nhất.
- `preprocessing_data/label_persons.py` có thể tạo file này tự động. Nó **dùng GT 3D**: mỗi frame bỏ phiếu cho người có PA-MPJPE nhỏ nhất (có ngưỡng), rồi mỗi track nhận một nhãn theo đa số. Nếu đã có sẵn mapping thì script giữ nguyên, trừ khi chạy với `--overwrite`.

Gộp track (`_merge_person_tracks`):

1. Xếp các track của cùng một người theo số frame, **dài nhất đứng trước**.
2. Lấy hợp các `frame_id`.
3. Frame nào có ở nhiều track thì **track dài nhất (tính theo tổng số frame) thắng** ở frame đó. Code không so chất lượng hay độ tin cậy.
4. Frame không track nào có thì để trống, không nội suy.

2D keypoints (dùng cho AOTR và adaptive_naive) cũng được nạp qua cùng hàm này.

Nếu mapping tồn tại nhưng không có dòng nào cho người đang xét, code **không lấy người khác thay thế**. Cặp camera đó bị lỗi, và report chỉ bỏ cặp đó.

### 2b. Ghép track giữa hai camera: `association.method`

Khoá `association` trong `configs/pipeline.yml` chọn cách lấy track của P ở **slave**:

```yaml
association:
  method: oracle        # oracle | track_assoc
  store_dir: null       # null = vị trí mặc định của track-assoc
```

- **`oracle`** (mặc định, như cũ): mỗi camera lấy track của P theo mapping của chính nó. Vì cả hai mapping đều do `label_persons.py` tạo từ GT, danh tính giữa hai camera là oracle. Không có khoá này cũng là `oracle`, và kết quả cũ chạy lại vẫn ra y hệt (khoá không được tính vào `config_sha` khi là `oracle`).
- **`track_assoc`**: không dùng GT để ghép.
  - Master giữ các track của P theo mapping của master. Nhãn này chỉ dùng để chấm điểm và không đi vào fusion.
  - Track slave của track master `m` là `get_or_create({master: pkl, slave: pkl}).match(master, slave)[m]` của package [track-assoc](https://github.com/bkhnk48/track-assoc) (bản `v1.1.0`, ghi trong `requirements.txt`). Package này giải Hungarian trên xoay GVHMR (`global_orient`, `body_pose`), không dùng GT, nội tại hay ngoại tại. Repo không cài lại thuật toán này.
  - Mapping của slave **không được đọc**. Thay vào đó, `run_method_comparison.py` đặt cho pkl slave một mapping `{track slave đã ghép: nhãn của track master}` trong suốt unit (`compat.person_mapping_override`). Nhờ vậy pose export, fusion, mask và 2D đều dùng đúng track đã ghép.
  - Master có nhiều track của P thì mỗi track được ghép riêng, rồi các track slave được ghép thành một bằng cùng quy tắc "dài nhất thắng" ở trên.
  - Track master không ghép được thì slave không có track đó. Nếu P không còn track nào ở slave, unit lỗi đúng như trường hợp người không có track ở slave với `oracle`.
  - Mỗi dòng kết quả có thêm `assoc_master_tracks`, `assoc_slave_tracks`, `assoc_unmatched`. Cuối lần chạy, mỗi worker in số track master không ghép được và số unit không còn track slave.
- Tên camera là id trong config (`cam19`, `cam20`, …), không suy từ tên file. File ghép là `<store_dir>/v1/<camA>__<camB>.json`, mặc định `<sequence>/exo/track_assoc/v1/`, dùng chung với Kineo. Nếu file được tạo từ kết quả GVHMR khác, track-assoc báo `StaleAssociationError` và lần chạy dừng lại; code không tự tính lại.
- **Chấm điểm:** đầu ra fusion của P lấy GT của P, tức nhãn của track ở **master**. Ghép nhầm thì slave mang pose của người khác vào fusion, và sai số hiện ra trong độ đo. Baseline mono là pose của master, nên dùng cùng nhãn.
- **Mask:** phía master giữ nguyên. Phía slave được tính trên đúng track đã ghép: `build_identity_mask.py` ghi thêm `track_margins[pkl][track][người]` cho từng track riêng lẻ, và evaluator dùng margin của track đã ghép so với P (`identity_mask.camera2_tracks`). Mask cũ không có `track_margins` sẽ bị từ chối ở chế độ này: cần tạo lại.
- Tập frame được chấm vẫn là `F_M ∩ F_S ∩ F_GT`, với S là track slave đã ghép.
- **MUC:** `muc_baseline/jobs.py` gọi cùng hàm `track_association.assign_slave` nên view slave của mỗi cặp được cắt theo đúng track đã ghép. Nếu track đó trùng với view của một người ở camera slave thì dùng lại view ấy; nếu không thì tính thêm view `track_<id>`. Tệp cặp và `job.json` ghi vào `<pred-dir>/<seq>/track_assoc/`, tách khỏi tệp `oracle`. Mỗi tệp cặp ghi `slave_tracks`, và fusion báo lỗi nếu khác track mà bộ chấm đã ghép.

## 3. Frame nào được chấm

Đơn vị tính là **(người P, camera master, camera slave)**. Mỗi người được tính riêng. Một frame `f` được chấm cho đơn vị này khi:

| # | Điều kiện | Nơi thực hiện |
|---|---|---|
| 1 | `f` có trong track đã gộp của P ở **master** | `pose_pipeline/executor.py` |
| 2 | `f` có trong track đã gộp của P ở **slave** | `pose_pipeline/executor.py` (giao hai tập frame) |
| 3 | GT 3D của P có ở `f` (`poses3d/00001.npy` ứng với frame 0) | `evaluation_pipeline/executor.py` |
| 4 | Chỉ với bản **masked**: `f` không bị identity mask loại, ở cả master lẫn slave | `evaluation_pipeline/executor.py` |

```
F_unmasked(P, M, S) = F_M(P) ∩ F_S(P) ∩ F_GT(P)
F_masked(P, M, S)   = F_unmasked − Bad_M(P) − Bad_S(P)
```

Hệ quả:

- Frame mà **master thấy P nhưng slave không thấy** cũng không được chấm, kể cả với mono (WHAM gốc). Mono và mọi phương pháp được chấm trên cùng tập frame.
- Vì vậy mono MPJPE của cùng một camera master có thể khác nhau khi đổi slave.
- Frame mà fusion rơi về fallback **vẫn được chấm**.
- Sai số chỉ lấy từ **pose của master** (`*_cam1.csv`).

**Identity mask** (`build_identity_mask.py`): tính trên track đã gộp, theo từng camera, người và frame:
`margin = PA(pose, GT của P) − min PA(pose, GT người khác)`. Frame bị loại khi `margin > 10 mm`. Frame không có GT của người khác thì không có margin, nên không bị loại. Mask chỉ tác động đến phần chấm; fusion vẫn chạy trên cả các frame đó.

## 4. Ví dụ đã chạy qua đúng code gộp track

Dữ liệu giả lập, gọi hàm thật `resolve_person_payload`; phép giao frame được làm lại giống pose export. Giả sử GT có đủ mọi frame và chưa áp mask.

| Camera | Mapping | Frame của từng track |
|---|---|---|
| cam1 | 1, 5, 7 = aria01 | id1: 0–99; id5: 150–299; id7: 90–119 |
| cam1 | 2 = aria02 | id2: 50–249 |
| cam2 | 3 = aria01 | id3: 30–199 |
| cam2 | 4 = aria02 | id4: 0–299 |

(cam1 còn có id9 không nằm trong mapping, nên bị bỏ qua.)

Kết quả gộp:

- **aria01, cam1:** 270 frame, gồm id1 100 frame (0–99), id7 20 frame (100–119), id5 150 frame (150–299). Đoạn 90–99 có cả id1 và id7; id1 thắng vì dài hơn. Đoạn 120–149 trống.
- **aria01, cặp cam1–cam2:** **140 frame**, gồm 30–119 và 150–199.
- **aria02, cặp cam1–cam2:** **200 frame**, gồm 50–249.

Với câu hỏi "người A xuất hiện từ X đến Y, người B từ Z đến T": **hai khoảng này không cần trùng nhau.** A và B là hai đơn vị độc lập. Sự có mặt của B không quyết định A được chấm ở frame nào; B chỉ liên quan khi tính mask (cần GT của người khác).

Nếu một camera không có frame chung nào với camera kia cho P, cặp đó báo lỗi `Camera tracks have no overlapping frame_ids`.

## 5. Cách lấy trung bình

1. **Mỗi frame:** trung bình sai số trên các khớp mà GT và mọi mô-đun được chấm (posed, fused…) đều có.
2. **Mỗi cặp:** trung bình trên các frame được chấm.
3. **Sequence:** trung bình **không trọng số theo số frame** trên các đơn vị (người, master, slave). Cặp có 10 frame nặng bằng cặp có 1000 frame.
4. **GỘP:** trung bình phẳng trên mọi cặp của mọi sequence. **MACRO:** mỗi sequence một trọng số bằng nhau.

Report chỉ dùng các cặp có đủ cả `aotr`, `naive` và `adaptive_naive`. Với MPJPE, report còn bỏ các master có MPJPE mono lớn hơn 3 lần trung vị của sequence.

## 6. Những điểm cần lưu ý khi viết bài

1. **Frame bị đứt quãng được coi là liền nhau khi làm mượt.** Pose export đánh số lại các frame chung thành 1..N. Bộ làm mượt `postprocess_aotr_3d` (Savitzky–Golay và ràng buộc gia tốc) không nhận `frame_id`, nên trong ví dụ trên frame 119 và 150 bị xử lý như hai frame kề nhau. Nó áp cho AOTR và cho baseline nào bật `use_aotr_stability`. Phần "frame trước" trong fusion cũng lấy theo thứ tự danh sách. **Chưa đo ảnh hưởng của việc này đến số liệu.** Riêng độ đo ACCEL chỉ dùng các bộ ba frame có `frame_id` liên tiếp (sau mask).
2. **Quy tắc "track dài nhất thắng"** có thể chọn nhầm khi hai track chồng frame và track dài đang bám sai người. Ở bản masked, mask loại được các frame lệch quá 10 mm; bản unmasked thì giữ.
3. **Gán danh tính có dùng GT** (nếu mapping do `label_persons.py` tạo hoặc được sửa bằng mắt theo người thật). Với `association.method: oracle`, cần nêu là oracle assignment, kể cả với bản unmasked. Với `track_assoc`, việc ghép giữa hai camera không dùng GT; chỉ nhãn của master (để chọn GT khi chấm) còn dùng GT.
4. **Số frame tracker bỏ sót** chưa có trong kết quả cũ. Cần chạy lại bằng runner mới để có `coverage.json`.
5. **Nghi vấn lỗi ở `configs/identity_mask_005_sword3.json`:** file chỉ có một khoá `wham_output`, với aria01 có 596 frame và aria02 có 0 frame. Mask được tra theo tên pkl, nên nếu nhiều camera cùng tên `wham_output.pkl` thì chúng ghi đè lên nhau, và margin của một camera bị áp cho mọi camera. `configs/pipeline.yml` đang liệt kê file này. 005_sword3 **không nằm trong** 9 sequence của `report_all.txt`. Nên đổi tên pkl theo từng camera và tạo lại mask trước khi dùng sequence này.
6. Trong 9 sequence của report, chỉ mask của 001_mma5, 001_sword3 và 002_mma5 có trên máy này, mỗi file 20 khoá. Mask của 6 sequence còn lại không có ở đây nên **chưa kiểm tra được**.

## 7. Câu mẫu cho phần Protocol

> Errors are computed per (subject, master view, slave view). Track-to-subject assignment is given (oracle); fragments assigned to the same subject are merged by video frame index, the longest fragment taking precedence where fragments overlap. A frame is evaluated only if the subject is tracked in both views and has 3D ground truth. In the masked protocol we additionally discard frames in which the tracked pose of either view is closer to another subject than to the assigned one by more than 10 mm PA-MPJPE. All methods, including the monocular baseline, are scored on the identical frame set. Per-pair means are averaged with equal weight per pair.
