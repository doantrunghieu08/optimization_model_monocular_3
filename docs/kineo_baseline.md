# Chạy method `kineo` cùng các phương pháp khác

`kineo` lấy pose 3D của [Kineo](https://github.com/bkhnk48/kineo-BK) (hiệu chỉnh 2 camera rồi tam giác hoá keypoint 2D của GVHMR) và chấm bằng đúng evaluator, đúng frame, đúng mask như `convex_l2`. Đầu vào giống các phương pháp khác: kết quả GVHMR và keypoint 2D. Không dùng GT, không dùng nội tại/ngoại tại thật; tỉ lệ mét lấy từ độ sâu của GVHMR.

## Điều kiện

- `association.method: track_assoc` trong `configs/pipeline.yml` (đang là mặc định của nhánh này).
- Cạnh pkl của mỗi camera có `keypoints_2d_<track>.npz` (GVHMR đã xuất sẵn). Không cần video.
- Mask có margin theo từng track. Mask cũ báo `has no per-track margins`; tạo lại bằng:

  ```bash
  venv311/bin/python build_identity_mask.py configs/001_mma5.yml configs/identity_mask_001_mma5.json
  ```

- Kineo chỉ cài được trên **Linux hoặc Windows**, không có bản macOS. Chạy bằng CPU, không cần GPU, không tải checkpoint.

## Cách 1: máy chạy được Kineo (Linux, RunPod, Windows)

Cài một lần:

```bash
curl -fsSL https://pixi.sh/install.sh | bash
git clone -b fix/moge-hf-repo-moved https://github.com/bkhnk48/kineo-BK.git ../kineo-BK
```

Thêm `kineo` vào `--methods` và thêm `--kineo-repo`:

```bash
TQDM_DISABLE=1 venv311/bin/python extra_metrics.py run --brute configs/001_mma5.yml --methods convex_l2 kineo --kineo-repo ../kineo-BK --mask configs/identity_mask_001_mma5.json --split a1=aria01:cam19,cam20 --split a2=aria02:cam19,cam20 --out output_assoc/001_mma5_cam19_cam20_kineo --keep-per-frame
venv311/bin/python extra_metrics.py score output_assoc/001_mma5_cam19_cam20_kineo
```

Trước khi dung hợp, Kineo chạy một lần cho mỗi cặp **có thứ tự** (cam19→cam20 và cam20→cam19), mỗi lần cho ra cả hai người. Kết quả nằm trong `output_kineo/predictions/` và được dùng lại ở lần sau. Lần đầu `pixi` tự cài môi trường `gvhmr` của Kineo (tải khoảng 0,6 GB, chỉ dùng CPU) nên lâu hơn.

## Cách 2: máy không chạy được Kineo (macOS)

Trên máy Linux/Windows có Kineo, chạy hai thứ tự. Thư mục `gvhmr/` theo cấu trúc trong [README_GVHMR_PAIR.md](https://github.com/bkhnk48/kineo-BK/blob/fix/moge-hf-repo-moved/README_GVHMR_PAIR.md):

```bash
pixi run kineo-offline-gvhmr --config-file configs/demo/offline/gvhmr_keypoints_cpu_unmasked_npz.yaml --gvhmr-dir ./001_mma5/gvhmr --sequence-name 001_mma5_cam19_cam20 --target-fps 20 --shared-intrinsics --gvhmr-camera-init ./001_mma5/videos/cam19.mp4 ./001_mma5/videos/cam20.mp4
pixi run kineo-offline-gvhmr --config-file configs/demo/offline/gvhmr_keypoints_cpu_unmasked_npz.yaml --gvhmr-dir ./001_mma5/gvhmr --sequence-name 001_mma5_cam20_cam19 --target-fps 20 --shared-intrinsics --gvhmr-camera-init ./001_mma5/videos/cam20.mp4 ./001_mma5/videos/cam19.mp4
```

Chép hai file `outputs/infer_gvhmr_keypoints/offline_demo/pose3d/001_mma5_*.npz` vào `output_kineo/predictions/` của repo này, rồi chạy lệnh ở cách 1 **không có** `--kineo-repo`. Tên file phải là `<sequence>_<master>_<slave>.npz` và tên video/thư mục phải là id camera (`cam19`, `cam20`).

## Tham số

| Tham số | Ý nghĩa |
|---|---|
| `--methods ... kineo` | Chấm thêm Kineo. |
| `--kineo-repo DIR` | Thư mục kineo-BK. Có thì file còn thiếu hoặc đã cũ được tự tính. Không có thì file phải có sẵn. |
| `--kineo-pred DIR` | Nơi để file của Kineo. Mặc định `output_kineo/predictions`. |
| `kineo@camera_init=false` | Tắt việc khởi tạo camera từ 3D của GVHMR (`--gvhmr-camera-init` của Kineo). Mặc định bật. |
| `kineo@shared_intrinsics=false` | Mỗi camera một tiêu cự. Mặc định chung một tiêu cự. |
| `kineo@camera_init=false,focal=0.4` | Cố định tiêu cự = 0,4 × đường chéo ảnh, không để Kineo tự tinh chỉnh. Phải đi cùng `camera_init=false`. Mặc định Kineo xuất phát từ 1,0 rồi tự ước lượng. |

File do `--kineo-repo` tạo ra ghi kèm hash của đầu vào GVHMR và commit của Kineo: đổi một trong hai thì file được tính lại. File chép tay không có thông tin này: chạy lại GVHMR thì phải tự tính lại.

### Cố định tiêu cự (`focal`)

Với 2 camera, Kineo ước lượng tiêu cự không ổn định (khoảng 1700 đến 5200 px tuỳ cặp, trong khi các camera Harmony4D cùng loại). Đặt biến `FOCAL` thì mọi lần chạy Kineo trong `run_all_at_once.sh` dùng tiêu cự đó:

```bash
FOCAL=0.4 bash run_all_at_once.sh
```

Không đặt `FOCAL` thì chạy Kineo mặc định. Hai loại nằm ở thư mục khác nhau (`..._f0.4_kineo` và `..._kineo`) và file của Kineo có tên khác nhau (`__camera_init-False__focal-0.4`), nên chạy cả hai không lẫn vào nhau.

Thử ngày 22-12-2026 (12 khớp, có mask, so với bản mặc định):

| Tập | Mặc định, MPJPE / PA | `focal=0.4` | Số cặp tốt hơn |
|---|---|---|---|
| 20 cặp grappling2 tập train | 145,7 / 88,7 | 114,9 / 83,7 | 18/20 |
| 5 cặp test đã so trước đó | 113,7 / 69,0 | 261,0 / 92,3 | 2/5 |
| 14 cặp test khác (001_mma5, 043_grappling2, 002_hugging) | 169,9 / 91,8 | 1176 / 91,5 (bị một cặp hỏng kéo lên) | 10/14 |

- Không ổn định: ở 7/19 cặp test kết quả xấu đi, có cặp hỏng hẳn (043 cam04/cam16 lên 15.590 mm). Báo cáo thì để thành dòng riêng cạnh bản mặc định và tính cả các cặp hỏng, không chọn bản tốt hơn cho từng cặp.
- Ở cặp kém ổn định, lượt tối ưu cuối của Kineo có hai lời giải và thay đổi rất nhỏ cũng làm nó nhảy sang lời giải kia: 001_mma5 cam19 → cam20, tiêu cự lệch 0,0001 px đủ đổi 3D khoảng 1,26 m (MPJPE 107 mm ở lời giải này). Cùng một máy thì chạy lại ra đúng số cũ, nhưng máy khác hoặc bản torch khác có thể ra số khác.
- 0,4 trùng với tiêu cự thật của camera (khoảng 1765 px), nên phải ghi rõ cách chọn: trên 20 cặp train, 3D của Kineo khớp với 3D của GVHMR nhất ở 0,4 (so 0,3 đến 0,8), không dùng GT hay calib thật.
- Chỉ `camera_init=false`, không có `focal`, thì kém hẳn (446 mm trên tập train).

## Chạy mọi cặp camera với `run_all_at_once.sh`

**Có `SEQ`: phân tích đầy đủ.** Mỗi cặp camera của các sequence đó có ba thư mục trên Drive, giống các cặp đã chọn: `metrics_<seq>_<camA>_<camB>_abl` (ablation, độ nhạy), `..._f0.4_kineo`, `..._muc`.

```bash
FOCAL=0.4 SEQ="002_hugging 001_mma5" bash run_all_at_once.sh
```

**Không có `SEQ`:** 3 cặp đã chọn, rồi bảng gộp mono, AlignFuse, Kineo (có mặt nạ) cho mọi cặp của 39 sequence. Phần này không có CSV từng frame.

| Biến | Ý nghĩa |
|---|---|
| `FOCAL=0.4` | Tiêu cự cố định của Kineo; không đặt = Kineo mặc định, thư mục có đuôi `_kineo`. |
| `SEQ="..."` | Các sequence cần phân tích đầy đủ. |
| `LOAI="abl kineo"` | Đi với `SEQ`: chỉ làm các loại này (mặc định `abl kineo muc`). |
| `CAMS="cam03 cam09"` | Đi với `SEQ`: chỉ các cặp giữa những camera này, vd để chạy thử một cặp. Lần chạy đủ sau đó bỏ qua cặp đã xong. |
| `WORKERS=8` | Số cặp camera chạy cùng lúc. |

- Với `SEQ`, bảng gộp nằm ở thư mục `abl_moi_cap`, `f0.4_kineo_moi_cap`, `muc_moi_cap` trên Drive (`tong_hop.csv`, `units.csv`), cập nhật sau mỗi sequence. Không có `SEQ` thì ở `f0.4_kineo_tat_ca_cap`.
- Mỗi cặp có 76 CSV, khoảng 15 đến 45 MB. Web app hết hạn mức trong ngày (`Service invoked too many times for one day: urlfetch`) thì lệnh vẫn tính tiếp các cặp còn lại, CSV chưa gửi nằm trên máy; hôm sau chạy lại đúng lệnh cũ, lệnh chỉ gửi tiếp.
- Cặp đã làm bằng `extra_metrics.py run` trên cùng máy (cùng `output_assoc/<seq>_<camA>_<camB>_<loại>`, cùng thiết lập, 12 khớp) không chạy lại.
- MUC tính một lần cho cả sequence (cần GPU, tải video của mọi camera rồi xoá). Dự đoán đã có trong `output_muc/predictions` thì dùng lại.
- Kineo không ra kết quả ở một đơn vị thì mono và AlignFuse của đơn vị đó vẫn được giữ. Bảng gộp chỉ tính các đơn vị mà **mọi** phương pháp đều có, và cột `lost` đếm số đơn vị Kineo hỏng. Báo cáo phải kèm số này.
- Một lần chạy Kineo quá 15 phút (`TIMEOUT_S`) thì bị dừng và tính là hỏng.
- Dừng giữa chừng thì chạy lại đúng lệnh cũ: cặp đã xong được bỏ qua, cặp Kineo hỏng được thử lại.
- Nếu 5 cặp đầu tiên của một sequence đều hỏng (không kể lỗi Drive từ chối nhận tệp) thì sequence đó dừng, vì thường là lỗi cài đặt.

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| `already holds ... finished unit(s) without ['kineo']` | `--out` đã có kết quả chạy không có kineo. Dùng `--out` khác, hoặc thêm `--fresh` để chạy lại mọi phương pháp (CSV cũ được chuyển vào `<out>/old/`). |
| `Kineo file(s) cannot be used` | Thiếu file hoặc file cũ: thêm `--kineo-repo`, hoặc làm theo cách 2. |
| `Kineo failed (exit code ...)` | Các dòng cuối của log được in ngay bên dưới; log đầy đủ là file `.log` trong `output_kineo/predictions/`. Kineo hỏng ở mọi cặp thì chương trình dừng luôn; hỏng ở một vài cặp thì các cặp đó thành dòng lỗi. Sửa xong chạy lại đúng lệnh cũ, không cần `--fresh`. |
| Log của Kineo có `Failed to build sam2` | Bản kineo-BK quá cũ, còn cài cả môi trường đầy đủ. Chạy `git pull` trong kineo-BK rồi chạy lại. |
| `NOT SCORED: ...` khi chạy `score` | Cặp đó bị lỗi lúc `run`, không có trong bảng. Lý do in ngay sau đó, chi tiết trong `<out>/errors.log`. |
| `no Kineo 3D for N of M frames` | Có frame mà track đã ghép không có ở cả hai camera. Cặp đó báo lỗi thay vì bỏ frame, vì bỏ thì các phương pháp không còn chấm trên cùng tập frame. |

## Lưu ý khi đọc kết quả

- Kineo chỉ có 17 khớp COCO, không có xương chậu, cổ, bàn tay. Evaluator chấm trên COCO-17 nên không ảnh hưởng.
- Các phương pháp khác lấy khớp từ thân SMPL; Kineo tam giác hoá từng khớp, không ràng buộc độ dài xương, nên MBLE thường cao hơn.
- Code: `kineo_baseline.py` (chạy Kineo, quản lý file), `fusion_pipeline/kineo.py` (đọc vào pipeline), test: `tests/test_kineo_baseline.py`.
