# `extra_metrics.py`: độ đo theo khớp, CSV theo cặp camera, tải lên Drive, chạy ablation, quét mọi cặp camera

`extra_metrics.py` chạy đúng luồng của `run_method_comparison.py`, rồi chấm thêm N-MPJPE, 3DPCK@150, AUC, PCP bên cạnh MPJPE và PA-MPJPE, trên cùng frame, cùng mask với evaluator của repo.

**Chỉ tính 12 khớp thân** (vai, khuỷu, cổ tay, hông, gối, cổ chân, hai bên). Mũi, mắt, tai bị bỏ khỏi mọi độ đo, kể cả khi căn Procrustes của PA-MPJPE và khi tính tỉ lệ của N-MPJPE. Evaluator của repo vẫn chấm 17 khớp (`evaluation.joint_set: coco17`), nên MPJPE và PA-MPJPE ở đây **khác** `results_w*.csv`, bảng của `run_gvhmr_pipeline.py` và dòng `PA mono ...` in ra khi chạy; đừng để hai loại trong cùng một bảng. `score` vẫn tính lại MPJPE trên 17 khớp để đối chiếu với `results_w*.csv`.

CSV tạo trước thay đổi này (có cột `MPJPE:nose`) là số 17 khớp. Còn `per_frame/` trên máy thì chỉ cần chạy lại `score`, không phải chạy lại fusion.

## Mọi cặp camera của một sequence, cho notebook so sánh

`run_muc_compare.py` và `run_gvhmr_pipeline.py` chỉ ghi `results_w*.csv` (một dòng mỗi cặp, 17 khớp); `colab_fusion_metrics.ipynb` không đọc được loại này. `all_pairs_csv.py` chấm lại mọi cặp của một sequence bằng `extra_metrics.py`, từ tệp dự đoán MUC đã có (không cần GPU, không cần video), rồi gộp các camera phụ của mỗi camera chính vào một tệp `<phương pháp>_<sequence>_<cam chính>_all_<mask>.csv`:

```bash
python all_pairs_csv.py --seq 002_hugging --methods convex_l2 muc --muc-pred output_muc/predictions --masked-only --n-workers 8 --drive-hook ../WHAM_BK/wham_sheet_hook.txt --drive-name 002_hugging_muc
```

Dừng giữa chừng thì chạy lại đúng lệnh đó, cặp đã xong không chạy lại. Tên thư mục trên Drive phải kết thúc bằng `abl`, `kineo` hoặc `muc`.

Thêm `--summary` thì chỉ ghi một dòng cho mỗi (người, cặp camera, phương pháp), dùng khi chạy nhiều sequence: xem mục "Chạy mọi cặp camera" trong [kineo_baseline.md](kineo_baseline.md).

## Độ đo nào tính được theo khớp

| Độ đo | Theo khớp? | Cách tính |
|---|---|---|
| MPJPE (mm) | có | căn gốc (tâm hông) và một phép xoay cho cả camera, như evaluator của repo |
| PA-MPJPE (mm) | có | Procrustes theo từng frame trên 12 khớp thân, rồi lấy sai số từng khớp |
| N-MPJPE (mm) | có | một hệ số tỉ lệ chung cho cả frame, rồi lấy sai số từng khớp |
| 3DPCK@150 (%) | có | khớp có sai số MPJPE < 150 mm: 100, không thì 0 |
| AUC (%) | có | trung bình 3DPCK với ngưỡng 0, 5, ..., 150 mm |
| PCP (%) | **không, tính theo đốt chi** | 8 đốt (cánh tay trên/dưới, đùi, cẳng chân, trái/phải); đốt đúng khi **cả hai** đầu lệch ≤ 0,5 × chiều dài đốt của GT |

Giá trị của frame là trung bình các khớp (PCP: trung bình 8 đốt).

## Một CSV cho mỗi phương pháp và cặp camera

`score` ghi thư mục `OUT/metrics_<tên OUT>/`, mỗi tệp là một phương pháp trên một cặp camera của một sequence:

```
<phương pháp>_<sequence>_<cam chính>_<cam phụ>_<mask>.csv
convex_l2_001_mma5_cam19_cam20_masked.csv
convex_l2_use_prior_false_001_mma5_cam19_cam20_masked.csv
mono_001_mma5_cam19_cam20_masked.csv        # chỉ camera chính, không dung hợp
```

- `cam19_cam20` và `cam20_cam19` là hai tệp: camera chính đứng trước.
- `masked` và `unmasked` là hai tệp, vì số frame khác nhau.
- Ký tự `@`, `=` trong tên biến thể thành `_`. Tên đầy đủ ở cột `method`.

Mỗi dòng là một người ở một frame. **Dòng cuối (`person` = `ALL`, `frame` = `ALL`) là trung bình mọi dòng phía trên**, tức gộp mọi người và mọi frame, bằng đúng dòng `ALL` của bảng in ra.

| Cột | Ý nghĩa |
|---|---|
| `sequence, master, slave, mask, method` | cặp camera và phương pháp |
| `person, slave_track, frame` | người, track của camera phụ (track_assoc), số frame |
| `frames` | 1; ở dòng cuối là số (người, frame) đã gộp |
| `MPJPE, PA-MPJPE, N-MPJPE, 3DPCK@150, AUC, PCP` | giá trị của frame |
| `MPJPE:<khớp>`, `PA-MPJPE:<khớp>`, `N-MPJPE:<khớp>`, `3DPCK@150:<khớp>`, `AUC:<khớp>` | từng khớp, vd `MPJPE:left_knee` |
| `PCP:<đốt>` | từng đốt, vd `PCP:left_shin` |

Ở dòng cuối, `3DPCK@150:left_knee` là % frame mà khớp gối trái sai < 150 mm. Mỗi tệp có 83 cột, khoảng 0,2 MB cho 340 dòng.

`extra_metrics.csv` (bảng tổng hợp) và `extra_metrics_frames.csv` vẫn được ghi trong `OUT` như trước.

## Chạy

Chỉ chấm một lượt đã chạy (`--keep-per-frame`):

```bash
venv311/bin/python extra_metrics.py score output_assoc/001_mma5_cam19_cam20
```

Chạy phương pháp chính cùng ablation và độ nhạy, chấm, rồi đưa CSV vào một thư mục Drive bằng một lệnh:

```bash
TQDM_DISABLE=1 venv311/bin/python extra_metrics.py run --ablation --sensitivity --disable-depth-flag --drive-hook ../WHAM_BK/wham_sheet_hook.txt --drive-folder-id FOLDER_ID --brute configs/001_mma5.yml --methods convex_l2 --mask configs/identity_mask_001_mma5.json --split a1=aria01:cam19,cam20 --split a2=aria02:cam19,cam20 --out output_assoc/001_mma5_cam19_cam20_abl
```

| Tham số của `run` | Tác dụng |
|---|---|
| `--ablation` | thêm các biến thể bỏ một thành phần của convex_l2: `static_orientation=false` (căn hướng SO(3)), `use_prior=false`, `conf_2d_power=0`, `occluded_joint_weight=1.0`, `depth_outlier_weight=1.0`, `lambda_accel=0`, `smooth_root=false`, `fk_project=false`. Thiếu `convex_l2` trong `--methods` thì tự thêm |
| `--sensitivity` | thêm λ và λₒ ×1/4, ×4 |
| `--disable-depth-flag` | tắt cờ "nổ depth" của convex_l2, đúng bản AlignFuse trong bài. Ghi bản sao config vào `OUT/pipeline_nodepth.yml`; biến thể `depth_outlier_weight=1.0` trùng convex_l2 nên bị bỏ |
| `--score` | chấm ngay sau khi chạy |
| `--drive-hook TỆP` | chấm rồi tải thư mục CSV lên Drive (kéo theo `--score`) |
| `--drive-folder-id ID` | thư mục đích trên Drive: ID hoặc link `https://drive.google.com/drive/folders/...`. Thư mục CSV được tạo **bên trong** nó. Không có: thư mục gốc của web app |
| `--drive-name TÊN` | tên thư mục CSV trên Drive (mặc định `metrics_<tên OUT>`) |
| `--keep-csv` | không xoá CSV trên máy sau khi tải lên |
| `--redo` | chạy cả những cặp đã có trên Drive (mặc định bỏ qua, xem dưới) |

`score` và `upload` nhận cùng bốn tham số `--drive-hook`, `--drive-folder-id`, `--drive-name`, `--keep-csv`.

`--ablation --sensitivity --disable-depth-flag` là đúng 7 dòng ablation và 4 dòng độ nhạy của bảng trong bài:

| Dòng trong bảng | Phương pháp |
|---|---|
| AlignFuse full | `convex_l2` |
| remove both confidence priors | `convex_l2@use_prior=false` |
| remove 2D confidence | `convex_l2@conf_2d_power=0` |
| remove occlusion weights | `convex_l2@occluded_joint_weight=1.0` |
| remove static SO(3) orientation | `convex_l2@static_orientation=false` |
| remove FK projection | `convex_l2@fk_project=false` |
| remove acceleration term (λ = 0) | `convex_l2@lambda_accel=0` |
| remove root trajectory smoothing | `convex_l2@smooth_root=false` |
| λ = 0.25, λ = 4 | `convex_l2@lambda_accel=0.25`, `convex_l2@lambda_accel=4` |
| λₒ = 1, λₒ = 16 | `convex_l2@lambda_ori_accel=1`, `convex_l2@lambda_ori_accel=16` |

Không có `--disable-depth-flag` thì ablation thêm dòng thứ 8, `depth_outlier_weight=1.0`, và convex_l2 là bản có cờ depth. Accel và MBLE không nằm trong các CSV này; chúng ở cột `accel`, `mble` của `OUT/results_w*.csv` (mỗi cặp một số).

Mọi tham số khác chuyển thẳng cho `run_method_comparison.py run`. `--score` và `--drive-hook` tự thêm `--keep-per-frame`. Chạy nhiều worker thì chạy đủ các worker, rồi mới `score`.

**Dùng `--out` mới cho ablation** (vd thêm đuôi `_abl`). `run_method_comparison.py` không chạy lại cặp đã xong, nên thêm phương pháp vào thư mục cũ sẽ bị bỏ qua; `extra_metrics.py` phát hiện trường hợp này và dừng trước khi chạy.

## Tải lên Drive

Dùng cùng web app Apps Script với `wham_sheet.py`: tệp hook có `url=` (link `/exec`) và `key=`. **Không commit tệp này.**

- Các CSV vào thư mục `metrics_<tên OUT>`, nằm trong thư mục `--drive-folder-id`, hoặc trong thư mục gốc của web app (`OUTPUT_FOLDER_ID` trong Apps Script). File luôn thuộc tài khoản đã Deploy web app; thư mục đích của tài khoản khác phải chia sẻ quyền Editor cho tài khoản đó.
- Trước khi dung hợp, lệnh hỏi web app sẽ ghi vào đâu và in ra. Sai key, không mở được thư mục đích, hoặc web app bản cũ thì dừng ngay, chưa tạo gì.
- Mỗi tệp gửi xong là xoá khỏi máy; thư mục trống thì xoá luôn. Lỗi giữa chừng thì các tệp chưa gửi còn nguyên, chạy tiếp:

  ```bash
  venv311/bin/python extra_metrics.py upload output_assoc/001_mma5_cam19_cam20_abl --drive-hook ../WHAM_BK/wham_sheet_hook.txt
  ```

- Chấm lại rồi tải lại: tệp cùng tên khác dung lượng thì thay bản trên Drive (bản cũ vào thùng rác), cùng dung lượng thì không gửi lại.
- `per_frame/` và hai bảng `extra_metrics*.csv` không bị xoá; `score` tạo lại được mọi CSV từ `per_frame/`.

### Sửa web app (làm một lần)

`--drive-folder-id` và sổ cặp đã chạy cần thêm mã trong Apps Script. Thiếu thì `run` vẫn ghi được vào thư mục gốc của web app nhưng không bỏ qua cặp nào; `sweep` và `--drive-folder-id` dừng ngay từ đầu. Chỉ thêm các đoạn này, đừng dán đè cả tệp:

```js
let DEST = '';                                             // 1. thêm ngay trên  function doPost(e) {

  DEST = String(req.parent_id || '');                      // 2. thêm ngay dưới dòng  if (req.key !== KEY) return ...

    if (req.op === 'done') return out_(done_(req));        // 3. thêm ngay dưới dòng  if (req.op === 'ping') return ...

  if (DEST) return DriveApp.getFolderById(DEST);           // 4. thêm làm dòng đầu trong  function root_(gid, refresh) {
```

5\. Dán cả hàm này vào cuối tệp:

```js
// Sổ các cặp camera đã chạy (extra_metrics.py run / sweep): tệp _done_<sequence>.jsonl trong thư mục đích.
// Có req.add: ghi thêm một dòng. Không có: trả về các dòng, bỏ dòng của thư mục kết quả đã xoá.
function done_(req) {
  if (!/^[\w.-]+$/.test(String(req.name || ''))) throw new Error('tên sequence không hợp lệ: ' + req.name);
  const root = root_(req.gid), name = '_done_' + req.name + '.jsonl';
  const lock = LockService.getScriptLock();
  if (req.add) lock.waitLock(60000);  // nhiều worker cùng ghi: lần lượt từng người
  try {
    const files = [], it = root.getFilesByName(name);
    while (it.hasNext()) {
      const f = it.next();
      if (!f.isTrashed()) files.push(f);
    }
    if (req.add) {
      if (files.length) files[0].setContent(files[0].getBlob().getDataAsString() + req.add + '\n');
      else root.createFile(name, req.add + '\n', 'text/plain');
      return {ok: true};
    }
    const alive = {'': true};
    const lines = files.map(function (f) { return f.getBlob().getDataAsString(); }).join('').split('\n');
    return {ok: true, lines: lines.filter(function (line) {
      let id;
      try {
        id = String(JSON.parse(line).folder || '');
      } catch (err) {
        return false;  // dòng trống hoặc bị sửa hỏng
      }
      if (!(id in alive)) {
        try {
          alive[id] = !DriveApp.getFolderById(id).isTrashed();
        } catch (err) {
          alive[id] = false;
        }
      }
      return alive[id];
    })};
  } finally {
    if (req.add) lock.releaseLock();
  }
}
```

Lưu, rồi **Triển khai → Quản lý các bản triển khai → bút chì → Phiên bản: Phiên bản mới → Triển khai**. Link `/exec` giữ nguyên. `wham_sheet.py` không gửi `parent_id` nên chạy như cũ. Từ đó, ai có link và key đều ghi được vào mọi thư mục mà tài khoản Deploy sửa được, nên càng phải giữ kín tệp hook.

## Không chạy lại cặp đã có trên Drive

Có hai lớp, dùng cho cả `run --drive-hook` và `sweep`:

1. **Trên máy**: `results_w*.csv` trong `--out`. Chạy lại cùng lệnh thì cặp đã xong trong thư mục đó được bỏ qua.
2. **Trên Drive**: tệp `_done_<sequence>.jsonl` trong thư mục đích (`--drive-folder-id`, hoặc thư mục gốc của web app). Kết quả của một cặp lên Drive xong thì thêm một dòng. Máy nào cũng đọc sổ này trước khi chạy, nên đổi máy hay xoá `--out` vẫn không mất công chạy lại.

Một cặp chỉ được bỏ qua khi sổ có **đủ mọi người, mọi phương pháp đang yêu cầu, và cùng thiết lập**: cùng nội dung `pipeline.yml` (kể cả `--disable-depth-flag`, cách ghép người), cùng `EXT`, cùng kiểu chấm masked/unmasked và ngưỡng mask, cùng bộ khớp chấm (cặp ghi sổ khi còn chấm 17 khớp không được tính là đã xong). Đổi một trong số đó thì cặp được chạy lại.

- **Người không có track ở một trong hai camera** cũng được ghi (`none`), vì chạy lại vẫn vậy. Lỗi khác (đầy đĩa, thiếu tệp, ...) không ghi, nên lần sau được thử lại.
- **Muốn chạy lại**: xoá thư mục kết quả trên Drive (web app tự bỏ các dòng của nó), hoặc dùng `--redo`. Chỉ xoá một tệp bên trong thì sổ không biết.
- **Tạo lại mask** (`--remask`): lệnh in `WARNING ... another identity mask` nhưng vẫn bỏ qua cặp cũ; dùng `--redo` để chấm lại.
- Kết quả tải lên trước khi có sổ thì chưa được ghi. Còn `per_frame/` trên máy thì `score OUT --drive-hook TỆP` sẽ ghi bổ sung.

## Quét mọi cặp camera: `sweep`

Chuẩn bị config, dữ liệu và mask cho mọi sequence trong tệp (thêm `--seq` nếu chỉ cần vài sequence):

```bash
venv311/bin/python run_gvhmr_pipeline.py --segments configs/segments/harmony4d_full_test_segments.yml --no-run --no-ablations --no-sensitivity --no-report
```

Xem còn bao nhiêu cặp, chưa chạy gì:

```bash
venv311/bin/python extra_metrics.py sweep --segments configs/segments/harmony4d_full_test_segments.yml --disable-depth-flag --drive-hook ../WHAM_BK/wham_sheet_hook.txt --drive-folder-id FOLDER_ID --out output_assoc/sweep_alignfuse --dry-run
```

Bỏ `--dry-run`, thêm `--n-workers N` để chạy thật. Bị ngắt thì chạy lại đúng lệnh đó.

| Tham số | Tác dụng |
|---|---|
| `--segments TỆP`, `--seq TÊN ...` | các sequence cần quét; `--seq '0*_grappling2'` dùng được |
| `--n-workers N` | số cặp camera chạy cùng lúc, mỗi tiến trình một luồng tính |
| `--methods`, `--ablation`, `--sensitivity`, `--disable-depth-flag`, `--redo` | như `run`; `--methods` mặc định là `convex_l2` |
| `--no-zip` | gửi từng CSV rời thay vì một zip mỗi cặp |
| `--configs-dir` | nơi có `<seq>.yml` và `identity_mask_<seq>.json` (mặc định `configs`) |

- Mỗi cặp camera (hai chiều, mọi người) chạy, chấm, tải lên, ghi sổ rồi xoá dữ liệu từng frame trên máy. Máy chỉ giữ các bảng nhỏ trong `OUT/<sequence>/<camA>_<camB>/`, và `OUT/summary.csv` gộp các cặp đã chạy **trên máy này**.
- Trên Drive: `metrics_<tên OUT>_<sequence>/<sequence>_<camA>_<camB>.zip`, gồm các CSV như ở trên, `extra_metrics.csv` và `results_w0.csv` (có Accel, MBLE).
- Gộp zip vì hạn mức của Apps Script: 20.000 lượt gọi UrlFetch mỗi ngày với tài khoản thường, 100.000 với Workspace, mỗi tệp tải lên tốn một lượt. 39 sequence có 7.419 cặp camera: 7.419 zip, còn CSV rời là 59.352 tệp với riêng `convex_l2`, 385.788 tệp khi thêm ablation và độ nhạy.
- Nhiều máy: chia bằng `--seq`. Hai máy quét cùng sequence cùng lúc thì có thể trùng, vì sổ chỉ được đọc lúc bắt đầu.
- 5 cặp lỗi liên tiếp thì dừng. Log ở `OUT/logs/w<pid>.log`.

Test: `venv311/bin/python -m unittest discover -s tests -p "test_extra_metrics.py"`.
