(
MUC_PY=~/miniconda3/envs/muc/bin/python
MUC_ROOT=../MUC_BK
MUC_VIDEO=configs/harmony4D-test.xlsx
SEGMENTS=configs/segments/harmony4d_full_test_segments.yml
# FOCAL=0.4 bash run_all_at_once.sh   Kineo cố định tiêu cự = 0.4 x đường chéo ảnh (docs/kineo_baseline.md)
# bash run_all_at_once.sh             Kineo mặc định (tự ước lượng tiêu cự); kết quả nằm ở thư mục khác, không lẫn
# SEQ="001_mma5 002_hugging" ...      phân tích đầy đủ (abl, kineo, muc) MỌI cặp camera của các sequence này, mỗi cặp một
#                                     thư mục metrics_<seq>_<camA>_<camB>_<loại> trên Drive; không đặt = 3 cặp + bảng gộp 39 sequence
# LOAI="abl kineo"                    đi với SEQ: chỉ làm các loại này
# CAMS="cam03 cam09"                  đi với SEQ: chỉ các cặp giữa những camera này (vd để chạy thử một cặp)
# WORKERS=8                           số cặp camera chạy cùng lúc
FOCAL=${FOCAL-${KINEO_FOCAL-}}
WORKERS=${WORKERS:-8}
LOAI=${LOAI:-abl kineo muc}
for l in $LOAI; do case "$l" in abl|kineo|muc) ;; *) echo "LOAI sai: $l (abl, kineo, muc)"; exit 1;; esac; done
HOOK=../WHAM_BK/wham_sheet_hook.txt
KINEO=kineo
DUOI=kineo
if [ -n "$FOCAL" ]; then KINEO="kineo@camera_init=false,focal=$FOCAL"; DUOI="f${FOCAL}_kineo"; fi
TAT_CA="output_assoc/${DUOI}_tat_ca_cap"
echo "===== Kineo: $KINEO"
venv311/bin/python - "$KINEO" <<'PY' || exit 1
import sys
import kineo_baseline
from run_method_comparison import parse_method
try:
    kineo_baseline.settings_of(parse_method(sys.argv[1])[1])
except ValueError as e:
    sys.exit(f"FOCAL sai: {e}")
PY
loi=""
chuan_bi() {
  # mask cũ (trước 12-20, vài tệp nằm trong git) không có track_margins: track_assoc không chấm được -> tạo lại
  if [ -f "configs/$1.yml" ] && grep -qs '"track_margins"' "configs/identity_mask_$1.json"; then return 0; fi
  echo "===== $1: tải dữ liệu, gán nhãn, tạo mặt nạ"
  venv311/bin/python run_gvhmr_pipeline.py --segments "$SEGMENTS" --seq "$1" --methods convex_l2 --no-run --no-ext --remask --no-ablations --no-sensitivity --no-report --download-tries 3
}
tinh_muc() {
  venv311/bin/python - "$MUC_PY" "$MUC_ROOT" "$MUC_VIDEO" "$@" <<'PY'
import json, subprocess, sys, yaml
from pathlib import Path
from muc_baseline.jobs import build_job
py, root, video, seq, *cams = sys.argv[1:]   # không có camera nào: mọi camera, mỗi video chỉ tải một lần
c = yaml.safe_load(open(f"configs/{seq}.yml"))
for g in c["segments"]:
    g["cameras"] = [x for x in g["cameras"] if not cams or x["id"] in cams]
co = {g["target_person"] for g in c["segments"]}   # 002_hugging chỉ khai báo aria01, nhưng chấm cả hai người
c["segments"] += [{**c["segments"][0], "name": f"{seq}_{p}", "target_person": p} for p in ("aria01", "aria02") if p not in co]
cfg = Path("output_assoc") / f"muc_{seq}_{'_'.join(cams) or 'moi_cam'}.yml"
cfg.parent.mkdir(exist_ok=True)
cfg.write_text(yaml.safe_dump(c))
def viec(tai):
    st, msg, job = build_job(cfg, "output_muc/predictions", "inputs/drive_gvhmr", video, download=tai)
    print("MUC:", msg, flush=True)
    return st, job
st, job = viec(True)
if st == "ready":
    subprocess.run([py, "muc_baseline/infer.py", "--muc-root", root, "--job", str(job)], check=True)
    for v in json.loads(Path(job).read_text())["downloaded_videos"]:
        Path(v).unlink(missing_ok=True)
    st, job = viec(False)
sys.exit(st != "done")
PY
}
chay() {
  s=$1; a=$2; b=$3; loai=$4; shift 4
  echo "===== $s $a $b $loai"
  if [ "$loai" = muc ] && ! tinh_muc "$s" "$a" "$b"; then loi="$loi $s/muc"; return; fi
  TQDM_DISABLE=1 venv311/bin/python extra_metrics.py run "$@" --disable-depth-flag --drive-hook "$HOOK" --brute "configs/$s.yml" --segments "${s}_aria01" --mask "configs/identity_mask_$s.json" --split "a1=aria01:$a,$b" --split "a2=aria02:$a,$b" --out "output_assoc/${s}_${a}_${b}_$loai" || loi="$loi $s/$loai"
}
cap() {
  if ! chuan_bi "$1"; then loi="$loi $1/chuan_bi"; return; fi
  chay "$1" "$2" "$3" abl --ablation --sensitivity --methods convex_l2
  chay "$1" "$2" "$3" "$DUOI" --methods convex_l2 "$KINEO" --kineo-repo ../kineo-BK
  chay "$1" "$2" "$3" muc --methods convex_l2 muc --muc-pred output_muc/predictions
}
# Mọi cặp camera của một sequence: mono, AlignFuse, Kineo (có mặt nạ). Dừng giữa chừng thì chạy lại đúng lệnh, cặp đã
# xong được bỏ qua. Bảng gộp mọi sequence đã xong được gửi lên Drive sau mỗi sequence.
moi_cap() {
  if ! chuan_bi "$1"; then loi="$loi $1/chuan_bi"; return; fi
  echo "===== $1: mọi cặp camera, $DUOI"
  if ! venv311/bin/python all_pairs_csv.py --seq "$1" --segments "$SEGMENTS" --methods convex_l2 "$KINEO" --kineo-repo ../kineo-BK --masked-only --summary --n-workers "$WORKERS" --out "$TAT_CA/$1"; then loi="$loi $1/moi_cap"; return; fi
  venv311/bin/python all_pairs_csv.py total "$TAT_CA" --drive-hook "$HOOK" || loi="$loi $1/tong_hop"
}
# SEQ: như cap, nhưng cho mọi cặp camera, WORKERS cặp cùng lúc. Chạy lại đúng lệnh thì bỏ qua cặp đã lên Drive. Bảng gộp
# các sequence đã xong: thư mục <loại>_moi_cap trên Drive.
moi_thu_muc() {
  s=$1; d=$2; shift 2
  echo "===== $s: mọi cặp camera, $d"
  venv311/bin/python all_pairs_csv.py --seq "$s" --segments "$SEGMENTS" "$@" --folders "$d" ${CAMS:+--cams $CAMS} --drive-hook "$HOOK" --n-workers "$WORKERS" --out "output_assoc/${d}_moi_cap/$s" || loi="$loi $s/$d"
  venv311/bin/python all_pairs_csv.py total "output_assoc/${d}_moi_cap" --drive-hook "$HOOK" || loi="$loi $s/$d/tong_hop"
}
day_du() {
  if ! chuan_bi "$1"; then loi="$loi $1/chuan_bi"; return; fi
  for l in $LOAI; do
    case "$l" in
      abl) moi_thu_muc "$1" abl --ablation --sensitivity --methods convex_l2;;
      kineo) moi_thu_muc "$1" "$DUOI" --methods convex_l2 "$KINEO" --kineo-repo ../kineo-BK;;
      muc) if tinh_muc "$1" $CAMS; then moi_thu_muc "$1" muc --methods convex_l2 muc --muc-pred output_muc/predictions; else loi="$loi $1/muc"; fi;;
    esac
  done
}
if [ -n "$SEQ" ]; then
  for s_moi in $SEQ; do day_du "$s_moi"; done
else
  cap 002_hugging cam08 cam14
  cap 004_sword3 cam02 cam09
  cap 010_ballroom2 cam07 cam11
  TAT=$(venv311/bin/python -c 'import sys; from preprocessing_data.segments import load_segments; print(*load_segments(sys.argv[1])[0])' "$SEGMENTS") || exit 1
  for s_moi in $TAT; do moi_cap "$s_moi"; done
fi
echo "===== XONG. Lần chạy lỗi:${loi:- không có}"
)
