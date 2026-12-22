(
MUC_PY=~/miniconda3/envs/muc/bin/python
MUC_ROOT=../MUC_BK
MUC_VIDEO=configs/harmony4D-test.xlsx
SEGMENTS=configs/segments/harmony4d_full_test_segments.yml
# Kineo thêm một bản cố định tiêu cự = KINEO_FOCAL x đường chéo ảnh, ở thư mục ..._f<số>_kineo; bản mặc định giữ nguyên (docs/kineo_baseline.md).
# KINEO_FOCAL=0.45 bash run_all_at_once.sh: đổi giá trị; KINEO_FOCAL= bash run_all_at_once.sh: chỉ chạy bản mặc định.
KINEO_FOCAL=${KINEO_FOCAL-0.4}
loi=""
chuan_bi() {
  # mask cũ (trước 12-20, vài tệp nằm trong git) không có track_margins: track_assoc không chấm được -> tạo lại
  if [ -f "configs/$1.yml" ] && grep -qs '"track_margins"' "configs/identity_mask_$1.json"; then return 0; fi
  echo "===== $1: tải dữ liệu, gán nhãn, tạo mặt nạ"
  venv311/bin/python run_gvhmr_pipeline.py --segments "$SEGMENTS" --seq "$1" --methods convex_l2 --no-run --no-ext --remask --no-ablations --no-sensitivity --no-report --download-tries 3
}
tinh_muc() {
  venv311/bin/python - "$MUC_PY" "$MUC_ROOT" "$MUC_VIDEO" "$1" "$2" "$3" <<'PY'
import json, subprocess, sys, yaml
from pathlib import Path
from muc_baseline.jobs import build_job
py, root, video, seq, *cams = sys.argv[1:]
c = yaml.safe_load(open(f"configs/{seq}.yml"))
for g in c["segments"]:
    g["cameras"] = [x for x in g["cameras"] if x["id"] in cams]
cfg = Path("output_assoc") / f"muc_{seq}_{'_'.join(cams)}.yml"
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
  TQDM_DISABLE=1 venv311/bin/python extra_metrics.py run "$@" --disable-depth-flag --drive-hook ../WHAM_BK/wham_sheet_hook.txt --brute "configs/$s.yml" --segments "${s}_aria01" --mask "configs/identity_mask_$s.json" --split "a1=aria01:$a,$b" --split "a2=aria02:$a,$b" --out "output_assoc/${s}_${a}_${b}_$loai" || loi="$loi $s/$loai"
}
cap() {
  if ! chuan_bi "$1"; then loi="$loi $1/chuan_bi"; return; fi
  chay "$1" "$2" "$3" abl --ablation --sensitivity --methods convex_l2
  chay "$1" "$2" "$3" kineo --methods convex_l2 kineo --kineo-repo ../kineo-BK
  if [ -n "$KINEO_FOCAL" ]; then chay "$1" "$2" "$3" "f${KINEO_FOCAL}_kineo" --methods convex_l2 "kineo@camera_init=false,focal=$KINEO_FOCAL" --kineo-repo ../kineo-BK; fi
  chay "$1" "$2" "$3" muc --methods convex_l2 muc --muc-pred output_muc/predictions
}
cap 002_hugging cam08 cam14
cap 004_sword3 cam02 cam09
cap 010_ballroom2 cam07 cam11
echo "===== XONG. Lần chạy lỗi:${loi:- không có}"
)
