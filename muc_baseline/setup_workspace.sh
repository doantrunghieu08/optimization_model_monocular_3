#!/usr/bin/env bash
# Chuẩn bị workspace GPU cho MUC, một lần. Volume (mount ở WS, mặc định /workspace) đã có MUC_BK/ và
# miniconda3/envs/muc; repo này được clone lên cùng volume:
#   cd /workspace && git clone -b aotr/gvhmr_run_compare <url repo> optimization_model_monocular_3
#   cd optimization_model_monocular_3 && bash muc_baseline/setup_workspace.sh /workspace
# Làm:
#   1. venv311 của repo = env conda python 3.11 (nằm trên volume nên không phụ thuộc python của image) + requirements
#   2. env muc: numpy 1.23.5 (numpy 2 không chạy với torch 1.12) + trimesh (cho --muc-selftest)
#   3. kiểm tra các tệp không có trong git mà bộ chấm cần (models/SMPL_NEUTRAL.pkl): thiếu thì tự chép lên
#   4. muc_baseline/infer.py --check (MUC_BK, checkpoint, deftrafo, numpy)
# Chạy lại được: bước đã xong thì bỏ qua.
set -euo pipefail
WS=${1:-/workspace}
REPO=$(cd "$(dirname "$0")/.." && pwd)
CONDA=${CONDA:-$WS/miniconda3/bin/conda}
MUC_PY=${MUC_PYTHON:-$WS/miniconda3/envs/muc/bin/python}
MUC_ROOT=${MUC_ROOT:-$WS/MUC_BK}

echo "== repo $REPO, workspace $WS"
[ -x "$CONDA" ] || { echo "không thấy conda ở $CONDA (đặt biến CONDA=...)"; exit 2; }
[ -x "$MUC_PY" ] || { echo "không thấy python của env muc ở $MUC_PY (đặt biến MUC_PYTHON=...)"; exit 2; }
[ -d "$MUC_ROOT" ] || { echo "không thấy MUC_BK ở $MUC_ROOT (đặt biến MUC_ROOT=...)"; exit 2; }

echo "== 1. venv311 (conda, python 3.11)"
if [ -x "$REPO/venv311/bin/python" ]; then
  echo "   đã có $("$REPO/venv311/bin/python" --version 2>&1)"
else
  # conda-forge: kênh defaults đòi chấp nhận điều khoản khi chạy không tương tác
  "$CONDA" create -y -p "$REPO/venv311" -c conda-forge --override-channels python=3.11 pip
fi
"$REPO/venv311/bin/python" -m pip install -q -r "$REPO/requirements.txt"

echo "== 2. env muc: numpy<2, trimesh"
"$MUC_PY" -m pip install -q "numpy==1.23.5" trimesh

echo "== 3. tệp không có trong git"
missing=0
for f in models/SMPL_NEUTRAL.pkl models/J_regressor_body25_extended.npy; do
  if [ -e "$REPO/$f" ]; then echo "   có $f"; else echo "   THIẾU $f (chép từ workspace CPU, vd qua S3)"; missing=1; fi
done

echo "== 4. kiểm tra MUC"
"$MUC_PY" "$REPO/muc_baseline/infer.py" --check --muc-root "$MUC_ROOT"

echo "== xong. Thử: venv311/bin/python run_muc_compare.py --segments <tệp segments> --seq 013_grappling2 --smoke \\"
echo "       --muc-selftest 4 --muc-videos <bảng video> (hoặc --muc-video-dir <thư mục video>)"
exit $missing
