#!/usr/bin/env bash
# RunPod one-step setup + launcher: max pod vCPUs minus 1 core reserved for CSV/OS.
# Usage:
#   bash runpod.sh setup
#   bash runpod.sh gvhmr --segments configs/segments/harmony4d_test_segments.yml --stop-pod
#   bash runpod.sh drive configs/gvhmr_test/*.yml --methods convex_l2 naive --cleanup
set -euo pipefail

REPO=$(cd "$(dirname "$0")" && pwd)
cd "$REPO"

MODE=${1:-setup}
[ $# -gt 0 ] && shift

RESERVE_CORES=${RESERVE_CORES:-1}
GB_PER_WORKER=${GB_PER_WORKER:-1.5}
SMPL_NEUTRAL_FILE_ID=${SMPL_NEUTRAL_FILE_ID:-1xblXsbK1rTSn5cG934cDhRFB0Apn64Ll}

# ponytail: keep venv on local container disk (/root) so worker imports avoid slow MooseFS network volumes
BASE_PY=$(command -v python3 || command -v python)
if [ -n "${VENV_DIR:-}" ]; then
  TARGET_VENV="$VENV_DIR"
elif [ -w /root ]; then
  TARGET_VENV="/root/venv_opt"
else
  TARGET_VENV="$REPO/.venv"
fi

if [ -x "$TARGET_VENV/bin/python" ]; then
  PY="$TARGET_VENV/bin/python"
elif "$BASE_PY" -m venv --system-site-packages "$TARGET_VENV" 2>/dev/null; then
  PY="$TARGET_VENV/bin/python"
else
  PY="$BASE_PY"
fi

if ! "$PY" -c "import torch, smplx, gdown, yaml, pandas, scipy, cv2, trimesh" 2>/dev/null; then
  echo "[RunPod] Installing Python dependencies into $PY ..."
  # pip cache would double the use of the 5 GB container disk; set PIP_CACHE_DIR (e.g. on the volume) to keep one
  PIP=("$PY" -m pip install -q)
  [ -z "${PIP_CACHE_DIR:-}" ] && PIP+=(--no-cache-dir)
  # no GPU and no torch yet: CPU wheels (~0.2 GB). PyPI's default Linux torch is the CUDA build with nvidia-* libs
  # (~3-4 GB download, more installed), which does not fit a 5 GB container disk. torchvision too, or ultralytics
  # would pull the CUDA torch back in through it.
  if ! "$PY" -c "import torch" 2>/dev/null && ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[RunPod] no GPU: installing CPU-only torch + torchvision"
    "${PIP[@]}" torch torchvision --index-url "${TORCH_CPU_INDEX:-https://download.pytorch.org/whl/cpu}"
  fi
  "${PIP[@]}" --no-build-isolation chumpy || true
  "${PIP[@]}" -r requirements.txt PyYAML gdown pandas openpyxl "numpy<2.3"
  df -h "$(dirname "$TARGET_VENV")" | tail -1 | awk '{print "[RunPod] container disk after install: " $3 " used, " $4 " free"}'
fi

SMPL="$REPO/models/SMPL_NEUTRAL.pkl"
if [ ! -f "$SMPL" ] || [ "$(wc -c < "$SMPL")" -lt 1000000 ]; then
  echo "[RunPod] Downloading models/SMPL_NEUTRAL.pkl ..."
  mkdir -p "$REPO/models"
  "$PY" -m gdown --id "$SMPL_NEUTRAL_FILE_ID" -O "$SMPL"
fi

# ponytail: reuse cgroup/cpuset-aware cpu_limit & mem_limit_gb from run_gvhmr_pipeline.py
read -r CPUS MEM_GB AUTO_WORKERS AUTO_CACHE AUTO_RUNS < <(
  RESERVE_CORES="$RESERVE_CORES" GB_PER_WORKER="$GB_PER_WORKER" "$PY" -c "
import os, shutil
from pathlib import Path
from run_gvhmr_pipeline import cpu_limit, mem_limit_gb
cpus, mem = cpu_limit(), mem_limit_gb()
res = max(0, int(os.environ['RESERVE_CORES']))
gb = float(os.environ['GB_PER_WORKER'])
w = max(1, min(max(1, cpus - res), int(mem * 0.8 / gb)))
cache = max(16, min(64, int((mem * 0.40) / w / 0.06)))
shm = shutil.disk_usage('/dev/shm').free / 1e9 if Path('/dev/shm').is_dir() else 0.0
runs = '/dev/shm/runs' if shm >= 8.0 else ('/root/runs' if os.access('/root', os.W_OK) else '/tmp/runs')
print(cpus, f'{mem:.1f}', w, cache, runs)
")

WORKERS_OVERRIDE=${WORKERS:-}
WORKERS=${WORKERS:-$AUTO_WORKERS}
RUNS_DIR=${RUNS_DIR:-$AUTO_RUNS}
export PKL_CACHE_SIZE=${PKL_CACHE_SIZE:-$AUTO_CACHE}
export BRUTE_WORKERS_DIR=${BRUTE_WORKERS_DIR:-$RUNS_DIR/brute_force}
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

echo "[RunPod] py=$PY | vCPU=$CPUS (reserve $RESERVE_CORES core for CSV/OS) | RAM=${MEM_GB}GB | workers=$WORKERS | PKL_CACHE_SIZE=$PKL_CACHE_SIZE | runs=$RUNS_DIR"

case "$MODE" in
  setup)
    echo "[RunPod] Ready. Examples:"
    echo "  nohup bash runpod.sh gvhmr --segments configs/segments/harmony4d_test_segments.yml --stop-pod > runpod_gvhmr.log 2>&1 &"
    echo "  nohup bash runpod.sh drive configs/gvhmr_test/*.yml --methods convex_l2 naive --cleanup > runpod_drive.log 2>&1 &"
    ;;
  gvhmr)
    EXTRA=()
    [ -n "$WORKERS_OVERRIDE" ] && EXTRA+=(--workers "$WORKERS_OVERRIDE")
    exec "$PY" -u run_gvhmr_pipeline.py \
      --cpu-factor 1 --reserve-cores "$RESERVE_CORES" --gb-per-worker "$GB_PER_WORKER" \
      --runs-dir "$RUNS_DIR" --stagger 0.2 "${EXTRA[@]}" "$@"
    ;;
  drive)
    exec "$PY" -u run_drive_benchmark.py --workers "$WORKERS" "$@"
    ;;
  *)
    echo "Usage: bash runpod.sh {setup|gvhmr|drive} [runner args...]" >&2
    exit 2
    ;;
esac
