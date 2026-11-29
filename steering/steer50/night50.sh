#!/bin/bash
# One pod session of night 50 (repo root, home storage). Two consecutive crashes write FAILED and stop relaunches.
stamp() { echo "== [$(date '+%F %T')] $*"; }
export HF_HOME=$HOME/hf-cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export P48_OUT=$PWD/outputs/pareto48L
N=$PWD/outputs/steer50
mkdir -p $N
stamp "session start"; nvidia-smi -L
python -m pip install --user -q -r steering/sd_dof/requirements.txt pyarrow || { stamp "pip FAILED"; exit 1; }
bash scripts/setup_narfm.sh || exit 1
if python steering/steer50/night50.py; then
  echo 0 > $N/crashes; stamp "session end (driver exited cleanly)"
else
  c=$(( $(cat $N/crashes 2>/dev/null || echo 0) + 1 )); echo $c > $N/crashes
  stamp "DRIVER CRASHED (consecutive $c)"
  [ $c -ge 2 ] && { echo "two consecutive crashes; see ~/runs/night50.txt" > $N/FAILED; stamp "FAILED written"; }
fi
