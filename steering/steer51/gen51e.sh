#!/bin/bash
# README E2: select and test sources at 50 steps, test transfer set at 100 steps (one pod, sequential, resumable).
stamp() { echo "== [$(date '+%F %T')] $*"; }
export HF_HOME=$HOME/hf-cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export P48_OUT=$PWD/outputs/pareto48L
stamp "session start"; nvidia-smi -L
python -m pip install --user -q -r steering/sd_dof/requirements.txt pyarrow || { stamp "pip FAILED"; exit 1; }
bash scripts/setup_narfm.sh || exit 1
for job in "select 50" "test 50" "test 100"; do
  set -- $job
  GEN_SPLIT=$1 GEN_STEPS=$2 python steering/steer51/gen51.py || { stamp "DRIVER CRASHED ($job)"; exit 1; }
done
stamp "E2 done"
