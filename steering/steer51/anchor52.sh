#!/bin/bash
# One pod session of study 3 G2 source anchoring (repo root, home storage on an A30 or workspace on a 1080 Ti).
stamp() { echo "== [$(date '+%F %T')] $*"; }
export HF_HOME=$HOME/hf-cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export P48_OUT=$PWD/outputs/pareto48L
stamp "session start"; nvidia-smi -L
python -m pip install --user -q -r steering/sd_dof/requirements.txt pyarrow || { stamp "pip FAILED"; exit 1; }
bash scripts/setup_narfm.sh || exit 1
python steering/steer51/anchor52.py && stamp "session end (clean)" || stamp "DRIVER CRASHED"
