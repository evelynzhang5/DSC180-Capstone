#!/bin/bash
# Study 7, one A5000 pod session (repo root, home storage). STAGES: pod A "q0,q1,q2", pod B "q3,q4".
stamp() { echo "== [$(date '+%F %T')] $*"; }
export HF_HOME=$HOME/hf-cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export P48_OUT=$PWD/outputs/pareto48L UPDATE=tfg G55_STORE=gpu STAGES=${STAGES:-q0,q1,q2}
stamp "session start STAGES=$STAGES"; nvidia-smi -L
python -m pip install --user -q -r steering/sd_dof/requirements.txt pyarrow safetensors pydantic==2.6.3 || { stamp "pip FAILED"; exit 1; }
bash scripts/setup_narfm.sh || exit 1
python steering/steer57/steer57.py && stamp "session end (clean)" || stamp "DRIVER CRASHED"
