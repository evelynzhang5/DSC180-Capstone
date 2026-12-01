#!/bin/bash
# Study 5 in one A30 pod session (repo root, home storage; amendment 2). Plan defaults: G55_CAP=1.0 G55_STORE=gpu, exact check 1.
stamp() { echo "== [$(date '+%F %T')] $*"; }
export HF_HOME=$HOME/hf-cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export P48_OUT=$PWD/outputs/pareto48L
stamp "session start"; nvidia-smi -L
python -m pip install --user -q -r steering/sd_dof/requirements.txt pyarrow safetensors pydantic==2.6.3 || { stamp "pip FAILED"; exit 1; }
bash scripts/setup_narfm.sh || exit 1
python -c "import diffusers, torch, transformers; print('versions', diffusers.__version__, torch.__version__, transformers.__version__)"
python steering/ground55/ground55.py && stamp "session end (clean)" || stamp "DRIVER CRASHED"
