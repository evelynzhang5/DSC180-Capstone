#!/bin/bash
# Study 4 Stages A + B in one A30 pod session (repo root, home storage).
stamp() { echo "== [$(date '+%F %T')] $*"; }
export HF_HOME=$HOME/hf-cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export P48_OUT=$PWD/outputs/pareto48L
stamp "session start"; nvidia-smi -L
python -m pip install --user -q -r steering/sd_dof/requirements.txt pyarrow safetensors pydantic==2.6.3 || { stamp "pip FAILED"; exit 1; }
bash scripts/setup_narfm.sh || exit 1
if [ ! -d downloads/sliders/.git ]; then git clone -q https://github.com/rohitgandikota/sliders.git downloads/sliders || exit 1; fi
(cd downloads/sliders && git fetch -q origin && git checkout -q 710c995c34652371444ce041c4890e821d0a7a91) || exit 1
python -c "import diffusers, torch, transformers; print('versions', diffusers.__version__, torch.__version__, transformers.__version__)"
python steering/slider54/pairs54.py || { stamp "STAGE A FAILED"; exit 1; }
python steering/slider54/check54.py || { stamp "PAIR AUDIT FAILED"; exit 1; }
python steering/slider54/train54.py && stamp "session end (clean)" || stamp "DRIVER CRASHED"
