#!/bin/bash
# Study 14 Amendment 1: confirmation renders (B0 = BD-monotone / PBD) on the untouched scenes, then B1-vs-B0 scoring.
set -o pipefail
stamp() { echo "== [$(date '+%F %T')] $*"; }
REPO=$HOME/DSC180-Capstone; P=$REPO/bokeh/preserve514; BD=$HOME/bokehdiff-smoke
export HF_HOME=$HOME/hf-cache OMP_NUM_THREADS=8 USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export G13=$REPO/outputs/general513 X12=$REPO/outputs/overlap512 OUT514=$REPO/outputs/preserve514
T0=$(date +%s); stamp "amend start code=${CODE514:-unknown}"; nvidia-smi -L
source "$BD/venv/bin/activate"; (cd "$BD/repo" && git checkout -q 38ff9372ab146ab20468832a0424fa0b2888dffd)
(cd "$BD/repo" && OUT512=$OUT514 JOBS512=$OUT514/amend/bd_conf.json RUN512=amend T0_512=$T0 CAP512_S=900 python $REPO/bokeh/overlap512/bd512.py \
   --test_data_dir $HOME/dsc180-diffusion-steering/outputs/q2_confirm45/data/input/f_fur_0.png --output_dir /tmp/u514 --data_id up --K 20 \
   --mixed_precision fp16 --seed 0 2>&1 | grep -v -i -e warn -e "it/s" | tail -2)
python -c "import json,sys; sys.exit(1 if json.load(open('$OUT514/render/bd512_amend.json'))['partial'] else 0)" || { stamp "LEDGER cap or render failure"; exit 1; }
python $P/amend514.py confirm | tail -1
stamp "amend done in $(( $(date +%s) - T0 )) s"
