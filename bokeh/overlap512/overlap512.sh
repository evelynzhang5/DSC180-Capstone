#!/bin/bash
# Experiment A (study 12) on one A5000 pod with the course workspace mounted ($HOME = workspace home).
# STAGE=A0: smoke chain (d0, r = 4) into outputs/overlap512_smoke, then the full A0 chain into outputs/overlap512.
# STAGE=A1: the test chain (launched only after A0's outputs are committed). Ledger: wall clock of the stage.
set -o pipefail
stamp() { echo "== [$(date '+%F %T')] $*"; }
STAGE=${STAGE:-A0}
REPO=$HOME/DSC180-Capstone
Q=$REPO/bokeh/overlap512
BD=$HOME/bokehdiff-smoke
COMMIT=38ff9372ab146ab20468832a0424fa0b2888dffd
OLD=$HOME/dsc180-diffusion-steering/outputs
STARTPNG=$OLD/q2_confirm45/data/input/f_fur_0.png
SEP47=$OLD/q2_separate47/run
export HF_HOME=$HOME/hf-cache OMP_NUM_THREADS=8 USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SESSION_T0=$(date +%s)
stamp "session start STAGE=$STAGE code=${CODE512:-unknown}"; nvidia-smi -L
source "$BD/venv/bin/activate"
python -c "import torch, scipy, cv2, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" \
    || { stamp "env FAILED"; exit 1; }
(cd "$BD/repo" && git checkout -q $COMMIT && git log --oneline -1)
export RB_VAL=$(python -c "from huggingface_hub import snapshot_download as s; print(s('timseizinger/RealBokeh_3MP', repo_type='dataset', allow_patterns=['validation/in/*']))")/validation/in
echo "RB_VAL $RB_VAL $(ls $RB_VAL | wc -l) files"

bdrun() {   # $1 jobs json, $2 run name (cap: CHAIN_CAP seconds from T0_512, the chain start)
    (cd "$BD/repo" && JOBS512=$1 RUN512=$2 CAP512_S=$CHAIN_CAP python $Q/bd512.py --test_data_dir "$STARTPNG" \
        --output_dir "$OUT512/unused" --data_id up --K 20 --mixed_precision fp16 --seed 0 2>&1 \
        | grep -v -i -e warn -e "it/s" | tail -4)
    [ -f "$OUT512/render/bd512_$2.json" ] || { stamp "render $2 FAILED"; return 1; }
    python -c "import json,sys; d=json.load(open('$OUT512/render/bd512_$2.json')); sys.exit(1 if d['partial'] else 0)" \
        || { stamp "LEDGER CAP reached during $2: partial, stopping"; return 1; }
}

a0_chain() {   # $1 cap (s) for this chain, counted from its start
    export T0_512=$(date +%s) CHAIN_CAP=$1
    mkdir -p "$OUT512/A0"
    stamp "scenes";      python $Q/scene512.py | tail -3 || return 1
    [ -f "$OUT512/data/scenes512.json" ] || { stamp "scenes FAILED"; return 1; }
    stamp "separator";   python $Q/sep512.py A0 "$SEP47/full.pt" "$SEP47/oracle.pt" | tail -3 || return 1
    stamp "CAL depth";   python $Q/depth512.py A0 2>&1 | grep -v -i warn | tail -2 || return 1
    stamp "calibration renders"; python $Q/score512.py jobs A0 calib || return 1
    bdrun "$OUT512/A0/jobs_calib.json" A0_calib || return 1
    stamp "calibration fit"; python $Q/score512.py calib | tail -2 || return 1
    stamp "references + checks C1-C3"; python $Q/ref512.py A0 | tail -2 || return 1
    stamp "variability renders"; python $Q/score512.py jobs A0 vary || return 1
    bdrun "$OUT512/A0/jobs_vary.json" A0_vary || return 1
    stamp "thresholds"; python $Q/score512.py thresholds | tail -40 || return 1
    local el=$(( $(date +%s) - T0_512 ))
    stamp "A0 chain done in $el s (cap $1 s)"
    [ $el -le $1 ] || { stamp "LEDGER: chain exceeded its cap"; return 1; }
}

A0_CAP=2700   # A0 total (smoke + full, from session start): 0.75 GPU-h
if [ "$STAGE" = A0 ]; then
    export SMOKE=1 OUT512=$REPO/outputs/overlap512_smoke
    rm -rf "$OUT512"; mkdir -p "$OUT512"
    stamp "SMOKE A0"; a0_chain $(( A0_CAP - ($(date +%s) - SESSION_T0) )) || { stamp "SMOKE FAILED"; exit 1; }
    export SMOKE=0 OUT512=$REPO/outputs/overlap512
    rm -rf "$OUT512"; mkdir -p "$OUT512"
    stamp "FULL A0"; a0_chain $(( A0_CAP - ($(date +%s) - SESSION_T0) )) || { stamp "A0 FAILED or stopped"; exit 1; }
    stamp "A0 done"
elif [ "$STAGE" = A1 ]; then
    A1_CAP=4500   # 1.25 GPU-h from session start
    export SMOKE=0 OUT512=$REPO/outputs/overlap512 T0_512=$SESSION_T0 CHAIN_CAP=$A1_CAP
    [ -f "$OUT512/A0/thresholds512.json" ] || { stamp "A0 outputs missing"; exit 1; }
    mkdir -p "$OUT512/A1"
    stamp "separator";  python $Q/sep512.py A1 "$SEP47/full.pt" "$SEP47/oracle.pt" | tail -3 || exit 1
    stamp "CAL depth";  python $Q/depth512.py A1 2>&1 | grep -v -i warn | tail -2 || exit 1
    stamp "test renders"; python $Q/score512.py jobs A1 test || exit 1
    bdrun "$OUT512/A1/jobs_test.json" A1_test || exit 1
    stamp "references"; python $Q/ref512.py A1 | tail -2 || exit 1
    stamp "decision";   python $Q/score512.py decide 2>&1 | tail -80 || exit 1
    el=$(( $(date +%s) - SESSION_T0 )); stamp "A1 done in $el s (cap $A1_CAP s)"
    [ $el -le $A1_CAP ] || stamp "LEDGER: A1 exceeded its cap"
fi
