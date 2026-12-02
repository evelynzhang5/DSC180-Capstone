#!/bin/bash
# Study 14 on one A5000 pod (medium class, workspace mounted). Smoke chain (1 real + 1 synthetic scene, r = 4) into
# outputs/preserve514_smoke, then the full study into outputs/preserve514. Ledger: per stage and 1.5 GPU-h per session.
set -o pipefail
stamp() { echo "== [$(date '+%F %T')] $*"; }
REPO=$HOME/DSC180-Capstone
P=$REPO/bokeh/preserve514
BD=$HOME/bokehdiff-smoke
COMMIT=38ff9372ab146ab20468832a0424fa0b2888dffd
STARTPNG=$HOME/dsc180-diffusion-steering/outputs/q2_confirm45/data/input/f_fur_0.png
export HF_HOME=$HOME/hf-cache OMP_NUM_THREADS=8 USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export G13=$REPO/outputs/general513 X12=$REPO/outputs/overlap512
SESSION_T0=$(date +%s); SESSION_CAP=5400
stamp "session start code=${CODE514:-unknown}"; nvidia-smi -L
source "$BD/venv/bin/activate"
(cd "$BD/repo" && git checkout -q $COMMIT && git log --oneline -1)
BDARGS="--test_data_dir $STARTPNG --output_dir /tmp/unused514 --data_id up --K 20 --mixed_precision fp16 --seed 0"

bdrun() {   # $1 jobs, $2 run, $3 cap (s)
    (cd "$BD/repo" && OUT512=$OUT514 JOBS512=$1 RUN512=$2 T0_512=$(date +%s) CAP512_S=$3 python $REPO/bokeh/overlap512/bd512.py $BDARGS 2>&1 \
        | grep -v -i -e warn -e "it/s" | tail -2)
    [ -f "$OUT514/render/bd512_$2.json" ] || { stamp "BokehDiff $2 FAILED"; return 1; }
    python -c "import json,sys; sys.exit(1 if json.load(open('$OUT514/render/bd512_$2.json'))['partial'] else 0)" || { stamp "LEDGER cap in $2"; return 1; }
}
session_ok() { [ $(( $(date +%s) - SESSION_T0 )) -le $SESSION_CAP ] || { stamp "LEDGER: session over 1.5 GPU-h"; return 1; }; }

run() {
    mkdir -p "$OUT514"; cp -r "$REPO/outputs/preserve514_focus/focus" "$OUT514/" || return 1
    python $P/jobs514.py || return 1
    stamp "Stage A: VAE round trips + synthetic zero requests"
    (cd "$BD/repo" && OUT514=$OUT514 JOBS514=$OUT514/jobs/vae.json python $P/vae514.py $BDARGS 2>&1 | grep -v -i -e warn -e "it/s" | tail -3)
    [ -f "$OUT514/render/vae514.json" ] || { stamp "VAE audit FAILED"; return 1; }
    bdrun "$OUT514/jobs/bd_dev.json" dev 900 || return 1
    python $P/score514.py stage0 | tail -1 || return 1
    python $P/score514.py stageA | tail -2 || return 1
    session_ok || return 1
    stamp "Stage B"
    python $P/score514.py stageB | tail -2 || return 1
    SEL=$(python -c "import json; print(json.load(open('$OUT514/stageB.json'))['selected'] or '')")
    [ -n "$SEL" ] || { stamp "Stage C not run: nothing selected"; return 0; }
    stamp "Stage C ($SEL): confirmation renders"
    bdrun "$OUT514/jobs/bd_conf.json" conf 1800 || return 1
    python $P/score514.py stageC | tail -1 || return 1
    session_ok
}

export SMOKE=1 OUT514=$REPO/outputs/preserve514_smoke
rm -rf "$OUT514"
stamp "SMOKE"; run || { stamp "SMOKE FAILED"; exit 1; }
export SMOKE=0 OUT514=$REPO/outputs/preserve514
rm -rf "$OUT514"
stamp "FULL"; run; rc=$?
stamp "study finished rc=$rc; session $(( $(date +%s) - SESSION_T0 )) s"
