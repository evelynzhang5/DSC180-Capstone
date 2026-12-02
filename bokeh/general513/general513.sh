#!/bin/bash
# Study 13 queue on one A5000 pod (medium class, course workspace mounted; $HOME = workspace home).
# Smoke chain (few scenes, r = 4) into outputs/general513_smoke, then the full queue into outputs/general513.
# Ledger: each queue has its own cap (s) from its start; the whole session is capped at 6 GPU-h.
set -o pipefail
stamp() { echo "== [$(date '+%F %T')] $*"; }
REPO=$HOME/DSC180-Capstone
G=$REPO/bokeh/general513
BD=$HOME/bokehdiff-smoke
BKL=$HOME/bokehlicious
COMMIT=38ff9372ab146ab20468832a0424fa0b2888dffd
STARTPNG=$HOME/dsc180-diffusion-steering/outputs/q2_confirm45/data/input/f_fur_0.png
export HF_HOME=$HOME/hf-cache OMP_NUM_THREADS=8 USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SESSION_T0=$(date +%s); SESSION_CAP=21600
stamp "session start code=${CODE513:-unknown}"; nvidia-smi -L
source "$BD/venv/bin/activate"
python -c "import torch, scipy, cv2, transformers; print('torch', torch.__version__, torch.cuda.is_available())" || { stamp "env FAILED"; exit 1; }
(cd "$BD/repo" && git checkout -q $COMMIT && git log --oneline -1)
export RB_VAL=$(python -c "from huggingface_hub import snapshot_download as s; print(s('timseizinger/RealBokeh_3MP', repo_type='dataset', allow_patterns=['validation/in/*']))")/validation/in
echo "RB_VAL $(ls $RB_VAL | wc -l) files"

bdrun() {   # $1 jobs, $2 run name; cap = STAGE_CAP from STAGE_T0
    (cd "$BD/repo" && OUT512=$OUT513 JOBS512=$1 RUN512=$2 T0_512=$STAGE_T0 CAP512_S=$STAGE_CAP python $REPO/bokeh/overlap512/bd512.py \
        --test_data_dir "$STARTPNG" --output_dir "$OUT513/unused" --data_id up --K 20 --mixed_precision fp16 --seed 0 2>&1 \
        | grep -v -i -e warn -e "it/s" | tail -3)
    [ -f "$OUT513/render/bd512_$2.json" ] || { stamp "BokehDiff $2 FAILED"; return 1; }
    python -c "import json,sys; d=json.load(open('$OUT513/render/bd512_$2.json')); sys.exit(1 if d['partial'] else 0)" \
        || { stamp "LEDGER cap reached in $2 (partial)"; return 1; }
}
bklrun() {  # $1 jobs, $2 run name
    (deactivate; source $HOME/bkl-venv/bin/activate && cd "$BKL" && OUT513=$OUT513 JOBS513=$1 RUN513=$2 python $G/bkl513.py 2>&1 | grep -v -i warn | tail -2)
    [ -f "$OUT513/render/bkl513_$2.json" ] || { stamp "Bokehlicious $2 FAILED"; return 1; }
}
stage() { export STAGE_T0=$(date +%s) STAGE_CAP=$1; stamp "STAGE $2 (cap $1 s)"; }
over() { local el=$(( $(date +%s) - STAGE_T0 )); stamp "$1 done in $el s (cap $STAGE_CAP s)"; [ $el -le $STAGE_CAP ] || { stamp "LEDGER: $1 over cap"; return 1; }
         [ $(( $(date +%s) - SESSION_T0 )) -le $SESSION_CAP ] || { stamp "LEDGER: session over 6 GPU-h"; return 1; }; }

queue() {
    D=$OUT513/data
    stage 1800 Q1
    python $G/prep513.py inputs || return 1
    (cd "$BD/repo" && python prepare_data.py --root "$D" 2>&1 | grep -v -i -e warn -e "it/s" | tail -2)
    python $REPO/bokeh/common/regions40.py "$D" | tail -1 || return 1
    python $G/prep513.py assign || return 1
    python $G/prep513.py targets || return 1
    python $G/prep513.py maps || return 1
    python $G/q1513.py | tail -6 || return 1
    python -c "import json,sys; g=json.load(open('$OUT513/Q1/q1513.json'))['gate']; print('Q1 gate', {k:g[k] for k in ('preservation_valid','V2_valid','real_reference_valid')}); sys.exit(0 if g['V2_valid'] else 3)" \
        || { stamp "Q1 GATE: V2 failed, Q2 not run"; return 2; }
    over Q1 || return 1

    stage 7200 Q2
    python $G/jobs513.py q2 || return 1
    bdrun "$OUT513/Q2/bd_jobs.json" Q2 || return 1
    bklrun "$OUT513/Q2/bkl_jobs.json" Q2 || return 1
    python $G/depth513.py timing $(python -c "import json; print(','.join(json.load(open('$D/splits513.json'))['test']))") | tail -1
    python $G/score513.py q2 | tail -6 || return 1
    over Q2 || return 1

    stage 7200 Q3
    python $G/score513.py q3select || return 1
    SEL=$(python -c "import json; print(','.join(json.load(open('$OUT513/Q3/select.json'))['scenes']))")
    [ -n "$SEL" ] || { stamp "Q3: no failing scenes; nothing to diagnose"; return 0; }
    python $G/depth513.py large "$SEL" | tail -1 || return 1
    python $G/prep513.py maps "$D/depthL" "$D/mask" L "$SEL" || return 1
    python $G/jobs513.py mask2 "$SEL" | tail -1 || return 1
    python $G/prep513.py maps "$D/depth" "$D/mask2" M "$SEL" || return 1
    python $G/jobs513.py q3 || return 1
    bdrun "$OUT513/Q3/bd_jobs.json" Q3 || return 1
    python $G/score513.py q3 | tail -2 || return 1
    over Q3 || return 1

    RUN4=$(python -c "import json; d=json.load(open('$OUT513/Q3/decision.json')); print(d['correction'] or '')")
    [ -n "$RUN4" ] || { stamp "Q4 skipped: no qualifying correction without target or oracle inputs"; return 0; }
    stage 3600 Q4
    CONF=$(python -c "import json; c=json.load(open('$D/splits513.json'))['confirm']; import os; print(','.join(c[:2] if os.environ.get('SMOKE')=='1' else c))")
    if [ "$RUN4" = D1 ]; then python $G/depth513.py large "$CONF" | tail -1; python $G/prep513.py maps "$D/depthL" "$D/mask" L "$CONF"; fi
    if [ "$RUN4" = D2 ]; then python $G/jobs513.py mask2 "$CONF" | tail -1; python $G/prep513.py maps "$D/depth" "$D/mask2" M "$CONF"; fi
    python $G/jobs513.py q4 || return 1
    bdrun "$OUT513/Q4/bd_jobs.json" Q4 || return 1
    python $G/score513.py q4 | tail -2 || return 1
    over Q4 || return 1
}

export SMOKE=1 OUT513=$REPO/outputs/general513_smoke
rm -rf "$OUT513"; mkdir -p "$OUT513"
stamp "SMOKE"; queue; rc=$?
[ $rc -eq 0 ] || { stamp "SMOKE FAILED rc=$rc"; exit 1; }
export SMOKE=0 OUT513=$REPO/outputs/general513
rm -rf "$OUT513"; mkdir -p "$OUT513"
stamp "FULL"; queue; rc=$?
stamp "queue finished rc=$rc; session $(( $(date +%s) - SESSION_T0 )) s"
