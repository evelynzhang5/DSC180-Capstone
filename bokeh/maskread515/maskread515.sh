#!/bin/bash
# Study 15 (README). STAGE=A: full smoke chain (4 images per set, 2 epochs) into outputs/maskread515_smoke, then the
# real Q1 (manifests, preparation, checks, metric validation) into outputs/maskread515 and STOP (commit before Q2).
# STAGE=B: Q2 (features train/dev, readouts, development gate) and, only if the gate passes, Q3.
set -o pipefail
stamp() { echo "== [$(date '+%F %T')] $*"; }
REPO=$HOME/DSC180-Capstone; M=$REPO/bokeh/maskread515; BD=$HOME/bokehdiff-smoke
STARTPNG=$HOME/dsc180-diffusion-steering/outputs/q2_confirm45/data/input/f_fur_0.png
export HF_HOME=$HOME/hf-cache OMP_NUM_THREADS=8 USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export G13=$REPO/outputs/general513 X12=$REPO/outputs/overlap512 OUT514=$REPO/outputs/preserve514
T0=$(date +%s); stamp "session STAGE=$STAGE code=${CODE515:-unknown}"; nvidia-smi -L
source "$BD/venv/bin/activate"; (cd "$BD/repo" && git checkout -q 38ff9372ab146ab20468832a0424fa0b2888dffd)
python -c "import pyarrow" 2>/dev/null || pip install -q pyarrow
BDARGS="--test_data_dir $STARTPNG --output_dir /tmp/u515 --data_id up --K 20 --mixed_precision fp16 --seed 0"
el() { echo $(( $(date +%s) - $1 )); }
capchk() { [ $(el $1) -le $2 ] || { stamp "LEDGER: $3 over cap ($(el $1) s > $2 s)"; return 1; }; }

featjobs() {  # $1 sets (comma) $2 out json
    python - "$1" "$2" <<'EOF'
import json, os, sys
sys.path.insert(0, os.environ["M"]); import common515 as C
sets, out = sys.argv[1].split(","), sys.argv[2]
J = []
for s in sets:
    ids = [q["id"] for q in C.jload(f"{C.D}/manifests515.json")["sets"][s]["ids"]] if s != "syn" else \
          sorted(f[:-4] for f in os.listdir(f"{C.D}/syn/input"))
    J += [dict(set=s, id=i, input=f"{C.D}/{s}/input/{i}.png", depth=f"{C.D}/{s}/depth/{i}_pred.npy") for i in ids]
C.jdump(J, out); print(len(J), "feature jobs", sets)
EOF
}
feat() {  # $1 jobs $2 run $3 mode
    (cd "$BD/repo" && OUT515=$OUT515 JOBS515=$1 RUN515=$2 MODE515=$3 python $M/feat515.py $BDARGS 2>&1 | grep -v -i -e warn -e "it/s" | tail -2)
    [ -f "$OUT515/feat_$2.json" ] || { stamp "feature pass $2 FAILED"; return 1; }
}
prepare() { (cd "$BD/repo" && python prepare_data.py --root "$OUT515/data/$1" 2>&1 | grep -v -i -e warn -e "it/s" | tail -1); }
export M

stageA() {
    python $M/prep515.py data || return 1
    for s in train dev test; do prepare $s || return 1; done
    python $M/prep515.py downstream || return 1
    python $M/prep515.py validate || return 1
    python - <<'EOF'
import os, sys; sys.path.insert(0, os.environ["M"]); import common515 as C
ids = [q["id"] for q in C.jload(f"{C.D}/manifests515.json")["sets"]["dev"]["ids"]][:(1 if C.SMOKE else 4)]
C.jdump([dict(set="dev", id=i, input=f"{C.D}/dev/input/{i}.png", depth=f"{C.D}/dev/depth/{i}_pred.npy") for i in ids], f"{C.OUT}/Q1/check_jobs.json")
EOF
    feat "$OUT515/Q1/check_jobs.json" checks checks || return 1
    python $M/brn515.py dev | tail -1
}
stageQ2() {
    featjobs train,dev "$OUT515/Q2/feat_jobs.json" && feat "$OUT515/Q2/feat_jobs.json" trdev extract || return 1
    python $M/train515.py 2>&1 | grep -v -E "epoch" | tail -3 || return 1
}
stageQ3() {
    python $M/eval515.py syninputs && prepare syn || return 1
    featjobs test,syn "$OUT515/Q3/feat_jobs.json" && feat "$OUT515/Q3/feat_jobs.json" testsyn extract || return 1
    python $REPO/bokeh/common/regions40.py "$OUT515/data/test" | tail -1
    python $M/eval515.py masks | tail -1 || return 1
    python $M/eval515.py jobs || return 1
    (cd "$BD/repo" && OUT512=$OUT515 JOBS512=$OUT515/Q3/bd_jobs.json RUN512=q3 T0_512=$(date +%s) CAP512_S=2400 python $REPO/bokeh/overlap512/bd512.py $BDARGS 2>&1 | grep -v -i -e warn -e "it/s" | tail -1)
    python $M/eval515.py downstream | tail -2 || return 1
}

if [ "$STAGE" = A ]; then
    export SMOKE=1 OUT515=$REPO/outputs/maskread515_smoke; rm -rf $OUT515; mkdir -p $OUT515/{Q1,Q2,Q3}
    stamp "SMOKE chain"; S0=$(date +%s)
    stageA && stageQ2 && stageQ3 || { stamp "SMOKE FAILED"; exit 1; }
    stamp "smoke done in $(el $S0) s"
    export SMOKE=0 OUT515=$REPO/outputs/maskread515; rm -rf $OUT515; mkdir -p $OUT515/{Q1,Q2,Q3}
    stamp "Q1"; Q=$(date +%s); stageA || { stamp "Q1 FAILED"; exit 1; }; capchk $Q 1800 Q1
    stamp "STAGE A done (session $(el $T0) s); commit manifests and checks before STAGE B"
elif [ "$STAGE" = B ]; then
    export SMOKE=0 OUT515=$REPO/outputs/maskread515
    stamp "Q2"; Q=$(date +%s); stageQ2 || { stamp "Q2 FAILED"; exit 1; }; capchk $Q 5400 Q2 || exit 1
    PASS=$(python -c "import json; print(json.load(open('$OUT515/Q2/gate.json'))['gate']['pass'])")
    [ "$PASS" = True ] || { stamp "GATE FAILED: stop (no Q3); session $(el $T0) s"; exit 0; }
    stamp "Q3"; Q=$(date +%s); stageQ3 || { stamp "Q3 FAILED"; exit 1; }; capchk $Q 3600 Q3
    stamp "STAGE B done (session $(el $T0) s)"
fi
