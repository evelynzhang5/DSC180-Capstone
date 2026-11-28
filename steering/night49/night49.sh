#!/bin/bash
# One pod session of the night-49 program (repo root). Two consecutive crashes write FAILED and stop relaunches.
stamp() { echo "== [$(date '+%F %T')] $*"; }
export HF_HOME=$HOME/hf-cache OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export P48_OUT=$PWD/outputs/pareto48L
N=$PWD/outputs/night49
mkdir -p $N
stamp "session start"; nvidia-smi -L
python -m pip install --user -q -r steering/sd_dof/requirements.txt pyarrow || { stamp "pip FAILED"; exit 1; }
bash scripts/setup_narfm.sh || exit 1
run() {   # $1 = label, rest = command; two consecutive crashes write FAILED and stop relaunches
  local lab=$1; shift
  if "$@"; then
    echo 0 > $N/crashes; stamp "$lab exited cleanly"
  else
    c=$(( $(cat $N/crashes 2>/dev/null || echo 0) + 1 )); echo $c > $N/crashes
    stamp "$lab CRASHED (consecutive $c)"
    [ $c -ge 2 ] && { echo "two consecutive crashes ($lab); see ~/runs/night49.txt" > $N/FAILED; stamp "FAILED written"; }
    return 1
  fi
}
# the driver resumes from its stage files and ledger; once DONE exists it is never rerun
[ -f $N/DONE ] || run driver python steering/night49/night49.py || exit 0
# Stage 2 coverage follow-up (baseline-only eligibility; same ledger and budget)
[ -f $N/DONE ] && [ ! -f $N/elig/DONE ] && run elig python steering/night49/elig49.py
