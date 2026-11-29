#!/bin/bash
# One pod session: encoder hook wiring test (repo root).
stamp() { echo "== [$(date '+%F %T')] $*"; }
export HF_HOME=$HOME/hf-cache USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1
stamp "enchook start"; nvidia-smi -L
python -m pip install --user -q -r steering/sd_dof/requirements.txt || { stamp "pip FAILED"; exit 1; }
python steering/steer50/enchook50.py && stamp "enchook exited cleanly" || stamp "enchook CRASHED"
