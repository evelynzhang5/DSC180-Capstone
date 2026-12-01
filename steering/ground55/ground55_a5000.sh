#!/bin/bash
# Study 5 amendment 3: RTX A5000 (medium class, home storage). Same driver as ground55.sh with:
#   G55_REGIONS=regen      regions recomputed on the same-run reference (round-48 pipeline)
#   G55_CHECK1_MEAN=1e9    check 1 (vs stored A30 image) reported, not gating; check 2 is the same-GPU exactness gate
export G55_REGIONS=regen G55_CHECK1_MEAN=1e9 G55_CAP=1.0 G55_STORE=gpu
exec bash "$(dirname "$0")/ground55.sh"
