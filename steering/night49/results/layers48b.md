# Full layer sweep: scored per the amended rules (`analyze48b.py`)

Counts over the 10 eligible dev scenes. On target = measurable and |r − 3| ≤ 1.33; unmeasurable never counts. |r − 3| and scene change are medians over the same measurable scenes.

**Hardware floor** (unsteered on this GPU vs the pilot's references): scene change median 0.008; response 0/10; measurable 10.

The frozen gate (response ∧ preserved, response = r ≥ 1 px or detail loss when unmeasurable) is reported unchanged. **On target ∧ preserved is the additional target-based analysis** (Nov 27 amendment). Detail loss is not read as blur where content changes.

## Per layer

| layer | frozen gate (need) | best response ∧ preserved | best on target | **best on target ∧ preserved** |
|---|---|---|---|---|
| attn | fail (7) | 0 | 2 | **0** |

## Configurations

| method | layer | m | steps | response | preserved | resp ∧ pres | on target | **on target ∧ pres** | measurable | \|r−3\| med [IQR] | scene (measurable) med [IQR] | scene (all) | subject DINOv2 | subject IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| narfm | attn | 0.5 | late | 8 | 1 | 0 | 2 | **0** | 4/10 | 1.35 [1.08, 1.54] | 0.186 [0.154, 0.210] | 0.234 | 0.891 | 0.957 |
| narfm | attn | 0.5 | middle | 10 | 0 | 0 | 0 | **0** | 2/10 | 1.84 [1.72, 1.96] | 0.186 [0.172, 0.199] | 0.257 | 0.935 | 0.947 |
| narfm | attn | 1 | late | 9 | 0 | 0 | 1 | **0** | 3/10 | 2.14 [1.35, 3.20] | 0.247 [0.243, 0.268] | 0.337 | 0.753 | 0.926 |
| narfm | attn | 1 | middle | 10 | 0 | 0 | 0 | **0** | 1/10 | 2.63 [2.63, 2.63] | 0.269 [0.269, 0.269] | 0.379 | 0.829 | 0.905 |
| narfm | attn | 2 | late | 9 | 0 | 0 | 1 | **0** | 1/10 | 0.53 [0.53, 0.53] | 0.345 [0.345, 0.345] | 0.414 | 0.580 | 0.907 |
| random | attn | 0.5 | late | 4 | 10 | 4 | 0 | **0** | 8/10 | 2.20 [1.92, 2.75] | 0.071 [0.058, 0.083] | 0.073 | 0.978 | 0.973 |
| random | attn | 0.5 | middle | 1 | 10 | 1 | 0 | **0** | 9/10 | 2.87 [2.75, 2.87] | 0.054 [0.052, 0.067] | 0.058 | 0.990 | 0.960 |
| random | attn | 1 | late | 3 | 8 | 3 | 0 | **0** | 6/10 | 1.95 [1.85, 2.33] | 0.104 [0.101, 0.111] | 0.109 | 0.965 | 0.965 |
| random | attn | 1 | middle | 3 | 7 | 2 | 1 | **1** | 8/10 | 2.07 [2.02, 2.34] | 0.107 [0.097, 0.115] | 0.114 | 0.967 | 0.946 |
| random | attn | 2 | late | 4 | 1 | 0 | 0 | **0** | 5/10 | 1.80 [1.76, 1.83] | 0.163 [0.139, 0.169] | 0.166 | 0.933 | 0.950 |

## Learned vs random (10 exact sign tests, unadjusted)

The random control replaces only the activation direction and keeps the learned noise-alignment term.

| layer | m | steps | outcome | learned only | random only | p |
|---|---|---|---|---|---|---|
| attn | 0.5 | late | ont_pres | 0 | 0 | 1.000 |
| attn | 0.5 | late | resp_pres | 0 | 4 | 0.125 |
| attn | 1 | late | ont_pres | 0 | 0 | 1.000 |
| attn | 1 | late | resp_pres | 0 | 3 | 0.250 |
| attn | 2 | late | ont_pres | 0 | 0 | 1.000 |
| attn | 2 | late | resp_pres | 0 | 0 | 1.000 |
| attn | 0.5 | middle | ont_pres | 0 | 0 | 1.000 |
| attn | 0.5 | middle | resp_pres | 0 | 1 | 1.000 |
| attn | 1 | middle | ont_pres | 0 | 1 | 1.000 |
| attn | 1 | middle | resp_pres | 0 | 2 | 0.500 |
