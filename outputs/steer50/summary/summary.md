# Night 50 summary (auto-generated)

## Compute ledger

Total 0.87 GPU-h; by part {"A": 0.03, "E5": 0.34, "E6": 0.32, "TFG": 0.18}; sessions [('NVIDIA A30', 0.87)]

## Stage status

- **E1_audit**: {"mid_ok": true, "attn_ok": true, "late_ok": true, "enc_ok": true}
- **E3_encoder**: {"sigma": 0.3439318154890305, "dim": 81920, "upstream_val_auc": 0.9975010412328197, "test_auc_raw": 0.9988465974625144, "test_pacc": 1.0, "split_half_cos": 0.8348633050918579, "ok": true, "shuf1_frac_true_blur": 0.5158371040723982, "shuf2_frac_true_blur": 0.502262443438914}
- **E4_smoke**: {"w0_exact": true, "s0_exact": true, "reproducible": true, "w_changes_output": true, "s_changes_output": true, "act_steps_ok": true, "na_steps_ok": true, "both_steps_ok": true, "shuf_matched": true, "finite": true, "shuf_native_ratio_med": 0.6148475408554077, "cont_w0_exact": true, "ok": true}
- **E5_camedit**: {"status": "complete", "trimmed": [], "per_unit_s": 19.410767793655396}
- **E6_generation**: {"status": "complete", "trimmed": [], "per_unit_s": 4.739123821258545}
- **E7_tfg_smoke**: {"rho_mu_0_scene": 0.0004215836524963379, "rho_mu_0_ok": true, "reading_unguided": 2.5960142011172138e-05, "reading_rho": 2.4471262804581784e-05, "reading_mu": 2.7943899112869985e-05, "target": 3.0000208200508496, "rho_ok": false, "mu_ok": true, "ok": true}
- **E8_tfg_screen**: {"status": "complete", "trimmed": [], "per_unit_s": 23.396740674972534}

### E1_audit

```
{
 "mid": {
  "dim": 81920,
  "hook_dim": 81920,
  "finite": true,
  "cos_d_draw": 0.9776330590248108,
  "from_slim": true,
  "val_auc_d": 0.9983340274885464,
  "val_pacc_d": 1.0,
  "val_auc_d_raw": 0.997917534360683,
  "val_pacc_d_raw": 1.0,
  "test_auc_d": 1.0,
  "test_pacc_d": 1.0,
  "test_auc_d_raw": 0.9996155324875048,
  "test_pacc_d_raw": 1.0,
  "sign_ok": true,
  "ok": true
 },
 "attn": {
  "dim": 327680,
  "hook_dim": 327680,
  "finite": true,
  "cos_d_draw": 0.981460452079773,
  "from_slim": true,
  "val_auc_d": 0.9945855893377759,
  "val_pacc_d": 1.0,
  "val_auc_d_raw": 0.9954185755935027,
  "val_pacc_d_raw": 1.0,
  "test_auc_d": 0.9996155324875048,
  "test_pacc_d": 1.0,
  "test_auc_d_raw": 1.0,
  "test_pacc_d_raw": 1.0,
  "sign_ok": true,
  "ok": true
 },
 "late": {
  "dim": 655360,
  "hook_dim": 655360,
  "finite": true,
  "cos_d_draw": 0.9806548357009888,
  "from_slim": true,
  "val_auc_d": 0.9991670137442732,
  "val_pacc_d": 1.0,
  "val_auc_d_raw": 0.9991670137442732,
  "val_pacc_d_raw": 1.0,
  "test_auc_d": 1.0,
  "test_pacc_d": 1.0,
  "test_auc_d_raw": 1.0,
  "test_pacc_d_raw": 1.0,
  "sign_ok": true,
  "ok": true
 },
 "enc": {
  "dim": 81920,
  "hook_dim": 81920,
  "finite": true,
  "cos_d_draw": 0.9331929683685303,
  "from_slim": false,
  "val_auc_d": 0.997917534360683,
  "val_pacc_d": 1.0,
  "val_auc_d_raw": 0.997917534360683,
  "val_pacc_d_raw": 1.0,
  "test_auc_d": 0.9988465974625144,
  "test_pacc_d": 1.0,
  "test_auc_d_raw": 0.9992310649750096,
  "test_pacc_d_raw": 1.0,
  "sign_ok": true,
  "ok": true
 }
}
```

### E3_encoder

```
{
 "n": {
  "train": 221,
  "val": 49,
  "test": 51
 },
 "sigma": 0.3439318154890305,
 "dim": 81920,
 "upstream_val_auc": 0.9975010412328197,
 "test_auc_raw": 0.9988465974625144,
 "test_pacc": 1.0,
 "split_half_cos": 0.8348633050918579,
 "cos_half_orig": [
  0.948104739189148,
  0.9504865407943726
 ],
 "ok": true,
 "shuf1_frac_true_blur": 0.5158371040723982,
 "shuf2_frac_true_blur": 0.502262443438914
}
```

### E4_smoke

```
{
 "w0_exact": true,
 "s0_exact": true,
 "reproducible": true,
 "w_changes_output": true,
 "s_changes_output": true,
 "act_steps_ok": true,
 "na_steps_ok": true,
 "both_steps_ok": true,
 "shuf_matched": true,
 "finite": true,
 "edit_sizes": {
  "layer": "enc",
  "w": 0.7,
  "s": 4.0,
  "act_steps": [
   20,
   21,
   22,
   23,
   24,
   25,
   26,
   27,
   28,
   29,
   30,
   31,
   32,
   33,
   34,
   35,
   36,
   37,
   38,
   39,
   40,
   41,
   42,
   43,
   44,
   45,
   46,
   47,
   48,
   49
  ],
  "na_steps": [],
  "eps_rel_med": 0.02244374342262745,
  "x0_rel_med": 0.08811656013131142,
  "na_rel_med": null,
  "na_native_ratio_med": null
 },
 "na_sizes": {
  "act_steps": [],
  "na_steps": [
   0,
   1,
   2,
   3,
   4,
   5,
   6,
   7,
   8,
   9,
   10,
   11,
   12,
   13,
   14
  ],
  "eps_rel_med": null,
  "x0_rel_med": null,
  "na_rel_med": 0.30866432189941406,
  "na_native_ratio_med": null
 },
 "shuf_native_ratio_med": 0.6148475408554077,
 "cont_w0_exact": true,
 "ok": true
}
```

### E7_tfg_smoke

```
{
 "rho_mu_0_scene": 0.0004215836524963379,
 "rho_mu_0_ok": true,
 "ref_readings_first_last": [
  0.00042453224887140095,
  0.04012748971581459
 ],
 "reading_unguided": 2.5960142011172138e-05,
 "reading_rho": 2.4471262804581784e-05,
 "reading_mu": 2.7943899112869985e-05,
 "target": 3.0000208200508496,
 "rho_ok": false,
 "mu_ok": true,
 "ok": true
}
```

## E5 CamEdit component test

| arm | final: measurable | r med [IQR] | |r − r_target| med | DINOv2 med | ΔE med | immediate r med | x0 edit size | ε change | NA size |
|---|---|---|---|---|---|---|---|---|---|
| none | 10/12 | 0.00 [0.00, 0.00] | 4.56 | 0.000 | 0.00 | – | – | – | – |
| act|enc|w0.7|s12 | 0/12 | – [–, –] | – | 0.320 | 3.60 | – | 0.219 | 0.0331 | – |
| act|enc|w0.7|s4 | 7/12 | 0.25 [0.13, 0.76] | 4.29 | 0.155 | 1.77 | 0.25 | 0.084 | 0.0347 | – |
| act|enc|w1.4|s12 | 0/12 | – [–, –] | – | 0.471 | 4.84 | – | 0.285 | 0.0478 | – |
| act|enc|w1.4|s4 | 5/12 | 1.16 [0.53, 1.18] | 4.07 | 0.317 | 2.61 | 0.65 | 0.132 | 0.0586 | – |
| act|mid|w0.7|s4 | 8/12 | 0.19 [0.00, 0.34] | 4.26 | 0.170 | 1.38 | 0.25 | 0.071 | 0.0314 | – |
| both|enc|w0.7|s12 | 1/12 | 1.11 [1.11, 1.11] | 2.96 | 0.333 | 3.74 | 1.33 | 0.213 | 0.0335 | 0.152 |
| both|enc|w0.7|s4 | 6/12 | 0.94 [0.83, 1.08] | 3.62 | 0.162 | 1.91 | 1.33 | 0.087 | 0.0355 | 0.159 |
| both|enc|w1.4|s12 | 0/12 | – [–, –] | – | 0.469 | 4.90 | 1.33 | 0.295 | 0.0474 | 0.144 |
| both|enc|w1.4|s4 | 5/12 | 1.22 [1.01, 1.46] | 4.03 | 0.331 | 2.85 | 1.33 | 0.134 | 0.0584 | 0.158 |
| both|mid|w0.7|s4 | 6/12 | 0.13 [0.00, 0.66] | 4.19 | 0.175 | 1.66 | 1.33 | 0.073 | 0.0308 | 0.159 |
| na | 9/12 | 0.13 [0.00, 0.25] | 4.44 | 0.030 | 0.75 | 1.33 | – | – | 0.160 |
| na_shuf1 | 9/12 | 0.00 [0.00, 0.13] | 4.44 | 0.035 | 1.00 | 1.04 | – | – | 0.183 |
| na_shuf2 | 9/12 | 0.00 [0.00, 0.13] | 4.31 | 0.040 | 0.91 | 0.86 | – | – | 0.181 |
| rand1|enc|w0.7|s12 | 10/12 | 0.13 [0.00, 0.80] | 4.03 | 0.158 | 1.56 | 0.13 | 0.076 | 0.0111 | – |
| rand1|enc|w0.7|s4 | 10/12 | 0.00 [0.00, 0.22] | 4.50 | 0.053 | 0.63 | 0.00 | 0.028 | 0.0120 | – |
| rand1|enc|w1.4|s12 | 2/12 | 0.86 [0.75, 0.97] | 3.43 | 0.295 | 2.83 | 2.02 | 0.153 | 0.0246 | – |
| rand1|enc|w1.4|s4 | 9/12 | 0.25 [0.13, 0.63] | 4.31 | 0.138 | 1.48 | 0.25 | 0.055 | 0.0248 | – |
| rand1|mid|w0.7|s4 | 10/12 | 0.13 [0.03, 0.13] | 4.38 | 0.040 | 0.56 | 0.00 | 0.026 | 0.0115 | – |
| rand2|enc|w0.7|s12 | 8/12 | 0.19 [0.00, 0.31] | 4.38 | 0.117 | 1.34 | 0.19 | 0.066 | 0.0099 | – |
| rand2|enc|w0.7|s4 | 10/12 | 0.19 [0.03, 0.25] | 4.38 | 0.040 | 0.51 | 0.13 | 0.024 | 0.0107 | – |
| rand2|enc|w1.4|s12 | 2/12 | 0.88 [0.77, 1.00] | 3.55 | 0.283 | 2.88 | 1.80 | 0.176 | 0.0265 | – |
| rand2|enc|w1.4|s4 | 9/12 | 0.25 [0.00, 0.25] | 4.44 | 0.155 | 1.34 | 0.25 | 0.059 | 0.0271 | – |
| rand_both|enc|w0.7|s12 | 6/12 | 0.65 [0.31, 0.84] | 3.90 | 0.161 | 1.74 | 1.33 | 0.075 | 0.0116 | 0.159 |
| rand_both|enc|w0.7|s4 | 9/12 | 0.13 [0.00, 0.25] | 4.43 | 0.075 | 0.98 | 1.33 | 0.028 | 0.0121 | 0.160 |
| rand_both|enc|w1.4|s12 | 2/12 | 0.94 [0.79, 1.09] | 3.43 | 0.308 | 3.17 | 1.33 | 0.166 | 0.0260 | 0.157 |
| rand_both|enc|w1.4|s4 | 8/12 | 0.64 [0.43, 0.89] | 3.91 | 0.156 | 1.67 | 1.33 | 0.057 | 0.0260 | 0.160 |

**Component question** (final level; paired added radius; exact sign tests, unadjusted):

| component | control | n both | wins | losses | p | blur (med ≥ 0.5, ≥ 8 meas.) | preserved | credible |
|---|---|---|---|---|---|---|---|---|
| na | na_shuf1 | 9 | 4 | 2 | 0.688 | False | True | |
| na | na_shuf2 | 9 | 3 | 3 | 1.000 | False | True  **False** |
| act|mid|w0.7|s4 | rand1|mid|w0.7|s4 | 8 | 5 | 3 | 0.727 | False | False | |
| act|mid|w0.7|s4 | rand2|mid|w0.7|s4 | 0 | 0 | 0 | 1.000 | False | False  **False** |
| both|mid|w0.7|s4 | rand_both|mid|w0.7|s4 | 0 | 0 | 0 | 1.000 | False | False  **False** |
| act|enc|w0.7|s4 | rand1|enc|w0.7|s4 | 7 | 5 | 1 | 0.219 | False | False | |
| act|enc|w0.7|s4 | rand2|enc|w0.7|s4 | 7 | 5 | 2 | 0.453 | False | False  **False** |
| both|enc|w0.7|s4 | rand_both|enc|w0.7|s4 | 6 | 5 | 1 | 0.219 | False | False  **False** |
| act|enc|w1.4|s12 | rand1|enc|w1.4|s12 | 0 | 0 | 0 | 1.000 | False | False | |
| act|enc|w1.4|s12 | rand2|enc|w1.4|s12 | 0 | 0 | 0 | 1.000 | False | False  **False** |
| both|enc|w1.4|s12 | rand_both|enc|w1.4|s12 | 0 | 0 | 0 | 1.000 | False | False  **False** |
| act|enc|w0.7|s12 | rand1|enc|w0.7|s12 | 0 | 0 | 0 | 1.000 | False | False | |
| act|enc|w0.7|s12 | rand2|enc|w0.7|s12 | 0 | 0 | 0 | 1.000 | False | False  **False** |
| both|enc|w0.7|s12 | rand_both|enc|w0.7|s12 | 1 | 1 | 0 | 1.000 | False | False  **False** |
| act|enc|w1.4|s4 | rand1|enc|w1.4|s4 | 5 | 3 | 1 | 0.625 | False | False | |
| act|enc|w1.4|s4 | rand2|enc|w1.4|s4 | 5 | 4 | 1 | 0.375 | False | False  **False** |
| both|enc|w1.4|s4 | rand_both|enc|w1.4|s4 | 5 | 4 | 1 | 0.375 | False | False  **False** |

## E6 encoder generation screen

| config | n | **on target ∧ preserved** | on target | preserved | measurable | redraws | |r − 3| med [IQR] (meas.) | scene med (meas.) | scene med (all) | x0 edit size | ε change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| na+rand1|enc|w0.7|s12 | 10 | **1** | 2 | 2 | 5 | 5 | 1.86 [1.12, 2.06] | 0.129 | 0.234 | 0.065 | 0.0061 |
| na+rand1|enc|w0.7|s4 | 10 | **1** | 2 | 3 | 5 | 5 | 1.99 [0.69, 2.17] | 0.120 | 0.235 | 0.022 | 0.0062 |
| na | 10 | **1** | 2 | 3 | 5 | 5 | 2.01 [0.72, 2.20] | 0.128 | 0.232 | – | – |
| rand1|enc|w1.4|s4 | 10 | **1** | 1 | 7 | 7 | 2 | 2.75 [2.43, 3.00] | 0.074 | 0.089 | 0.054 | 0.0153 |
| rand2|enc|w1.4|s4 | 10 | **1** | 1 | 8 | 8 | 1 | 2.81 [2.69, 3.00] | 0.084 | 0.100 | 0.058 | 0.0167 |
| rand2|enc|w0.7|s12 | 10 | **1** | 1 | 7 | 8 | 2 | 2.87 [2.75, 3.00] | 0.097 | 0.122 | 0.070 | 0.0063 |
| rand1|enc|w0.7|s4 | 10 | **1** | 1 | 9 | 10 | 0 | 2.87 [2.75, 2.97] | 0.030 | 0.030 | 0.022 | 0.0059 |
| na+act|enc|w1.4|s4 | 10 | **0** | 2 | 0 | 3 | 7 | 0.15 [0.08, 1.03] | 0.240 | 0.316 | 0.150 | 0.0439 |
| act|enc|w1.4|s4 | 10 | **0** | 2 | 0 | 3 | 7 | 0.59 [0.34, 1.73] | 0.225 | 0.256 | 0.153 | 0.0404 |
| act|enc|w0.7|s12 | 10 | **0** | 1 | 0 | 1 | 9 | 1.08 [1.08, 1.08] | 0.309 | 0.308 | 0.238 | 0.0245 |
| na+act|enc|w0.7|s12 | 10 | **0** | 0 | 0 | 1 | 9 | 1.51 [1.51, 1.51] | 0.297 | 0.378 | 0.262 | 0.0270 |
| na+act|enc|w0.7|s4 | 10 | **0** | 2 | 1 | 5 | 5 | 1.74 [0.70, 1.87] | 0.194 | 0.274 | 0.095 | 0.0286 |
| na+rand1|enc|w1.4|s12 | 10 | **0** | 0 | 0 | 4 | 6 | 1.83 [1.73, 2.72] | 0.187 | 0.285 | 0.154 | 0.0148 |
| rand1|enc|w1.4|s12 | 10 | **0** | 0 | 0 | 4 | 6 | 1.98 [1.77, 2.30] | 0.171 | 0.241 | 0.158 | 0.0141 |
| rand2|enc|w1.4|s12 | 10 | **0** | 0 | 0 | 4 | 6 | 2.20 [2.00, 2.50] | 0.200 | 0.241 | 0.155 | 0.0145 |
| na+rand1|enc|w1.4|s4 | 10 | **0** | 1 | 2 | 5 | 5 | 2.25 [1.92, 2.51] | 0.160 | 0.228 | 0.059 | 0.0174 |
| act|enc|w0.7|s4 | 10 | **0** | 0 | 4 | 7 | 3 | 2.75 [1.89, 2.75] | 0.139 | 0.149 | 0.097 | 0.0248 |
| rand2|enc|w0.7|s4 | 10 | **0** | 0 | 9 | 9 | 0 | 2.75 [2.75, 3.00] | 0.045 | 0.054 | 0.024 | 0.0066 |
| rand1|enc|w0.7|s12 | 10 | **0** | 0 | 7 | 9 | 1 | 2.75 [2.75, 3.00] | 0.088 | 0.095 | 0.067 | 0.0061 |
| none | 10 | **0** | 0 | 10 | 10 | 0 | 3.00 [2.78, 3.00] | 0.003 | 0.003 | – | – |
| act|enc|w1.4|s12 | 10 | **0** | 0 | 0 | 0 | 10 | – [–, –] | – | 0.446 | 0.402 | 0.0376 |
| na+act|enc|w1.4|s12 | 10 | **0** | 0 | 0 | 0 | 10 | – [–, –] | – | 0.487 | 0.409 | 0.0393 |

**Learned vs matched random** (paired |r − 3|; unmeasurable counted worst; exact sign test, unadjusted):

| learned | control | better | worse | ties | p |
|---|---|---|---|---|---|
| act|enc|w0.7|s4 | rand1|enc|w0.7|s4 | 6 | 4 | 0 | 0.754 |
| act|enc|w0.7|s4 | rand2|enc|w0.7|s4 | 6 | 3 | 1 | 0.508 |
| na+act|enc|w0.7|s4 | na+rand1|enc|w0.7|s4 | 4 | 1 | 5 | 0.375 |
| act|enc|w1.4|s12 | rand1|enc|w1.4|s12 | 0 | 4 | 6 | 0.125 |
| act|enc|w1.4|s12 | rand2|enc|w1.4|s12 | 0 | 4 | 6 | 0.125 |
| na+act|enc|w1.4|s12 | na+rand1|enc|w1.4|s12 | 0 | 4 | 6 | 0.125 |
| act|enc|w0.7|s12 | rand1|enc|w0.7|s12 | 1 | 8 | 1 | 0.039 |
| act|enc|w0.7|s12 | rand2|enc|w0.7|s12 | 1 | 7 | 2 | 0.070 |
| na+act|enc|w0.7|s12 | na+rand1|enc|w0.7|s12 | 0 | 5 | 5 | 0.062 |
| act|enc|w1.4|s4 | rand1|enc|w1.4|s4 | 3 | 4 | 3 | 1.000 |
| act|enc|w1.4|s4 | rand2|enc|w1.4|s4 | 3 | 5 | 2 | 0.727 |
| na+act|enc|w1.4|s4 | na+rand1|enc|w1.4|s4 | 3 | 2 | 5 | 1.000 |

## E8 repaired-TFG screen

| config | n | **on target ∧ preserved** | on target | preserved | measurable | redraws | |r − 3| med [IQR] (meas.) | scene med (meas.) | scene med (all) | x0 edit size | ε change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rep_mu_2 | 10 | **1** | 1 | 5 | 5 | 3 | 2.25 [1.86, 2.39] | 0.125 | 0.149 | – | – |
| rep_mu_8 | 10 | **0** | 1 | 1 | 1 | 8 | 0.62 [0.62, 0.62] | 0.163 | 0.270 | – | – |
| historical | 10 | **0** | 1 | 4 | 6 | 3 | 2.50 [1.63, 2.75] | 0.111 | 0.144 | – | – |