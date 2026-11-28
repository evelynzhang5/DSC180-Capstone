# Stage 2 component ablation, all 12 planned pairs (descriptive companion to the frozen verdict in `stages/s2_complete.json`)

The frozen verdict is in `stages/s2_complete.json` (valid; no credible learned blur response). This file is descriptive only; no test is applied and no multiple-comparison adjustment is needed because no p-value is used to decide anything.

## Checks on the pairs that ran

- Zero edit bit-identical: 24/24 (immediate and final, both persistence modes).
- All outputs finite: True.
- Blur-measurable pairs (≥ 2 good texture tiles in the blur region of the immediate reference): 10/12; need ≥ 10.
- Known disk blur recovered: r = 1 within ±0.5 in 10/10; r = 3 within ±1.0 in 10/10.
- Real CamEdit blurred counterpart reads ≥ 0.5 px: 10/12 (need ≥ 8/12).

| pair | tiles | disk 1 px | disk 3 px | CamEdit blurred |
|---|---|---|---|---|
| 0076853 | 0 | – | – | – |
| 0043536 | 8 | 1.20 | 3.03 | 6.59 |
| 0061109 | 8 | 1.19 | 3.02 | 3.75 |
| 0048063 | 5 | 1.19 | 3.03 | 4.82 |
| 0052904 | 8 | 1.17 | 3.01 | 4.32 |
| 0084926 | 8 | 1.18 | 3.00 | 4.27 |
| 0080002 | 4 | 1.18 | 3.00 | 5.14 |
| 0005341 | 8 | 1.20 | 3.03 | 3.92 |
| 0084603 | 4 | 1.19 | 3.02 | 3.67 |
| 0061997 | 1 | – | – | – |
| 0073154 | 6 | 1.19 | 3.02 | 3.34 |
| 0079679 | 7 | 1.15 | 3.00 | 3.01 |

## Per component (layer `mid`), medians over pairs

r = disk-fit added radius on measurable pairs (n shown); DoG = blur-region detail ratio (1 = unchanged, lower = less detail); focus = log DoG ratio in the focus region (0 = unchanged); DINO = DINOv2 patch change 1 − cos; ΔE = low-pass colour change. Edit size = ‖term‖ / ‖x0c‖ at k_c.

### Level `imm`

| component | m | sign | measurable | r med | DoG blur | focus | DINO | ΔE | edit size |
|---|---|---|---|---|---|---|---|---|---|
| na | 0.5 | + | 9/12 | 0.13 | 0.93 | -0.014 | 0.030 | 0.84 | 0.087 |
| na | 0.5 | − | 9/12 | 0.00 | 1.11 | 0.017 | 0.031 | 0.84 | 0.087 |
| na | 1 | + | 8/12 | 1.00 | 0.92 | -0.005 | 0.082 | 1.71 | 0.173 |
| na | 1 | − | 6/12 | 0.25 | 1.27 | 0.058 | 0.083 | 1.71 | 0.173 |
| act | 0.5 | + | 10/12 | 0.13 | 1.00 | 0.006 | 0.006 | 0.21 | 0.021 |
| act | 0.5 | − | 10/12 | 0.13 | 0.99 | -0.004 | 0.004 | 0.16 | 0.014 |
| act | 1 | + | 10/12 | 0.06 | 1.01 | 0.014 | 0.016 | 0.41 | 0.042 |
| act | 1 | − | 10/12 | 0.13 | 0.99 | -0.007 | 0.009 | 0.32 | 0.029 |
| rand_act | 0.5 | + | 10/12 | 0.13 | 1.00 | 0.002 | 0.001 | 0.08 | 0.007 |
| rand_act | 0.5 | − | 10/12 | 0.06 | 1.00 | -0.001 | 0.001 | 0.09 | 0.008 |
| rand_act | 1 | + | 10/12 | 0.00 | 1.00 | 0.004 | 0.003 | 0.17 | 0.014 |
| rand_act | 1 | − | 10/12 | 0.06 | 1.00 | -0.000 | 0.003 | 0.18 | 0.015 |
| full | 0.5 | + | 9/12 | 0.13 | 0.93 | -0.008 | 0.034 | 0.90 | 0.088 |
| full | 0.5 | − | 9/12 | 0.00 | 1.10 | 0.010 | 0.033 | 0.86 | 0.088 |
| full | 1 | + | 8/12 | 1.05 | 0.92 | 0.006 | 0.089 | 1.82 | 0.177 |
| full | 1 | − | 6/12 | 0.19 | 1.25 | 0.063 | 0.093 | 1.75 | 0.175 |
| rand_full | 0.5 | + | 9/12 | 0.13 | 0.93 | -0.014 | 0.030 | 0.84 | 0.087 |
| rand_full | 0.5 | − | 9/12 | 0.00 | 1.10 | 0.017 | 0.032 | 0.84 | 0.087 |
| rand_full | 1 | + | 8/12 | 1.02 | 0.92 | -0.000 | 0.083 | 1.72 | 0.174 |
| rand_full | 1 | − | 6/12 | 0.25 | 1.26 | 0.059 | 0.084 | 1.72 | 0.174 |

### Level `final_one`

| component | m | sign | measurable | r med | DoG blur | focus | DINO | ΔE | edit size |
|---|---|---|---|---|---|---|---|---|---|
| na | 0.5 | + | 10/12 | 0.13 | 0.99 | -0.003 | 0.001 | 0.09 | 0.087 |
| na | 0.5 | − | 10/12 | 0.13 | 1.01 | 0.003 | 0.001 | 0.09 | 0.087 |
| na | 1 | + | 10/12 | 0.13 | 0.98 | -0.005 | 0.002 | 0.17 | 0.173 |
| na | 1 | − | 10/12 | 0.13 | 1.02 | 0.006 | 0.002 | 0.17 | 0.173 |
| act | 0.5 | + | 10/12 | 0.13 | 1.00 | 0.001 | 0.000 | 0.03 | 0.021 |
| act | 0.5 | − | 10/12 | 0.13 | 1.00 | -0.000 | 0.000 | 0.02 | 0.014 |
| act | 1 | + | 10/12 | 0.13 | 1.00 | 0.002 | 0.001 | 0.06 | 0.042 |
| act | 1 | − | 10/12 | 0.13 | 1.00 | -0.001 | 0.001 | 0.04 | 0.029 |
| rand_act | 0.5 | + | 10/12 | 0.00 | 1.00 | 0.000 | 0.000 | 0.01 | 0.007 |
| rand_act | 0.5 | − | 10/12 | 0.00 | 1.00 | -0.000 | 0.000 | 0.01 | 0.008 |
| rand_act | 1 | + | 10/12 | 0.00 | 1.00 | 0.001 | 0.000 | 0.02 | 0.014 |
| rand_act | 1 | − | 10/12 | 0.00 | 1.00 | 0.000 | 0.000 | 0.03 | 0.015 |
| full | 0.5 | + | 10/12 | 0.13 | 0.99 | -0.002 | 0.001 | 0.09 | 0.088 |
| full | 0.5 | − | 10/12 | 0.13 | 1.01 | 0.003 | 0.001 | 0.09 | 0.088 |
| full | 1 | + | 10/12 | 0.13 | 0.98 | -0.005 | 0.002 | 0.18 | 0.177 |
| full | 1 | − | 10/12 | 0.13 | 1.02 | 0.006 | 0.002 | 0.18 | 0.175 |
| rand_full | 0.5 | + | 10/12 | 0.13 | 0.99 | -0.002 | 0.001 | 0.09 | 0.087 |
| rand_full | 0.5 | − | 10/12 | 0.13 | 1.01 | 0.003 | 0.001 | 0.09 | 0.087 |
| rand_full | 1 | + | 10/12 | 0.13 | 0.98 | -0.005 | 0.002 | 0.17 | 0.174 |
| rand_full | 1 | − | 10/12 | 0.13 | 1.02 | 0.006 | 0.002 | 0.17 | 0.174 |

### Level `final_all`

| component | m | sign | measurable | r med | DoG blur | focus | DINO | ΔE | edit size |
|---|---|---|---|---|---|---|---|---|---|
| na | 0.5 | + | 9/12 | 0.13 | 0.92 | -0.010 | 0.028 | 0.98 | 0.087 |
| na | 0.5 | − | 5/12 | 0.13 | 1.33 | 0.091 | 0.073 | 1.89 | 0.087 |
| na | 1 | + | 8/12 | 0.43 | 0.90 | -0.005 | 0.049 | 1.45 | 0.173 |
| na | 1 | − | 0/12 | – | 2.63 | 0.594 | 0.279 | 5.82 | 0.173 |
| act | 0.5 | + | 10/12 | 0.13 | 1.00 | 0.004 | 0.004 | 0.17 | 0.021 |
| act | 0.5 | − | 10/12 | 0.13 | 0.99 | -0.002 | 0.003 | 0.13 | 0.014 |
| act | 1 | + | 10/12 | 0.13 | 1.01 | 0.010 | 0.013 | 0.35 | 0.042 |
| act | 1 | − | 10/12 | 0.13 | 0.99 | -0.004 | 0.007 | 0.25 | 0.029 |
| rand_act | 0.5 | + | 10/12 | 0.13 | 1.00 | 0.001 | 0.001 | 0.06 | 0.007 |
| rand_act | 0.5 | − | 10/12 | 0.13 | 1.00 | 0.000 | 0.001 | 0.07 | 0.008 |
| rand_act | 1 | + | 10/12 | 0.19 | 1.00 | 0.003 | 0.002 | 0.13 | 0.014 |
| rand_act | 1 | − | 10/12 | 0.06 | 1.00 | 0.000 | 0.002 | 0.13 | 0.015 |
| full | 0.5 | + | 9/12 | 0.25 | 0.92 | -0.006 | 0.030 | 1.00 | 0.088 |
| full | 0.5 | − | 5/12 | 0.13 | 1.32 | 0.093 | 0.074 | 1.89 | 0.088 |
| full | 1 | + | 8/12 | 0.57 | 0.90 | 0.003 | 0.056 | 1.51 | 0.177 |
| full | 1 | − | 0/12 | – | 2.60 | 0.593 | 0.286 | 5.83 | 0.175 |
| rand_full | 0.5 | + | 9/12 | 0.13 | 0.92 | -0.009 | 0.028 | 0.98 | 0.087 |
| rand_full | 0.5 | − | 5/12 | 0.13 | 1.32 | 0.091 | 0.073 | 1.89 | 0.087 |
| rand_full | 1 | + | 8/12 | 0.43 | 0.90 | 0.000 | 0.051 | 1.46 | 0.174 |
| rand_full | 1 | − | 0/12 | – | 2.62 | 0.590 | 0.281 | 5.82 | 0.174 |

## Learned vs matched random, paired (sign +), descriptive

Wins = pairs where the learned edit's added radius exceeds the random edit's, among pairs measurable for both. The frozen rule would need ≥ 10 wins at n = 12; with ≤ 8 measurable pairs it cannot be met.

| comparison | m | level | n both | learned − random (median px) | wins | losses |
|---|---|---|---|---|---|---|
| act vs rand_act | 0.5 | imm | 10 | 0.00 | 5 | 4 |
| act vs rand_act | 0.5 | final_one | 10 | 0.00 | 5 | 3 |
| act vs rand_act | 0.5 | final_all | 10 | 0.00 | 5 | 4 |
| act vs rand_act | 1 | imm | 10 | 0.00 | 4 | 2 |
| act vs rand_act | 1 | final_one | 10 | 0.06 | 5 | 2 |
| act vs rand_act | 1 | final_all | 10 | -0.00 | 4 | 5 |
| full vs rand_full | 0.5 | imm | 9 | -0.00 | 1 | 6 |
| full vs rand_full | 0.5 | final_one | 10 | 0.00 | 3 | 4 |
| full vs rand_full | 0.5 | final_all | 9 | 0.00 | 4 | 3 |
| full vs rand_full | 1 | imm | 8 | 0.01 | 5 | 3 |
| full vs rand_full | 1 | final_one | 10 | -0.00 | 2 | 5 |
| full vs rand_full | 1 | final_all | 8 | -0.00 | 3 | 4 |
