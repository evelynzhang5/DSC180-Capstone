# Stage 2 component ablation: descriptive only (capped at 10 of 12 pairs)

The frozen Stage 2 decision was not made (the stage hit its 1.0 GPU-hour cap after 10 pairs, and only 8 pairs were blur-measurable where the checks need ≥ 10). Nothing below is a verdict; no test is applied and no multiple-comparison adjustment is needed because no p-value is used to decide anything.

## Checks on the pairs that ran

- Zero edit bit-identical: 20/20 (immediate and final, both persistence modes).
- All outputs finite: True.
- Blur-measurable pairs (≥ 2 good texture tiles in the blur region of the immediate reference): 8/10; need ≥ 10.
- Known disk blur recovered: r = 1 within ±0.5 in 8/8; r = 3 within ±1.0 in 8/8.
- Real CamEdit blurred counterpart reads ≥ 0.5 px: 8/10 (need ≥ 8/12).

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

## Per component (layer `mid`), medians over pairs

r = disk-fit added radius on measurable pairs (n shown); DoG = blur-region detail ratio (1 = unchanged, lower = less detail); focus = log DoG ratio in the focus region (0 = unchanged); DINO = DINOv2 patch change 1 − cos; ΔE = low-pass colour change. Edit size = ‖term‖ / ‖x0c‖ at k_c.

### Level `imm`

| component | m | sign | measurable | r med | DoG blur | focus | DINO | ΔE | edit size |
|---|---|---|---|---|---|---|---|---|---|
| na | 0.5 | + | 7/10 | 0.13 | 0.92 | -0.009 | 0.035 | 0.96 | 0.094 |
| na | 0.5 | − | 7/10 | 0.00 | 1.13 | 0.014 | 0.033 | 0.96 | 0.094 |
| na | 1 | + | 7/10 | 1.04 | 0.90 | 0.011 | 0.085 | 1.95 | 0.189 |
| na | 1 | − | 5/10 | 0.25 | 1.36 | 0.052 | 0.089 | 1.98 | 0.189 |
| act | 0.5 | + | 8/10 | 0.13 | 1.00 | 0.006 | 0.006 | 0.22 | 0.021 |
| act | 0.5 | − | 8/10 | 0.06 | 0.99 | -0.004 | 0.004 | 0.16 | 0.014 |
| act | 1 | + | 8/10 | 0.13 | 1.01 | 0.014 | 0.016 | 0.43 | 0.042 |
| act | 1 | − | 8/10 | 0.06 | 0.99 | -0.007 | 0.009 | 0.32 | 0.029 |
| rand_act | 0.5 | + | 8/10 | 0.13 | 1.00 | 0.002 | 0.001 | 0.09 | 0.008 |
| rand_act | 0.5 | − | 8/10 | 0.06 | 1.00 | -0.001 | 0.001 | 0.09 | 0.008 |
| rand_act | 1 | + | 8/10 | 0.00 | 1.00 | 0.004 | 0.003 | 0.18 | 0.015 |
| rand_act | 1 | − | 8/10 | 0.06 | 1.00 | -0.000 | 0.004 | 0.18 | 0.016 |
| full | 0.5 | + | 7/10 | 0.13 | 0.92 | 0.000 | 0.039 | 1.01 | 0.097 |
| full | 0.5 | − | 7/10 | 0.00 | 1.13 | 0.006 | 0.036 | 0.97 | 0.095 |
| full | 1 | + | 7/10 | 1.06 | 0.90 | 0.028 | 0.092 | 2.06 | 0.194 |
| full | 1 | − | 5/10 | 0.25 | 1.32 | 0.040 | 0.093 | 2.00 | 0.191 |
| rand_full | 0.5 | + | 7/10 | 0.13 | 0.92 | -0.009 | 0.036 | 0.96 | 0.095 |
| rand_full | 0.5 | − | 7/10 | 0.00 | 1.13 | 0.014 | 0.034 | 0.97 | 0.095 |
| rand_full | 1 | + | 7/10 | 1.04 | 0.90 | 0.014 | 0.087 | 1.96 | 0.189 |
| rand_full | 1 | − | 5/10 | 0.25 | 1.36 | 0.044 | 0.090 | 1.99 | 0.189 |

### Level `final_one`

| component | m | sign | measurable | r med | DoG blur | focus | DINO | ΔE | edit size |
|---|---|---|---|---|---|---|---|---|---|
| na | 0.5 | + | 8/10 | 0.06 | 0.99 | -0.002 | 0.001 | 0.09 | 0.094 |
| na | 0.5 | − | 8/10 | 0.19 | 1.01 | 0.002 | 0.001 | 0.10 | 0.094 |
| na | 1 | + | 8/10 | 0.13 | 0.98 | -0.003 | 0.002 | 0.19 | 0.189 |
| na | 1 | − | 8/10 | 0.13 | 1.03 | 0.004 | 0.002 | 0.19 | 0.189 |
| act | 0.5 | + | 8/10 | 0.13 | 1.00 | 0.001 | 0.000 | 0.03 | 0.021 |
| act | 0.5 | − | 8/10 | 0.13 | 1.00 | -0.000 | 0.000 | 0.02 | 0.014 |
| act | 1 | + | 8/10 | 0.13 | 1.00 | 0.002 | 0.001 | 0.06 | 0.042 |
| act | 1 | − | 8/10 | 0.06 | 1.00 | -0.001 | 0.001 | 0.04 | 0.029 |
| rand_act | 0.5 | + | 8/10 | 0.00 | 1.00 | 0.000 | 0.000 | 0.01 | 0.008 |
| rand_act | 0.5 | − | 8/10 | 0.06 | 1.00 | -0.000 | 0.000 | 0.01 | 0.008 |
| rand_act | 1 | + | 8/10 | 0.00 | 1.00 | 0.001 | 0.000 | 0.03 | 0.015 |
| rand_act | 1 | − | 8/10 | 0.00 | 1.00 | 0.000 | 0.000 | 0.03 | 0.016 |
| full | 0.5 | + | 8/10 | 0.13 | 0.99 | -0.002 | 0.001 | 0.10 | 0.097 |
| full | 0.5 | − | 8/10 | 0.13 | 1.01 | 0.002 | 0.001 | 0.10 | 0.095 |
| full | 1 | + | 8/10 | 0.13 | 0.98 | -0.003 | 0.003 | 0.20 | 0.194 |
| full | 1 | − | 8/10 | 0.13 | 1.03 | 0.004 | 0.002 | 0.19 | 0.191 |
| rand_full | 0.5 | + | 8/10 | 0.06 | 0.99 | -0.001 | 0.001 | 0.10 | 0.095 |
| rand_full | 0.5 | − | 8/10 | 0.19 | 1.01 | 0.002 | 0.001 | 0.10 | 0.095 |
| rand_full | 1 | + | 8/10 | 0.13 | 0.98 | -0.002 | 0.002 | 0.19 | 0.189 |
| rand_full | 1 | − | 8/10 | 0.19 | 1.03 | 0.004 | 0.002 | 0.19 | 0.189 |

### Level `final_all`

| component | m | sign | measurable | r med | DoG blur | focus | DINO | ΔE | edit size |
|---|---|---|---|---|---|---|---|---|---|
| na | 0.5 | + | 7/10 | 0.13 | 0.91 | -0.004 | 0.029 | 1.10 | 0.094 |
| na | 0.5 | − | 4/10 | 0.19 | 1.42 | 0.081 | 0.075 | 2.16 | 0.094 |
| na | 1 | + | 7/10 | 0.60 | 0.88 | 0.007 | 0.051 | 1.63 | 0.189 |
| na | 1 | − | 0/10 | – | 2.84 | 0.503 | 0.292 | 6.73 | 0.189 |
| act | 0.5 | + | 8/10 | 0.13 | 1.00 | 0.004 | 0.004 | 0.17 | 0.021 |
| act | 0.5 | − | 8/10 | 0.13 | 0.99 | -0.002 | 0.003 | 0.13 | 0.014 |
| act | 1 | + | 8/10 | 0.13 | 1.01 | 0.010 | 0.013 | 0.35 | 0.042 |
| act | 1 | − | 8/10 | 0.13 | 0.99 | -0.004 | 0.007 | 0.25 | 0.029 |
| rand_act | 0.5 | + | 8/10 | 0.13 | 1.00 | 0.001 | 0.001 | 0.07 | 0.008 |
| rand_act | 0.5 | − | 8/10 | 0.13 | 1.00 | 0.000 | 0.001 | 0.07 | 0.008 |
| rand_act | 1 | + | 8/10 | 0.13 | 1.00 | 0.003 | 0.002 | 0.13 | 0.015 |
| rand_act | 1 | − | 8/10 | 0.13 | 1.00 | -0.000 | 0.003 | 0.14 | 0.016 |
| full | 0.5 | + | 7/10 | 0.13 | 0.91 | 0.002 | 0.031 | 1.11 | 0.097 |
| full | 0.5 | − | 4/10 | 0.19 | 1.41 | 0.082 | 0.076 | 2.16 | 0.095 |
| full | 1 | + | 7/10 | 0.88 | 0.88 | 0.018 | 0.057 | 1.69 | 0.194 |
| full | 1 | − | 0/10 | – | 2.83 | 0.505 | 0.296 | 6.74 | 0.191 |
| rand_full | 0.5 | + | 7/10 | 0.13 | 0.91 | -0.005 | 0.030 | 1.10 | 0.095 |
| rand_full | 0.5 | − | 4/10 | 0.19 | 1.41 | 0.077 | 0.076 | 2.16 | 0.095 |
| rand_full | 1 | + | 7/10 | 0.61 | 0.88 | 0.008 | 0.053 | 1.64 | 0.189 |
| rand_full | 1 | − | 0/10 | – | 2.84 | 0.498 | 0.293 | 6.74 | 0.189 |

## Learned vs matched random, paired (sign +), descriptive

Wins = pairs where the learned edit's added radius exceeds the random edit's, among pairs measurable for both. The frozen rule would need ≥ 10 wins at n = 12; with ≤ 8 measurable pairs it cannot be met.

| comparison | m | level | n both | learned − random (median px) | wins | losses |
|---|---|---|---|---|---|---|
| act vs rand_act | 0.5 | imm | 8 | 0.00 | 5 | 3 |
| act vs rand_act | 0.5 | final_one | 8 | 0.06 | 5 | 1 |
| act vs rand_act | 0.5 | final_all | 8 | 0.06 | 5 | 2 |
| act vs rand_act | 1 | imm | 8 | 0.00 | 4 | 2 |
| act vs rand_act | 1 | final_one | 8 | 0.13 | 5 | 1 |
| act vs rand_act | 1 | final_all | 8 | 0.00 | 4 | 3 |
| full vs rand_full | 0.5 | imm | 7 | -0.00 | 1 | 4 |
| full vs rand_full | 0.5 | final_one | 8 | 0.00 | 3 | 2 |
| full vs rand_full | 0.5 | final_all | 7 | 0.00 | 4 | 1 |
| full vs rand_full | 1 | imm | 7 | 0.01 | 4 | 3 |
| full vs rand_full | 1 | final_one | 8 | 0.00 | 2 | 3 |
| full vs rand_full | 1 | final_all | 7 | 0.00 | 3 | 3 |
