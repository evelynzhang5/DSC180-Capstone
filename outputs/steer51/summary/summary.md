# Study 3 part B summary (auto-generated)

GPU-h 1.19 (NVIDIA A30); stage {"status": "complete", "trimmed": [], "per_arm_s": 2.949786277917715, "n_eligible": 27, "n_eval": 29}

Evaluation pairs 29, eligible 27 (pre-outcome: reconstruction has >= 2 blur-region tiles).

## Calibration (8 calibration pairs; frozen before evaluation)

| w_L | learned m (median) | matched random w (j = 1..8) | calibration m ratio |
|---|---|---|---|
| 0.7 | 0.1977 | 1.69, 1.75, 1.81, 1.69, 1.88, 1.69, 1.81, 1.75 | 0.97, 0.99, 0.99, 1.01, 1.03, 0.97, 1.00, 0.98 |
| 0.35 | 0.0902 | 1.06, 1.12, 1.12, 1.00, 1.12, 1.00, 1.12, 1.19 | 1.00, 0.97, 1.00, 0.95, 1.00, 1.00, 1.02, 0.99 |
| 1.4 | 0.3607 | 6.00, 4.00, 4.00, 4.00, 6.00, 4.00, 4.00, 4.00 | 1.03, 0.97, 0.98, 0.98, 1.04, 0.96, 0.95, 0.99 |

## Achieved immediate output change on evaluation pairs (matching transfer; never retuned)

| w_L | learned m (median) | m ratio, output-matched random (median [IQR], pooled) | m ratio, equal-feature random |
|---|---|---|---|
| 0.7 | 0.2008 | 1.08 [0.91, 1.31] | 0.33 [0.29, 0.38] |
| 0.35 | 0.0872 | 1.27 [0.96, 1.67] | 0.33 [0.27, 0.43] |
| 1.4 | 0.3649 | 1.06 [0.99, 1.15] | 0.45 [0.38, 0.51] |

## Primary: blur specificity at matched output change (final level; exact sign test, Holm over 3)

| w_L | n | learned > matched-random median | losses | ties | median gain (px) | learned r med | matched r med | p | p (Holm) | supported |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.7 | 10 | 4 (40%) | 4 | 2 | 0.00 | 0.25 | 0.16 | 1.0000 | 1.0000 | **False** |
| 0.35 | 20 | 5 (25%) | 10 | 5 | -0.00 | 0.06 | 0.16 | 0.3018 | 0.9053 | **False** |
| 1.4 | 3 | 1 (33%) | 2 | 0 | -0.12 | 1.26 | 1.38 | 1.0000 | 1.0000 | **False** |

Rule: supported iff learned wins in >= 75% of pairs, Holm p < 0.05 and n >= 15.

## Secondary (descriptive, unadjusted)

| w_L | rank among matched (median share beaten) | DINOv2 learned − matched (median) | equal-feature: wins/losses, gain, p | immediate: wins/losses, gain |
|---|---|---|---|---|
| 0.7 | 0.35 | 0.013 | 8/1, 0.06, 0.039 | 5/5, 0.00 |
| 0.35 | 0.00 | -0.010 | 11/9, 0.00, 0.824 | 3/11, -0.06 |
| 1.4 | 0.12 | -0.069 | 3/0, 0.85, 0.250 | 0/1, -0.12 |

## Useful control (learned arm): |r − r_target| ≤ 1.33 ∧ DINOv2 ≤ 0.05 ∧ ΔE ≤ 4

| w_L | on target ∧ preserved | measurable | n | DINOv2 median | ΔE median | specificity only? |
|---|---|---|---|---|---|---|
| 0.7 | 0 | 11 | 27 | 0.163 | 1.91 | False |
| 0.35 | 0 | 24 | 27 | 0.058 | 0.97 | False |
| 1.4 | 0 | 3 | 27 | 0.359 | 2.85 | False |