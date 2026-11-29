# Steering study 2, night 50: one resumable, bounded sequence (plan frozen Nov 28, 2026, before any output)

**Question (mentors).** Can we change the amount of background focus during SD 1.5 generation while preserving the
subject and the scene layout? Which intervention components produce that trade-off?

**Rules for the whole program.**
- **Data:** development data only. The 12 held-out prompts stay ungenerated.
- **Driver:** `night50.py`, run by `night50.sh`.
- **Hardware:** an A30, launched without the course workspace (`-l gpu-class=medium`, home storage). The A30 nodes
  cannot mount the course workspace. Every session's GPU is logged.
- **Pods:** one at a time. The cron job `relaunch50.sh` resumes after the 6-hour pod limit.
- **Checkpoints:** every case appends a record, and every stage writes `outputs/steer50/stages/<s>.json`.
- **Storage amendment (Nov 28, before any output).** Home has a quota of about 10 GB, too small for the full staged
  inputs. Two changes:
  - The 1.4 GB `pareto48/narfm/acts.pt` is replaced on home by `acts_slim.pt`, built by `slim50.py` on a CPU pod from
    the course-workspace copy. It holds labels, splits, scene ids, latents, and for each existing layer: the training
    standard deviation, the direction, and every row's projection on d and d_raw.
  - E1 computes the same quantities from it with the same functions, and asserts that the stored direction equals the
    one loaded. E3's shuffled-label filters use its latents.
  - CLIP-L and BiRefNet are not staged; night 50 does not use them.
  - No metric, rule or configuration changes.

**Budget.** 8.0 GPU-hours of pod time in total, excluding queue time, on one ledger.

| part | cap (h) |
|---|---|
| A: audit, encoder collection, smoke (E1, E3, E4) | 1.0 |
| E5 CamEdit component test | 2.0 |
| E6 generation screen | 2.0 |
| E7 + E8 TFG repair and screen | 2.0 |
| E9 scoring (always runs) | 0.5 reserve |

- **Benchmark before each comparison.** Each comparison (E5, E6, E8) first times one complete case, then estimates
  the cost of its frozen configuration list.
- **Trimming rule.** If the estimate exceeds the remaining cap, strength settings are removed **from the end of the
  frozen priority list** until it fits. **Controls are never dropped.** Every kept setting keeps all of its arms.
- **Budget-limited work** is marked **incomplete**, not failed.
- A failed implementation check stops only the experiments that depend on it.

## Frozen task and evaluator

- **Primary task: 3 px added background blur.**
  - The added radius is the disk-fit (round 40 TileStack) estimate on the frozen background tiles of the same-seed
    unsteered reference (`Scorer`, rules `rules48.json`).
  - **On target** = measurable ∧ |r − 3| ≤ 1.33.
  - The predictor reading is never the evaluator.
- **Preserved** (generation): DINOv2 subject similarity ≥ 0.85, subject IoU ≥ 0.75, centroid shift ≤ 16 px, subject
  sharpness log-ratio ≥ −0.35, ΔE ≤ 4, scene change ≤ 0.15. These are unchanged from round 48.
- **Primary generation outcome:** on target ∧ preserved, counted over all 10 eligible dev prompts. Unmeasurable never
  counts as success.
  - An unmeasurable case with scene change > 0.15 is reported as a **redraw** (a failure of controlled editing).
  - Coverage is reported next to every rate.
- **Regions and masks:** frozen from unsteered references (`regions/dev`). No method receives masks tonight.
- **Pareto axes:** |r − 3| (absolute target error) against scene change, both lower-better, on the same measurable
  scenes, with IQR bars and an unmeasurable strip.
- **CamEdit tests (E5):**
  - **Blur:** added radius on the blur-region tiles of the unedited reconstruction (night 49 `PairMeter`).
  - **Preserved:** median DINOv2 patch change ≤ 0.05 and median ΔE ≤ 4.
  - **Pair target:** the CamEdit blurred counterpart passed through the same no-edit reconstruction. Its error
    |r − r_target| is reported.
  - **Reconstruction control:** the no-edit continuation compared with the original sharp photo.
- **Statistics:** exact sign tests, **unadjusted**, reported as such; there is no confirmatory claim tonight.

## E1: direction audit (CPU in the pod; checks gate E5–E6 activation arms)

For `mid`, `attn` and `late` (the existing directions), and for `enc` after E3:
- d = the upstream direction, z-scored space, sign-corrected;
- d_raw = normalise(σ ⊙ d), the z-space displacement converted back to raw features, with σ the per-feature
  training standard deviation (upstream `dual_rfm_gpu.py:211`);
- reported: cos(d, d_raw); raw-feature AUC and paired accuracy of both on val and test; sign (blurred projects above
  sharp).

**Checks:** finite; dimensions match the hook; d's paired accuracy > 0.5 on test (sign).

**Frozen choice:** d (upstream) is applied. d_raw is reported only (one factor at a time).

**Edit sizes**, reported separately in every steered record:
- feature space: ‖Δh‖/‖h‖ = w;
- output space: ‖Δε‖/‖ε‖ of the hooked call;
- x0 space: ‖s(x0h − x0c)‖/‖x0‖.

## E3: encoder direction

- **Layer:** `enc` = `down_blocks.3.resnets.1`, which reaches the main path and the last skip (Stage A test).
- **Collection:** the 321 CamEdit pairs, the existing scene splits (sha1 mod 20), σ ≈ 0.344, empty prompt, seeded ε,
  exactly as the pilot.
- **Fit:** DualRFM with the pilot's hyperparameters (bandwidth 5000·√(D/327680), reg 1e-3, centred and normalised,
  5 iterations, top-5 early stop on val). Direction = `get_direction(topk=1)`.
- **Reported:** val/test AUC (raw and normalised), paired accuracy, split-half cosine (even/odd sha1 train scenes),
  cos(d, d_raw).
- **Checks:** test raw AUC ≥ 0.75 ∧ test paired accuracy ≥ 0.70 ∧ finite. On failure, encoder activation arms are
  skipped. `mid` arms and noise-alignment arms still run.

**Controls built here:**
- **Random directions:** seeded unit vectors, seeds 777 and 778, same dimension.
- **Shuffled-label noise alignment:** within each train pair, the sharp/blurred labels are swapped by a seeded coin
  (seeds 1 and 2). The "class" PCA filter is refitted on the latents labelled blurred after shuffling. Counts and the
  fitting procedure are unchanged; the "full" filter is unchanged.

## E4: sampler smoke (gates E5, E6)

Revised sampler, with:
- separate activation and noise-alignment windows;
- independent w (feature strength) and s (output amplification);
- the activation edit on the conditional branch only;
- x0c taken from an **unhooked conditional call of the same batch shape**, so a zero edit is exact.

**Checks (all must pass):**
1. w = 0 is bit-identical to no edit (generation and continuation).
2. s = 0 is bit-identical.
3. Noise-alignment-only and activation-only arms apply in exactly their declared steps.
4. Changing w alone and s alone each changes the output.
5. Outputs are finite.
6. The same configuration run twice is bit-identical.
7. Shuffled-label noise alignment is norm-matched to the real term at each step, with the native ratio logged.

## E5: repeated CamEdit intervention test

- **Pairs:** the 12 planned night-49 val pairs (sha1 order; 10 measurable).
- **Start:** the sharp latent noised at k0 = 25 (σ 1.52) with the pair's seeded ε, then continued to step 49 with an
  empty prompt.
- **Windows:** noise alignment on steps 25–36; activation on steps 31–49.
- **Noise-alignment strength:** γ = γ0 (the pilot's value).
- **Arms:**
  - none (reconstruction);
  - `na`;
  - `na_shuf1`, `na_shuf2` (norm-matched);
  - per strength setting: `act`, `rand1`, `rand2` (random activation), `both` (na + act), `rand_both` (na + rand1).
- **Strength settings, frozen priority order:** (w, s) = (0.7, 4), (1.4, 12), (0.7, 12), (1.4, 4).
- **Layers:** `enc` at every setting; `mid` (historical reference) at (0.7, 4) with `act`, `rand1` and `both`.
- **Levels:**
  - *immediate*: the x0 estimate at the arm's first edited step, against the unedited x0 at that step;
  - *final*: the end of the continuation, against the reconstruction.
- **Component question (descriptive, unadjusted):** at the final level, a component is credible if all hold:
  - median r ≥ 0.5 px on ≥ 8 measurable pairs;
  - it beats each matched control (act vs rand1 and rand2; na vs na_shuf1 and na_shuf2; both vs rand_both) on
    paired r in ≥ 9 of 10 measurable pairs;
  - preserved.

  Negatives are reported and do not block E6–E8.

## E6: generation screen

- **Prompts:** the 10 eligible dev prompts. Seeds, CFG 7.5 and 50 DDIM steps as in the pilot.
- **Windows:** noise alignment early, steps 0–14; activation late, steps 20–49 (the last 30).
- **Arms:**
  - none (hardware floor) and `na` early only;
  - per strength setting: `act`, `rand1`, `rand2`, `na+act`, `na+rand1`.
- **Layer:** `enc` (if E3 passes), otherwise `mid`.
- **Strength settings, frozen priority order:** (w, s) = (0.7, 4), (1.4, 12), (0.7, 12), (1.4, 4).
- **Selection:** by on target ∧ preserved, then median |r − 3|, then median scene change. Never by a score alone.

## E7: TFG target repair and smoke

- **Repaired objective.** Per prompt, one unsteered pass records the predictor's background reading b_k of the
  unsteered x̂0 at every step. The guider's target at step k is b_k + 3: **3 px added relative to the unsteered
  estimate at the same step**, replacing the absolute "reading = 3".
- **Unchanged:** predictor P (round 48), the background mask from frozen regions, upstream TFG `guide_step`.
- **Checks:**
  1. ρ = μ = 0 matches the baseline (scene change ≤ 0.01).
  2. From the unsteered state at step 35, one guided step with **ρ only** and one with **μ only** each raises the
     reading of the next x̂0 relative to the unguided step.
  3. All gradients and outputs are finite.
- If a route fails its check, its E8 arms are skipped.

## E8: repaired TFG screen

- **Setup:** the 10 eligible dev prompts, guidance window steps 20–49 (the same steps as the activation window),
  recurrence 1, 2 direct iterations, upstream schedules.
- **Configurations, frozen priority order:**
  1. historical (absolute target, ρ 0.25, μ 2, σ_smooth 0.1);
  2. repaired both (ρ 0.25, μ 2);
  3. repaired ρ-only 0.25;
  4. repaired μ-only 2;
  5. repaired ρ-only 1.0;
  6. repaired μ-only 8;
  7. repaired both (1.0, 8);
  8. repaired both (0.25, 2) with σ_smooth 0.
- The first four are the minimal comparison. Trimming removes configurations from the end.

## E9: scoring and summary (always runs, CPU)

Outputs:
- per-experiment tables;
- E5 component bars (final r and DINOv2 change, with controls);
- E6/E8 Pareto plots (|r − 3| vs scene change, measurable only, coverage strip, floor marked);
- crop sheets on 4 fixed prompts (d01, d03, d04, d05) and 4 fixed pairs (the first 4 measurable);
- the coverage table and the compute ledger, written to `outputs/steer50/summary/`.

## Follow-ups (not tonight)

1. Last-k timing study.
2. TFG predictor trained on intermediate estimates.
3. Masked steering and reverse/refocusing diagnostics.
4. Several blur targets; 50 vs 100 steps.
5. Frozen held-out confirmation; BokehDiff and editor comparisons.

---

# Results (run Nov 28, 2026, 19:41–20:34; written after the run)

**Execution.**
- One A30 session (n56, home storage), 0.87 GPU-h of the 8.0 budget:

  | part | GPU-h |
  |---|---|
  | A | 0.03 |
  | E5 | 0.34 |
  | E6 | 0.32 |
  | E7 + E8 | 0.18 |

- No crashes and no relaunch. The cron job released the pod at 20:40 and removed itself at 20:50.
- **Nothing was trimmed:** every benchmark estimate fit its cap.
- Five E8 configurations were **skipped by the E7 rule**; this is not a budget limit.
- Only the 10 eligible dev prompts and the 12 night-49 val pairs were used. The 12 held-out prompts were not generated.
- Statistics are exact sign tests, **unadjusted**; with about 40 comparisons, none is confirmatory.
- **Every conclusion below is limited to the configurations tested:**
  - 4 (w, s) settings;
  - windows: E5 NA 25–36 / activation 31–49; E6 NA 0–14 / activation 20–49;
  - 50 DDIM steps, γ0, one encoder layer.

Outputs are in `outputs/steer50/`: `summary/summary.md` holds every table, the per-case records are `e5.jsonl`,
`e6.jsonl` and `e8.jsonl`, and the compute ledger is `ledger.json`.

## Implementation checks (A): all passed

| check | result |
|---|---|
| E3 encoder direction | test raw AUC 0.999, paired accuracy 1.00 (51 test pairs), split-half cosine 0.83 |
| E3 shuffled-label NA | 52% and 50% of "blurred" training latents truly blurred (seeds 1 and 2), close to the 50% intended |
| E1 direction audit | all four layers pass; cos(d, d_raw) 0.98 (mid, attn, late), 0.93 (enc); every AUC ≥ 0.995 with either d or d_raw |
| E4 sampler smoke | w = 0 and s = 0 bit-identical, edits only in their declared steps, reruns bit-identical, outputs finite; shuffled NA norm-matched (native size 0.61× the real term) |

**Edit sizes at (w 0.7, s 4), encoder, generation:**
- ε change 2.2%;
- x0 change 8.8%;
- NA term 31% of the x0 norm (median over steps 0–14).

## E5: CamEdit component test (12 pairs, 10 measurable)

**No component is credible under the frozen rule:**
- median ≥ 0.5 px on ≥ 8 measurable pairs;
- beats each matched control in ≥ 9 of 10 pairs;
- preserved.

| arm (final level) | measurable | median added r (px) | median DINOv2 change | x0 edit size |
|---|---|---|---|---|
| none (reconstruction) | 10/12 | 0.00 | 0.000 | – |
| na | 9/12 | 0.13 | 0.030 | – |
| na_shuf1 / na_shuf2 | 9/12 | 0.00 / 0.00 | 0.035 / 0.040 | – |
| act enc (0.7, 4) | 7/12 | 0.25 | 0.155 | 0.084 |
| rand1 / rand2 enc (0.7, 4) | 10/12 | 0.00 / 0.19 | 0.053 / 0.040 | 0.028 / 0.024 |
| both enc (0.7, 4) | 6/12 | 0.94 | 0.162 | 0.087 |
| rand_both enc (0.7, 4) | 9/12 | 0.13 | 0.075 | 0.028 |
| act mid (0.7, 4) | 8/12 | 0.19 | 0.170 | 0.071 |
| act / both enc (1.4, 4) | 5/12 | 1.16 / 1.22 | 0.317 / 0.331 | 0.13 |
| any arm at s = 12 (learned direction) | 0–1/12 | – | 0.32–0.47 | 0.21–0.30 |

- **Noise alignment barely edits the image at this level.**
  - It was indistinguishable from its shuffled-label controls: paired wins 4–2 (p 0.69) and 3–3 (p 1.0).
  - Its immediate x0-level reading was 1.33 px, against 1.04 and 0.86 px for the controls.
  - So in this continuation test, the small NA effect that remains is not specific to the blur class.
- **The learned encoder activation is the only component that moves the blur reading above its random controls,**
  but never with preservation:
  - activation alone: 5–1 and 5–2 against random, median 0.25 px;
  - both: 5–1, median 0.94 px;
  - DINOv2 change 0.15–0.16 in each case, against a preservation limit of 0.05.
- **At s = 12, almost every learned-direction pair was unmeasurable:** the edit destroys the image structure the
  disk fit needs.

## E6: generation screen (10 eligible dev prompts)

**Primary outcome: no learned-activation configuration produced on-target and preserved images.**
- The best rate was **1/10**, reached by 7 arms:
  - na alone;
  - na + rand1 at (0.7, 4) and (0.7, 12);
  - four random-direction controls.
- Learned `act` and `na+act` scored 0/10 at every setting.
- The unsteered floor was 0/10, as it must be: it adds 0 px.

| config | on target ∧ preserved | measurable | redraws | median \|r − 3\| | median scene change (measurable) |
|---|---|---|---|---|---|
| none | 0 | 10 | 0 | 3.00 | 0.003 |
| na | 1 | 5 | 5 | 2.01 | 0.128 |
| act (0.7, 4) | 0 | 7 | 3 | 2.75 | 0.139 |
| rand1 / rand2 (0.7, 4) | 1 / 0 | 10 / 9 | 0 / 0 | 2.87 / 2.75 | 0.030 / 0.045 |
| na + act (0.7, 4) | 0 | 5 | 5 | 1.74 | 0.194 |
| act (1.4, 4) | 0 | 3 | 7 | 0.59 | 0.225 |
| na + act (1.4, 4) | 0 | 3 | 7 | 0.15 | 0.240 |
| act / na + act (0.7, 12) | 0 / 0 | 1 / 1 | 9 / 9 | 1.08 / 1.51 | 0.31 / 0.30 |
| act / na + act (1.4, 12) | 0 / 0 | 0 / 0 | 10 / 10 | – | – |

- **Learned vs matched random direction** (paired |r − 3|, unmeasurable counted worst):
  - never better than random;
  - at (0.7, 12) the learned direction was **worse** than random in 8 of 10 prompts (p 0.039, unadjusted), because it
    redrew the scene.
- **The settings that get closest to 3 px do so only by changing the scene.** (1.4, 4) gives a median error of
  0.15–0.59 px on the 3 prompts still measurable, with scene change 0.22–0.24 and 7 redraws.
- The crop sheet (`summary/sheet_e6.jpg`) shows what the redraws look like. At (1.4, 12):
  - d03's old man becomes a smiling, younger face;
  - d01's dog changes pose and anatomy;
  - d04's bookshelf scene is recomposed.

## E7 and E8: repaired TFG

- **E7 found a predictor problem, not only a target problem.**
  - The predictor reads almost 0 px on in-trajectory x̂0: 2.6e-5 at step 35, and from 0.0004 to 0.04 across the
    unsteered steps.
  - So the repaired target b_k + 3 is in practice still about an absolute 3.
  - **The ρ route failed its check:** one guided step *lowered* the reading.
  - **The μ route passed only by sign** (2.6e-5 → 2.8e-5), a negligible change. That pass should not be read as a
    working gradient.
  - By the frozen rule, all five ρ configurations were skipped: repaired both, ρ-only 0.25, ρ-only 1.0, both (1, 8),
    both with σ_smooth 0.
- **E8 ran the remaining three configurations:**

  | config | on target ∧ preserved | measurable | redraws | median \|r − 3\| | median scene change |
  |---|---|---|---|---|---|
  | historical (absolute target) | 0 | 6 | 3 | 2.50 | 0.111 |
  | repaired μ-only 2 | 1 | 5 | 3 | 2.25 | 0.125 |
  | repaired μ-only 8 | 0 | 1 | 8 | 0.62 | 0.163 |

- In `summary/sheet_e8.jpg`, μ-only 2 visibly blurs the d03 market background. μ-only 8 adds halo and texture
  artifacts:
  - d03's sweater turns speckled;
  - a dotted pattern appears on d05's rock.

  This is the redraw failure, not defocus.

## What night 50 shows, and what it does not

1. **On these settings, no method or component gives controlled 3 px background blur with the subject and scene
   preserved:**
   - NA-RFM: noise alignment alone, the encoder activation edit alone, or both;
   - TFG with the μ route.

   The best observed rate is 1/10, also reached by random-direction controls.
2. **The learned encoder direction does carry blur-related signal.** It beats random on the CamEdit blur reading
   (5–1). But it arrives entangled with content change, and in generation that shows up as redraws.
3. **Caveat on the random controls.** They are matched in *feature* norm (w), not in output effect. At the same w,
   the learned direction moves x0 about 3–4× more than a random one (E5 0.084 vs 0.028; E6 0.097 vs 0.022). So
   "learned > random" in E5 partly reflects a larger edit, and "learned is worse than random" in E6 partly reflects
   the same larger edit causing redraws. The next control should be random directions **matched on x0 change**.
4. **Noise alignment is not class-specific here.** In the CamEdit continuation it does not beat shuffled-label noise
   alignment. In generation, NA alone redraws half the prompts (5/10). This refines night 49: the NA "response" there
   is likely a generic, class-agnostic perturbation rather than blur steering. This is supported for the tested
   window and γ only.
5. **TFG needs a predictor that responds on intermediate estimates (follow-up 2) before any target or route tuning
   can be judged.** Its current near-zero readings make the ρ/μ comparison uninformative.

## Figures (`outputs/steer50/summary/`)

- `pareto50.png`: E6 and E8 panels; target error against scene change, IQR bars, numbered points with a key, the
  floor, the tolerance and scene-limit lines, and the unmeasurable configurations listed.
- `e5_components.png`: E5 final blur and DINOv2 change at (0.7, 4), with the credibility and preservation lines.
- `sheet_e5.jpg`: the 4 pairs with saved images (none, CamEdit target, na, na_shuf1, act, rand1, both, rand_both).
- `sheet_e6.jpg`: 4 fixed prompts across 8 arms.
- `sheet_e8.jpg`: 4 fixed prompts; no edit, historical, μ-only 2, μ-only 8.
