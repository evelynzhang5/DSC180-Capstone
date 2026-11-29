# Steering study 3: blur specificity at matched output change, and TFG signal audit (plan frozen Nov 29, 2026, before any output)

**Context (night 50).**
- **Encoder steering changes the image but has not delivered controlled blur.**
  - At equal feature-edit size, the learned direction moved x̂0 3–4× more than random directions.
  - So night 50 could not separate a blur-specific effect from a bigger edit.
- **TFG lacks a usable guidance signal.** The predictor read about 0 px at d01 step 35, and the ρ step lowered the
  reading.

**Sequence (mentor review, Nov 29):**

| order | action | decides |
|---|---|---|
| 1 | freeze the output-matching protocol (B) and run the CPU TFG parity audit (A) | control design; possible implementation mismatch |
| 2 | learned vs random at matched immediate output change (B) | blur specificity |
| 3 | repair or retrain the TFG predictor, as the audit indicates | a usable guidance signal |
| 4 | only if specificity is supported: masked steering and last-k windows | preservation, accumulation |
| 5 | confirm a qualifying configuration on untouched prompts | generalisation |

**Rules:**
- Development data only. The 12 held-out prompts and the CamEdit **test** split stay untouched (B uses val pairs only).
- Configuration is committed before each GPU stage.
- Exact sign tests; the adjustment is stated wherever more than one primary test is made.

## A. TFG predictor audit (CPU, before any retraining): `tfgaudit51.py`

**Question.** Night 50 E7 read 2.6e-5 px on d01's unguided step-35 estimate, but the round-48 audit had found the
predictor responding to known blur on intermediate estimates. Is this:
- an implementation mismatch;
- a correct reading of a sharp background, where the softplus output sits in its flat region;
- or a distribution mismatch?

**Facts already in hand (round-48 `audit.json`, read before writing this plan):**
- **Clean references vary widely.** d01's reference reads 0.042 px, against d03 4.40 and d05 0.023. Night 50's last
  unsteered d01 step read 0.040, which agrees.
- **The round-48 "trajectory" images were not unguided.** They were the last pre-guidance estimates of a **guided** run
  (`tfg_m1_late_it2`). Their baseline readings, 1.9–3.0 px, were therefore already pushed toward 3. So the two audits
  measured different states.
- **d01 had among the smallest guidance gradients** in round 48: 0.016, against 0.12–1.12 for most prompts. Night 50's
  E7 tested d01 only.

**Checks**, run on the same files night 50 loaded (`P48_OUT=outputs/pareto48L`, predictor `outputs/pareto48/tfg/P.pt`):

1. **Checkpoint.** sha256 of every `P*.pt` copy.
2. **Masks.** Background masks of `pareto48L` (night 50) against `pareto48` (round 48).
3. **Parity on the same saved images.** The round-48 reading formula (`audit48.reading` / `run48.p_reading`) against
   the night-50 `BlurGuider.reading` formula (after decoding), on:
   - every eligible dev reference;
   - the round-48 trace images `k34_pre` and `k49_pre`.
4. **Pre-activation and derivative on each image:**
   - the median and the 5th/95th percentiles of the pre-softplus output on the mask;
   - the fraction below −5;
   - the mean softplus derivative;
   - ‖d reading / d image‖;
   - the fraction of clipped pixels.
5. **Known blur on the same image.** The background is disk-blurred by r = 1, 2, 3, 4, 6 px and the subject composited
   back (the round-48 control), then the reading is taken.
6. **E7's own state.** For d01 and d05 the unguided trajectory is recomputed to step 35 (CPU, fp32: identical
   formulas, not bit-identical to the fp16 GPU run), then:
   - decoded, with clipping measured before the clamp, and the image saved;
   - reading and pre-activation;
   - ‖d reading / d x̂0 latent‖ (the μ-route signal);
   - ‖d reading / d z_t‖ through the UNet (the ρ-route signal);
   - known blur on the decoded image.

**Frozen decision rule:**

| outcome | conclusion | action (step 3) |
|---|---|---|
| parity: \|old − new\| > 1e-3 px on any image, or masks or checkpoints differ | **implementation mismatch** | fix it; rerun E7 before anything else |
| parity holds; sharp unguided estimates sit in the flat region (pre-activation median < −5, mean derivative < 0.01); known blur still raises the reading (Δ at r = 3 ≥ 1 px) | **output saturation at the sharp end**: the reading is right, its derivative is not usable | repair the output, not the training data. Example: guide on a non-saturating quantity (the pre-activation or a log-radius head), checked on known-blur controls. Retraining on intermediates is not justified by this outcome. |
| parity holds; known blur on intermediate estimates gives Δ at r = 3 < 1 px, while references respond | **distribution mismatch** | retrain on intermediate estimates. The labels are the explicit added blur applied to each estimate; no estimate inherits its source image's blur label. |
| none of the above | report as found | no repair until understood |

A near-zero reading is never taken to imply a zero gradient. Gradients are measured directly in every case.

## B. Learned vs random encoder direction at matched immediate output change (GPU, step 2; frozen now)

**Question.** At equal immediate change in the predicted clean image, does the learned encoder direction
(`down_blocks.3.resnets.1`, night 50 E3) raise background blur more than random directions?
- A **positive** result establishes **blur-specific influence**, not useful control.
- A **negative** result closes **this direction and the tested intervention range**, not activation steering in
  general.

**Pairs (CamEdit val split only):**
- Start from the val pairs in sha1 order and remove the 12 used in night 49 and night 50 E5.
- The **first 8** remaining form the **calibration subset**; all others form the **evaluation set**, about 29 pairs.
- **Eligibility is decided before any steered output:** the unedited reconstruction must be measurable (night-49
  `PairMeter`, at least 2 blur-region tiles). Coverage is reported.
- The CamEdit test split stays untouched.

**Continuation, as in night 50 E5:**
- the sharp latent noised to k0 = 25 with the pair's seeded ε, continued to step 49 with an empty prompt;
- activation window steps 31–49;
- no noise alignment (night 50 found it no better than its shuffled-label controls);
- edit on the conditional branch, x0c taken from the unhooked call, as frozen in night 50.

**Matching quantity:**
- *immediate output change* m = ‖Δx̂0‖ / ‖x̂0‖ at the first edited step (k = 31), against the unedited x̂0 at that step;
- the median over the calibration subset.

**Directions:**
- learned d (night 50 `enc_direction.pt`);
- 8 random unit directions, seeds 777–784.

**Arms**, for each learned strength w_L ∈ {0.35, 0.7, 1.4} at s = 4:
1. `learned`: (w_L, s = 4).
2. `rand_eqfeat_j`, j = 1..8: (w = w_L, s = 4). Equal feature-edit magnitude, night 50's control.
3. `rand_eqout_j`, j = 1..8: (w_j, s = 4), with w_j chosen **on the calibration subset only** so that its median m
   equals the learned arm's median m (bisection, w_j ≤ 8, relative tolerance 5%).
   - Once chosen, the strengths are frozen and written to `matched_strengths.json` **before** any evaluation pair is
     run.
   - A direction that cannot be matched within w ≤ 8 is reported as unmatched; it is never re-tuned.
   - Matching never looks at final blur, preservation or scene change.
4. `none`: the reconstruction.

**Outcomes on the evaluation set, at both levels (immediate at k = 31; final at the end of the continuation):**
- added blur r on the blur-region tiles;
- DINOv2 patch change, ΔE, and m itself (to confirm matching held out of sample).

**Primary test**, one per learned strength, so 3 tests, Holm-adjusted:
- On final r, over pairs measurable in the learned arm and in at least 5 of 8 `rand_eqout` arms, compare learned r
  with the median r of the matched random arms.
- Exact sign test.
- **Blur-specific influence is supported at a strength** if learned > matched-random median in ≥ 75% of those pairs
  ∧ Holm-adjusted p < 0.05 ∧ ≥ 15 such pairs.

**Secondary (descriptive):**
- the learned direction's rank among the 8 matched random directions, per pair;
- the same comparison against `rand_eqfeat`;
- DINOv2 change at matched m, which asks whether the learned edit changes content more per unit of output change;
- measurability of every arm.

**Budget:**
- 2.0 GPU-h on one ledger. Calibration is immediate-only and is about 0.1 h.
- Evaluation is estimated from night 50's 3.8 s per continuation: about 29 pairs × 52 arms × 3.8 s ≈ 1.6 h.
- **Benchmark-and-trim:** if the estimate exceeds the cap, the `rand_eqfeat` arms are trimmed from j = 8 downward to a
  minimum of 4. Then learned strengths are dropped in the order 1.4, then 0.35; 0.7 is always kept.
- `rand_eqout` arms are never dropped.
- Budget-limited work is marked incomplete.

**Amendment (Nov 29, mentor review; before any part-B output):**
- **Matching transfer is reported, never repaired.** On evaluation pairs, report the achieved immediate output change
  m for every arm. Also report the ratio m(random arm) / m(learned arm) per pair, as a median and IQR per direction and
  pooled. Strengths are never retuned on evaluation pairs.
- **Two claims are kept separate:**
  - **Blur specificity:** the primary test above.
  - **Useful control:** the learned arm reaches the pair's target blur, |r − r_target| ≤ 1.33 px against the CamEdit
    counterpart through the same reconstruction, **and** is preserved (DINOv2 patch change ≤ 0.05, ΔE ≤ 4). This is
    reported per strength, as a count out of eligible pairs.
  
  A positive specificity test with a small blur gain (median learned − matched-random r < 0.5 px) or with substantial
  redraw (median DINOv2 change > 0.05) establishes specificity only.
- **Benchmark mechanics:**
  - The first core group (learned + 8 output-matched + 4 equal-feature arms at w_L = 0.7) is timed on the first
    eligible pair, with pair preparation excluded.
  - The estimate is the time per arm × arms × eligible pairs.
  - Trimming removes the `rand_eqfeat` j = 8, 7, 6, 5 groups first, then the w_L = 1.4 core group, then 0.35.
  - Every arm's matched pair and seed is fixed in `matched_strengths.json` before evaluation starts.
- **Eligibility:** the reconstruction has at least `MIN_TILES` blur-region tiles (night-49 `PairMeter`). Ineligible
  pairs are recorded and get no steered arms.
- **Driver:** `spec51.py` (reuses night 50's `Steer`, pair helpers and meters unchanged). Pod launcher: `spec51.sh`.

**What B does not test** (step 4, only if B is positive):
- **Masked steering**, compared with unmasked, measuring subject change **and background layout change**. A
  background-only edit could keep the face while replacing the garden.
- **Last-k windows.**

Even a positive B leaves open that the direction intrinsically couples defocus with content change.

---

## A. Results (CPU pod, Nov 28, 21:22–21:29; written after the run): `outputs/steer51/tfgaudit/audit.json`

**Implementation mismatch: none.**
- There is one predictor checkpoint, `pareto48/tfg/P.pt` (sha256 `37b58a71…`), which night 50 loaded.
- Background masks are identical between `pareto48L` and `pareto48` for all 10 eligible dev prompts.
- The round-48 and night-50 reading formulas agree exactly on all 30 saved images (max |difference| = 0.0).
- Clipping is negligible: 0.17% of pixels before the clamp at d01 step 35.

**E7's own state** (d01 step 35, recomputed on CPU in fp32):

| | d01 (E7's prompt) | d05 |
|---|---|---|
| reading (px) | 2.2e-5 | 0.018 |
| pre-softplus median [p05, p95] on the mask | −19.9 [−36.2, −9.7] | −13.1 [−27.9, −2.1] |
| share of mask pixels with pre-activation < −5 | 100% | 79% |
| mean softplus derivative | 2.2e-5 | 0.017 |
| ‖d reading / d x̂0 latent‖ (μ-route signal) | 4.8e-4 | 0.17 |
| ‖d reading / d z_t‖ through the UNet (ρ-route signal) | 1.8e-4 | 0.062 |
| known blur on the same decoded image, r = 1 / 2 / 3 / 4 / 6 px | 0.02 / 1.60 / 3.26 / 4.98 / 7.78 | 0.02 / 1.02 / 2.87 / 4.48 / 7.43 |

**The saved round-48 images (median over 10 prompts):**

| image | baseline reading | known-blur Δ at r = 3 [min] | flat-region images (pre-activation median < −5) |
|---|---|---|---|
| clean reference | 0.20 | 2.67 [1.33] | d01, d05 |
| trace `k34_pre` (the first step of a guided run, still nearly unguided) | 0.37 | 2.93 [1.22] | d01, d04, d05, d10 |
| trace `k49_pre` (the end of the guided run) | 2.67 | 1.09 [0.82] | none |

**Classification (frozen rule): output saturation at the sharp end.**
- **Parity holds,** ruling out an implementation mismatch.
- **The predictor reads correctly but is flat at E7's state.** On d01 step 35 the reading (2.2e-5) is the correct
  value for a background with no measured blur. But every masked pixel sits deep in the softplus flat region, so the
  derivative is about 1/360 of d05's.
- **Known blur is still seen there.** Adding 3 px to the same image reads 3.26 px.
- So the near-zero reading did produce a near-zero gradient: ‖d/dz_t‖ = 1.8e-4. ρ and μ had almost nothing to follow,
  and E7's "ρ lowered the reading" is a sign decided at the noise floor.
- **Distribution mismatch for unguided estimates is not supported.** Nearly unguided intermediate estimates (`k34_pre`)
  respond to known blur at least as much as clean references do (median Δ 2.93 against 2.67).

**Why round 48 and night 50 seemed to disagree.** Round 48's "in-trajectory" accuracy (slope 0.58) was measured on the
**end of a guided run** (`k49_pre`), whose baselines already read about 2.7 px. There the predictor is in its linear
region but compressed: 3 more pixels reads only about 1.1 more, and 3 of 10 prompts read less than 1. Night 50 probed
an **unguided** state at pre-activation −20. Both are real, and they are different failure modes:
1. **No gradient at the sharp end** (pre-activation ≪ 0), which blocks guidance from starting. This is a property of the
   softplus head on sharp backgrounds.
2. **Under-response after guidance has raised the reading**, which is consistent with the guidance raising the
   predictor's reading faster than the measured blur. This audit does not test that explanation.

**Two further observations** (descriptive):
- **The predictor has a floor near 1 px.** Adding r = 1 px reads about 0.02 px on both d01 and d05 at step 35. It works
  on 256-px inputs, so 1 px at 512 is 0.5 px there. Any guidance signal must therefore exist from 0 to 1 px.
- **The decoded d01 step-35 estimate** (`outputs/steer51/tfgaudit/d01_k35_x0.png`) is visibly smooth and painterly in
  the background, yet reads 0 px. The predictor does not treat an intermediate estimate's missing detail as defocus.
  This is consistent with how it was trained, and it is why the target must be **added** blur relative to b_k (night
  50), not absolute.

**Consequence for step 3 (decided by the rule; details frozen before any GPU use):**
- **Repair the output, not the training data.** The guidance quantity must keep a usable derivative from 0 to about
  1 px and must not saturate, for example the pre-softplus value or a log-radius head.
- It must be checked first on known-blur controls applied to unguided intermediate estimates:
  - monotonic in r = 0, 1, 2, 3, 4 px;
  - derivative non-vanishing at r = 0;
  - responding in latent space through the decoder.
- **The second failure mode** (under-response after guidance) is a reason to also report the disk-fit evaluator at
  every guided step. It is not by itself evidence for retraining on intermediates.
- Retraining on intermediate estimates with explicit added-blur labels stays the fallback if the repaired quantity
  fails those controls.

---

## C. TFG guidance quantity: candidates, calibration and controls (CPU; plan frozen Nov 29, before any part-C output): `guide51.py`

**Question.** Which predictor-derived quantity gives guidance a usable signal from a sharp start?
- A pre-softplus value of −20 is **not** −20 px, so no candidate is paired with a "3" target.
- Every candidate uses one **operation-based target**: T = S(B₃(x_ref)). Here x_ref is the decoded **unsteered**
  estimate at the same step, and B₃ is the frozen added-blur operation: a 3 px disk blur of the background, with the
  subject composited back by the frozen subject mask (`metrics48.posthoc`).
- The candidate is a **guidance surrogate**. The independent disk-fit measurement decides success.

**Candidates** (each is a mean over the frozen background mask at 64 × 64):
- **S1:** the current softplus output, in px.
- **S2:** the pre-softplus output, unitless.
- **S3:** a calibrated transform of S2, S3(x) = f(S2(x) − S2(x_ref)).
  - f is the inverse of the median curve r ↦ ΔS2(r), fitted on the calibration scenes only by piecewise-linear
    interpolation. The curve must be strictly increasing; otherwise S3 is undefined and reported as failed.
  - S3 is a monotone reparametrisation of S2. Its level sets and normalised gradient steps are therefore S2's. Only its
    calibration error is reported separately.

**Images:**
- **Scenes:** the 10 eligible dev prompts. Calibration scenes are the first 5 in `eligible_cases` order; held-out
  scenes are the other 5.
- **Stages per scene:**
  - unguided decoded x̂0 at k = 20, 30, 40, recomputed on CPU in fp32 with the night-50 formulas;
  - the final unguided reference;
  - the round-48 guided-run images `k34_pre` (one guided step) and `k49_pre` (end of the guided run).
- **Variants of each image:**
  - known added background blur r ∈ {0, 0.25, 0.5, 0.75, 1, 2, 3} px;
  - nuisance controls, with the subject composited back the same way:
    - contrast reduction to 0.7× and 0.5× around the background mean;
    - texture removal by a 3 × 3 and a 5 × 5 median filter.

**Checks.** A candidate passes only if all of P1–P5 hold:

| | check | pass |
|---|---|---|
| P1 | monotonic, especially 0–1 px (unguided stages and references, all scenes) | S is non-decreasing over the r grid, with any drop ≤ 1% of S(3) − S(0), in ≥ 90% of image series; **and** S(1) − S(0) ≥ 0.10 × (S(3) − S(0)) in ≥ 90% |
| P2 | usable gradient (unguided k = 20, 30, 40, all scenes) | first-order reach ρ̂ = ‖∇_{x̂0} S‖ · 0.01‖x̂0‖ / (T − S(x_ref)): a 1% latent change could cover ≥ 5% of the gap to target, in ≥ 90% of cases (gradients through the fp32 VAE decoder) |
| P3 | blur vs nuisance (unguided stages and references) | median over images of \|ΔS(nuisance)\| / ΔS(r = 2) ≤ 0.5, for each of the four nuisance controls |
| P4 | guided images | P1's monotonic condition holds on `k49_pre` in ≥ 80% of scenes, **and** median ΔS(3) on `k49_pre` / ΔS(3) on the same scene's reference ≥ 0.5 |
| P5 | gradient steps increase **measured** blur (held-out scenes, unguided k = 20, 30, 40) | normalised ascent in latent x̂0 (step 0.5% of ‖x̂0‖, at most 40 steps) until S ≥ T. Target reached in ≥ 70% of cases; where reached, disk-fit added r of the decoded result (frozen background tiles, against the starting decode) ≥ 1.5 px in ≥ 70%, with background contrast ratio ≥ 0.8 |

**Reported regardless of the pass or fail outcome:**
- every curve S(r);
- nuisance responses;
- calibration error of S3 and of S1 differences on held-out scenes, |f(ΔS) − r|;
- gradient norms;
- the score against the measured blur along each ascent.

**Only a passing candidate goes to the small generation test:**
- corrected operation-based target;
- the ρ and μ routes tested separately;
- the disk-fit evaluator at every guided step, because of the unresolved second issue, the under-response after
  guidance.

That test is specified after part C reports. If no candidate passes, predictor training on intermediate estimates
with explicit added-blur labels becomes the next TFG step.

---

## B. Results (A30, Nov 28, 22:14–23:26; 1.19 GPU-h; written after the run): `outputs/steer51/summary/`

**Execution.**
- Calibration took 107 s on the 8 calibration pairs. All 24 random directions matched within 5% (none unmatched).
- 29 evaluation pairs, 27 eligible by the pre-outcome rule.
- The benchmark was 2.9 s per arm, against an estimate of 1.13 h. Nothing was trimmed.
- 1,406 records.
- Only CamEdit val pairs were used. The test split and the held-out prompts are untouched.

**Matching.**
- Random directions need about 2.5–4× the learned feature strength to give the same immediate output change. The
  matched random w was:

  | learned w | matched random w |
  |---|---|
  | 0.35 | 1.0–1.2 |
  | 0.7 | 1.7–1.9 |
  | 1.4 | 4–6 |

- **Transfer to evaluation pairs** (achieved m, random / learned, median [IQR]; never retuned):

  | learned w | output-matched random | equal-feature random |
  |---|---|---|
  | 0.7 | 1.08 [0.91, 1.31] | 0.33 |
  | 0.35 | 1.27 [0.96, 1.67] | 0.33 |
  | 1.4 | 1.06 [0.99, 1.15] | 0.45 |

  At w_L = 0.35 the matched random arms received about 27% **more** output change than the learned arm on evaluation
  pairs. That is a bias toward random at that strength, so its loss count below is not evidence that the learned
  direction is worse.

**Primary test: blur specificity is not supported at any strength.**

| w_L | n (pairs usable for the test) | learned > matched-random median | losses | ties | median gain | p (Holm) |
|---|---|---|---|---|---|---|
| 0.7 | 10 | 4 | 4 | 2 | 0.00 px | 1.0 |
| 0.35 | 20 | 5 | 10 | 5 | 0.00 px | 0.91 |
| 1.4 | 3 | 1 | 2 | 0 | −0.12 px | 1.0 |

- **Only w_L = 0.35 has n ≥ 15.** There, the learned direction is not better than output-matched random directions:
  - it beats a median of 0% of the 8 random arms per pair;
  - the caveat on the larger random output change above applies.
- **At 0.7 and 1.4 the test is underpowered** (n = 10 and 3), because most pairs become unmeasurable. That loss is
  **the same for learned and matched random arms:**

  | learned w | learned measurable | output-matched random, median measurable |
  |---|---|---|
  | 0.7 | 11/27 | 11 |
  | 1.4 | 3/27 | 4 |

  So the destruction of measurable structure tracks the size of the output change, not the direction.

**Night 50's "beats random" was an edit-size effect.** Against **equal-feature** random arms (night 50's control,
about 3× smaller output change), the learned direction wins 8/1 at w_L = 0.7 (gain 0.06 px, p 0.039 unadjusted). The
advantage disappears at matched output change.

**Content change is also a matter of size, not direction.** At matched output change the learned arm's DINOv2 change
is within ±0.07 of the random median (+0.013 at 0.7).

**Useful control: 0 of 27 pairs at every strength.**
- No learned arm was on its pair's target and preserved.
- Median DINOv2 change was 0.058, 0.163 and 0.359 at w_L = 0.35, 0.7 and 1.4.

**Conclusion, scoped as frozen.** For this encoder direction (`down_blocks.3.resnets.1`, night 50 E3) and the tested
range:
- s = 4;
- w_L 0.35–1.4;
- activation window steps 31–49 in a continuation from k0 = 25;

there is no evidence of blur-specific influence beyond what any edit of the same output size produces. At the one
adequately powered strength the learned direction is indistinguishable from random. The other strengths are
underpowered for a positive claim, and their descriptive results also show no advantage.

This closes **this direction and range**, not activation steering generally. By the plan, step 4 (masked steering,
last-k windows) is **not** triggered.

## C. Results (CPU pod, Nov 28, 22:17–23:47; written after the run): `outputs/steer51/guide/`

**No candidate passed. The one with a usable gradient, S2, fails on independent measurement.**

| check | S1 (softplus) | S2 (pre-softplus) | S3 (calibrated S2) |
|---|---|---|---|
| P1 monotonic / 0–1 px | 100% / **80%** ✗ | 95% / 98% ✓ | undefined (see defect) |
| P2 usable gradient (reach ≥ 0.05) | **80%** of cases ✗ (median 0.39) | 100% ✓ (median 1.0) | as S2 |
| P3 nuisance / ΔS(2 px): contrast 0.7, 0.5; median 3, 5 | 0.03, 0.08, 0.27, **0.82** ✗ | 0.11, 0.25, **0.51, 0.94** ✗ | – |
| P4 guided `k49_pre`: monotonic; ΔS(3) vs reference | 100%; **0.44** ✗ | 100%; **0.20** ✗ | – |
| P5 ascent: target reached; measured r ≥ 1.5 px among reached | 73%; **1/11** ✗ (median r 0.99) | 67%; **1/10** ✗ (median r 1.04) | as S2 ✗ |

- **The central result is P5.**
  - Normalised gradient ascent drives the score to the operation-based target, which is the score of the same image
    with 3 px of background blur. The decoded result then measures only about **1 px** of added blur by disk fit, while
    the B₃ images themselves measure 3.0 px.
  - Contrast barely changes (ratios 0.97–1.00).
  - Visually (for example `stages/d09/asc_u40_S2.png`), the ascent softens edges and fine texture across the frame,
    **including the subject**, rather than defocusing the background.
- **P3 explains how:** a 5 × 5 median filter, which removes texture without blurring edges, moves S2 by 0.82–0.98 of a
  2 px blur at every stage. The score cannot tell texture removal from defocus, and the gradient takes the cheaper
  route.
- **P4 confirms the unresolved second issue:**
  - on images that guidance already pushed (`k49_pre`), 3 px of real blur moves S2 by only 0.20 of its effect on the
    same scene's reference;
  - S1 moves by only 0.44.
- **S1 also fails P2:** 20% of unguided cases have reach < 0.05. These are the sharp-start scenes from part A.

**Defect in the test construction** (found when reading the results; disclosed, not repaired after the fact):
- The frozen blur operation (`metrics48.posthoc`, the anti-aliased disk kernel of `measure18.disk`) is the
  **identity** for r ≤ 0.5 px: a disk of radius ≤ 0.5 lies inside the centre pixel. The r = 0.25 and 0.5 variants were
  bit-identical to r = 0 in all 60 image series.
- So the low-blur check effectively began at 0.75 px, and S3's calibration curve had two zero steps, which made S3
  undefined by its frozen rule.
- **This does not change the outcome:**
  - S3's normalised ascent is S2's (a monotone reparametrisation), so S3 fails P5 with S2;
  - P5 fails for every candidate.
- Sub-pixel blur needs a different operator, for example a Gaussian or a supersampled disk, in any future check.

**Consequence (frozen rule): output repair is inadequate.** No candidate passes, so the next TFG step is **predictor
training**. Parts A and C fix what that training must include:
1. Intermediate estimates (unguided **and** guided states), labelled by the explicit added-blur operation applied.
2. **Nuisance negatives**, such as texture removal (median and bilateral filters) and contrast changes, labelled as
   zero added blur, so that the gradient cannot satisfy the score by smoothing texture.
3. A non-saturating output, such as a log-radius or linear head, so that sharp starts keep a gradient.
4. Validation by the same P1–P5 checks with a sub-pixel-capable blur operator, with P5's independent disk-fit
   measurement as the deciding test.

The small TFG generation test stays blocked until a predictor passes P5.
