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

  At matched output change, learned and random arms lose measurable structure at similar rates.

**The advantage over equal-feature random controls disappeared after matching output change; no blur-specific
advantage was established.**
- Against **equal-feature** random arms (night 50's control, about 3× smaller output change), the learned direction
  wins 8/1 at w_L = 0.7 (gain 0.06 px, p 0.039 unadjusted).
- At matched output change that advantage is not seen.
- This is not proof that the earlier advantage was *entirely* an edit-size effect: matching was imperfect at 0.35, and
  0.7 and 1.4 are underpowered.

**Content change.** At matched output change, the learned arm's DINOv2 change is within ±0.07 of the random median
(+0.013 at 0.7). This is descriptive; it is not a test of equivalence.

**Useful control: 0 of 27 eligible pairs at every strength. This is the strongest practical finding.**
- No learned arm was on its pair's target and preserved.
- **The denominator is all 27 eligible pairs**, including those the edit made unmeasurable:

  | learned w | unmeasurable |
  |---|---|
  | 0.35 | 3 |
  | 0.7 | 16 |
  | 1.4 | 24 |
- Median DINOv2 change was 0.058, 0.163 and 0.359 at w_L = 0.35, 0.7 and 1.4.

**Conclusion, scoped as frozen.** For this encoder direction (`down_blocks.3.resnets.1`, night 50 E3) and the tested
range:
- s = 4;
- w_L 0.35–1.4;
- activation window steps 31–49 in a continuation from k0 = 25;

the learned direction has **no demonstrated advantage** over random directions of matched output change. This is not
proven equivalence:
- at the one adequately powered strength (0.35), the matched random edits were about 27% larger on evaluation pairs;
- at 0.7 and 1.4 too few pairs remained measurable.

No tested configuration produced a useful, preserved edit.

This justifies stopping **this encoder-direction search** (this direction and range). It does not show that
activation steering in general cannot work. By the plan, step 4 (masked steering,
last-k windows) is **not** triggered.

## C. Results (CPU pod, Nov 28, 22:17–23:47; written after the run): `outputs/steer51/guide/`

**These guidance quantities failed the prerequisite ascent test.**
- This is a CPU screening result: images and latents were optimised directly, **not** guided and then denoised further.
  It is not a TFG generation failure. It blocks the generation sweep under the frozen rule.
- S2, the candidate with a usable gradient, fails on independent measurement.

| check | S1 (softplus) | S2 (pre-softplus) | S3 (calibrated S2) |
|---|---|---|---|
| P1 monotonic / 0–1 px | 100% / **80%** ✗ | 95% / 98% ✓ | **undefined under the frozen calibration rule** |
| P2 usable gradient (reach ≥ 0.05) | **80%** of cases ✗ (median 0.39) | 100% ✓ (median 1.0) | not tested |
| P3 nuisance / ΔS(2 px): contrast 0.7, 0.5; median 3, 5 | 0.03, 0.08, 0.27, **0.82** ✗ | 0.11, 0.25, **0.51, 0.94** ✗ | – |
| P4 guided `k49_pre`: monotonic; ΔS(3) vs reference | 100%; **0.44** ✗ | 100%; **0.20** ✗ | – |
| P5 ascent: target reached; measured r ≥ 1.5 px among reached | 73%; **1/11** ✗ (median r 0.99) | 67%; **1/10** ✗ (median r 1.04) | not tested |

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
- **S3 status:** undefined under the frozen calibration rule, so it has no empirical result.
  - *Separate analytical note:* any increasing transform of S2 has S2's gradient direction, so it would share S2's
    weakness under normalised ascent.
  - The empirical statement covers S1 and S2 only.
- Sub-pixel blur needs a different operator, for example a Gaussian or a supersampled disk, in any future check.

**Consequence (frozen rule).** Output repair of the current predictor is inadequate, so the next TFG step is a
**bounded predictor experiment** (section D). The ascent shows why accuracy on ordinary examples is not enough:
optimisation finds texture-removal changes that raise the score without the intended defocus.

The small TFG generation test stays blocked until a predictor passes D's ascent gate.

---

## D. Bounded TFG predictor experiment (plan frozen Nov 29, 2026, before any data generation or training)

**Question.** Can a retrained, reference-conditioned predictor stay sensitive to the requested defocus operation, and
resistant to texture and contrast shortcuts, **when its own gradients are used to optimise images**?
- Passing D justifies only the small TFG sampling test (step 6). It does not show that guidance works during
  diffusion.
- Retraining is judged on whether the diagnosed failures are repairable, not on prediction error.

**Budget:**
- **One development round:**
  - data ≤ 2.0 GPU-h;
  - training ≤ 1.5 GPU-h;
  - at most 3 training configurations compared on the selection split.
- **One fresh validation** on the test split: ≤ 1.0 GPU-h plus CPU, run **once**.
- If the selected predictor fails the gate, this TFG objective is **closed as a bounded negative**, and a different
  guidance objective goes to the mentors. There is no second repair round against the same scenes.

### Step 1. Frozen splits (`prompts51.py`)

| split | prompts | seeds | use |
|---|---|---|---|
| train | 36 | 301–336 and 351–386 (72 scenes) | predictor training only |
| select | 12 | 401–412 | choosing among ≤ 3 configurations and checkpoints only |
| test | 12 | 501–512 | the final static suite and ascent gate, run once |
| dev (10 eligible) | – | 101–112 | **regression checks only**: reported, never used to select or decide (repeatedly inspected in parts A and C) |

- **No subject noun is shared** with the dev or confirmation lists or between splits (checked by
  `prompts51.overlap_check()`), and each background is new.
- **The confirmation prompts, the 12 held-out prompts and the CamEdit test split stay untouched.**
- **Scene-specific data stays in its split.** Every training image, guided state and mask comes from train-split
  scenes. Guided states for select and test are generated for evaluation only and never trained on.

### Step 2. Paired training examples

**Sources** (train split only):
- unguided decoded x̂0 at k = 10, 20, 30, 40, and the final image;
- guided pre-guidance estimates at k = 30, 40, 49 from the round-48 TFG configuration (current predictor, absolute
  target, late window).

**Masks:** subject and background regions from each scene's **unsteered final image**, using the round-48 region
pipeline. Guided states use their own scene's unsteered masks, and the guided-to-unsteered misalignment is recorded.

**Target: added defocus relative to the reference.** For a source y, the candidate is T(y), where T is a random
composition of the operations below. The label is a **per-pixel map of the added defocus operation's radius**. It is
never a total or absolute blur.

| operation | label contribution |
|---|---|
| background defocus of radius r, with the subject composited back (feathered) | r on background pixels |
| subject defocus of radius r_s (a negative for background guidance) | r_s on subject pixels |
| contrast ×c (c ∈ [0.5, 1.3]), median 3/5, bilateral, mild unsharp masking, brightness | 0 added (any blur y already has keeps its effect in both images) |
| compositions, in random order (for example, contrast then defocus, defocus then median) | the sum of the defocus contributions only |
| y unchanged | 0 |

- **Units.** r is the **disk-equivalent radius in px at 512**, the unit of the disk-fit evaluator.
- **The defocus operator must be valid below 1 px:** render at 4× (bicubic upsample, disk of radius 4r, area
  downsample).
- **Known kernel, not known total.** A kernel applied to an already-blurred or guided image is a known *additional*
  operation. Its label is that operation's r, not a total radius.

**Amendment (Nov 29, before any data generation): guided training steps.**
- The round-48 TFG late window is steps 34–49, so a "guided" estimate at k = 30 would be unguided.
- Guided training sources are therefore the pre-guidance estimates at **k = 37, 43 and 49**, after 3, 9 and 15 guided
  steps.
- Unsteered estimates are also saved at k = 37 and 43, so misalignment (1 − DINOv2 patch similarity, guided vs
  unsteered at the same step) can be recorded.
- Generator: `gen51.sh` / `gen51.py`. Paired examples are composed at training time from these sources and are not
  stored.

### Step 3. Reference-conditioned predictor

- **Input:** the reference and candidate images concatenated (6 channels, 256 × 256).
- **Output:** a per-pixel added-defocus map from a **linear head**, which does not saturate.
- **Loss:** Huber on the label map.
- **Guidance quantity:** the background-mask mean of the map; the target is the requested r directly, for example 3.
- **The reference is the same-seed unsteered image.** Its preparation cost (one unsteered pass per prompt) and its
  information must also be made available to every method compared in step 6.

### Step 4. Validation beyond the training renderer (static; select for choosing, test once for the decision)

**Sources:** unguided k = 20, 30, 40 and the final image, plus guided k = 40 and 49 for each scene.

| check | operations | pass (test split) |
|---|---|---|
| V1 defocus sensitivity | 4× supersampled disk, r ∈ {0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4}; the evaluator's own disk operator, r ≥ 0.75; Gaussian σ ∈ {0.5, 1, 2} (reported as σ, no unit conversion) | monotonic (drops ≤ 1% of range) in ≥ 90% of series for each operator family, and on guided sources separately; median \|P − r\| ≤ 0.5 px at r = 3 for disk operators |
| V2 nuisance shortcuts | median 3/5, bilateral, contrast 0.5/0.7/1.3, unsharp masking, and the combinations contrast+median and median+unsharp | median \|P_bg\| ≤ 0.5 px for each |
| V3 subject blur only | subject defocus r_s = 3, background unchanged | median \|P_bg\| ≤ 0.5 px |
| V4 content change | swap two 64 × 64 background tiles; paste a background patch from another test scene | median \|P_bg\| ≤ 0.5 px |

### Step 5. Ascent gate (test split, run once; the deciding test)

**Start states:** for each of the 12 test scenes, unguided k = 20, 30, 40 and guided k = 40, 49. That gives 60
states, and each runs at targets **1.5, 3 and 4.5 px**: 180 cases.

**Ascent:**
- normalised steps in latent x̂0 of 0.5% of ‖x̂0‖, at most 60, on P(decode(x), y₀);
- y₀ is the decoded start;
- stop when the reading reaches the target.

**Independent measurement of the decoded result:**
- **added defocus r:** disk fit on the frozen background tiles against y₀;
- **subject preservation:** DINOv2 similarity on the subject box ≥ 0.85, and subject DoG log-ratio ≥ −0.35;
- **background structure:** contrast ratio ≥ 0.8, and the result is measurable;
- **exploitation:** |P − r| ≤ max(1.33, 0.2 × target).

**A case succeeds iff** the target is reached ∧ measurable ∧ |r − target| ≤ max(1.33, 0.2 × target) ∧ subject
preserved ∧ structure kept ∧ the exploitation check holds. **The denominator is always all cases,** including
unreached and unmeasurable ones. Failures are reported by cause.

**Pass:**
- V1–V4 pass;
- success ≥ 60% at target 3;
- ≥ 50% at targets 1.5 and 4.5;
- ≥ 50% on guided start states at target 3.

**Comparisons through the identical gate:**
- **the current predictor**, as S1(x) − S1(y₀): expected to fail, which shows the gate discriminates;
- **an oracle ascent** toward B_target(y₀) as a ceiling;
- **the dev regression scenes**, which are reported only.

### Step 6. Small TFG sampling test (only if step 5 passes; specified after step 5 reports)

Test the ρ and μ routes separately and together on the test-split prompts, with:
- the disk-fit evaluator at every guided step;
- guided-to-reference misalignment measured;
- the reference's cost counted for every compared method.

---

## E. Execution plan for D (frozen Nov 29, 2026, after train-source generation and before any training, selection-split or test-split data)

Mentor sequence (Nov 29):
1. Freeze eligibility and the plan.
2. Generate the 100-step transfer set.
3. Train at most 3 configurations.
4. Run the predictor gate.
5. Run a repaired-TFG screen (only if step 4 passes).
6. Compare 50 and 100 steps.
7. Run one bounded NA-RFM 100-step check, independently of the predictor.
8. Score, then decide about confirmation.

This section freezes steps 1–4. Steps 5–8 are specified only after step 4 reports; step 7 gets its own plan.

**Hardware:**
- The A30 (fastest available; the data are on home storage), one resumable job at a time.
- Checkpoint every case; record unfinished comparisons as **incomplete**.

### E1. Training eligibility (train-source generation: 72 scenes, 0.38 GPU-h, `outputs/steer51/d/manifest.json`)

**The existing round-48 mask-area rule** (subject ≥ 0.5%, background ≥ 2% of the image) gives **63 training scenes**.

**The 9 exclusions:**
| scene | subject | area | reason |
|---|---|---|---|
| t21a | boot | 0 | no subject segmented |
| t23a | lantern | 0 | no subject segmented |
| t24a | violin | 0 | no subject segmented |
| t26a | skateboard | 0.005 | background area 0 |
| t33a | violinist | 0 | no subject segmented |
| t09b | duck | 0 | no subject segmented |
| t26b | skateboard | 0 | no subject segmented |
| t27b | backpack | 0 | no subject segmented |
| t33b | violinist | 0 | no subject segmented |

**Flagged, not excluded:** t05a (goat), whose subject mask covers only part of the animal (0.6%). No new exclusion is
invented; its uncertain pixels are handled by the global rule below.

**Uncertain boundary pixels** are omitted from supervision in **every** scene: weight 0 where 0.05 < feathered subject
mask < 0.95 (`metrics48.feather`).

**Grouping by source scene:**
- every snapshot and guided variant of a scene stays in that scene's split;
- both seeds of a training prompt are training;
- model selection uses the `select` prompts and final validation the `test` prompts (`prompts51`).

Select and test scenes get the same mask-area rule. Their ineligible scenes are listed and cannot be scored.

### E2. Select, test and 100-step transfer sources (GPU, ≤ 0.3 GPU-h)

- **`select` and `test` at 50 steps:** the same generator as training. Guided states are saved at k = 37, 40, 43
  and 49, so D's guided start states 40 and 49 exist.
- **`test` at 100 steps** (the transfer set: 12 scenes, same prompts and the same initial noise, `init_latent(seed)`):
  - unsteered trajectories only;
  - the snapshot matched to 50-step index k is 100-step index 2k + 1. Every 50-step timestep occurs in the 100-step
    DDIM schedule (leading spacing, offset 1), so noise levels match **exactly**, and t and σ are recorded;
  - final images and their own masks are saved. Each sampler has its own unsteered baseline.
- **The transfer set is never trained on.**

### E3. Training (≤ 1.5 GPU-h in total, at most 3 configurations, ≤ 0.45 GPU-h each)

**Pairs.**
- **Reference:** y, drawn uniformly from a scene's 11 sources. These are the final image, unsteered x̂0 at
  k = 10, 20, 30, 37, 40 and 43 (plus 49), and guided x̂0 at 37, 43 and 49. That is clean, unguided and previously
  guided states.
- **Candidate:** T(y).
- **Label:** a per-pixel map of the **additional** operation's disk-equivalent radius (px at 512):
  - (1 − α) · r on the background and α · r_s on the subject, with α the feathered subject mask;
  - downsampled to the 64 × 64 output;
  - weight 0 on uncertain pixels.

**Operations, each drawn independently:**
| operation | probability and parameters |
|---|---|
| background disk defocus | r = 0 with p = 0.2; otherwise r ~ U(0.25, 2) or U(2, 6) with equal probability |
| subject disk defocus (negative for background guidance) | p = 0.2, r_s ~ U(0.5, 4) |
| contrast | p = 0.3, c ~ U(0.5, 1.3), applied to the background or to the whole image (equal probability) |
| median filter (texture removal) | p = 0.3, size 3 or 5 |
| unsharp masking | p = 0.3, σ = 1, amount ~ U(0.3, 1.0) |
| brightness | p = 0.3, offset ~ U(−20, 20) |

- **Order:** the order of defocus relative to the nuisances is random. Nuisances contribute 0 to the label.
- **Defocus operator, valid below 1 px:** bicubic 4× upsample, then an FFT disk of radius 4r with reflect padding,
  then a 4 × 4 area downsample. The subject is composited back with α.
- **Gaussian blur is never used in training.** It is a validation-only operator, reported by σ, so Gaussian width and
  disk radius stay distinct.

**Model:**
- the BlurNet body (round-48 predictor) on 256 × 256 inputs, with a **linear head** (non-saturating) and a 64 × 64
  output map;
- Huber loss (δ = 0.5) with the weights above;
- Adam, lr 1e-3 with cosine decay, batch 16;
- checkpoints every 500 iterations; training stops at the configuration's time cap.

**Configurations** (the only three):
| | input | nuisance probability |
|---|---|---|
| C1 | (y, T(y)), 6 channels | 0.3 |
| C2 | (y, T(y), T(y) − y), 9 channels | 0.3 |
| C3 | as C2 | 0.5 |

**Guidance quantity:** the background-mask mean of the output map, in px of additional disk radius.

**Amendment (Nov 29, during the training smoke run; before any trained model was evaluated): defocus operator.**
- **The problem.** The smoke check showed the frozen "bicubic 4× upsample → disk 4r → 4 × 4 area downsample" operator
  is **discontinuous at r = 0**. At r = 0.25 it changed the image by 1.68 grey levels on average, against 0.11 between
  its r = 3 output and the evaluator's disk. The resampling round trip adds a blur floor of its own, so r = 0 (exact
  copy) and r → 0⁺ differ, and labels near 0 would be wrong.
- **Replacement (`ops51.disk_sub`):** the disk of radius r convolved with the bilinear pixel-reconstruction tent,
  sampled at integer offsets, applied in linear light at 512. It is exactly the identity at r = 0, continuous and
  monotonic in r, and close to the evaluator's disk at r ≥ 1.
- **The smoke check now requires:**
  - a monotonic change over r = 0.01–3;
  - r = 0.01 within 5% of the r = 1 change;
  - agreement with the evaluator's disk at r = 3 within 25% of that disk's own change.
- **The aborted C1 run** (500 iterations, 0.04 GPU-h, the old operator) was moved to `train_superseded_bicubic/` and is
  not used. Its time stays on the ledger.
- **The same operator replaces "4× disk" in E5** (G1 accuracy and monotonic checks).

### E4. Model selection (`select` split only; ≤ 0.3 GPU-h)

- **Candidates:** the final checkpoint of each configuration (3 candidates).
- **Selection score:** ascent success at target 3 px (D step 5's definition and success rule) on the select scenes'
  unguided k = 20, 30, 40 and guided k = 40, 49 states.
- **Tie-break:** median |P − 3| at r = 3 (4× disk).
- **The choice is frozen** before any test-split predictor output.

### E5. Predictor gate (`test` split, run **once** with the selected checkpoint; ≤ 1.0 GPU-h)

The thresholds are D's, plus G2 and G5:

| | check | pass |
|---|---|---|
| G1 | known blur (D V1) | monotonic in ≥ 90% of series per operator family (4× disk; the evaluator's disk for r ≥ 0.75; Gaussian σ 0.5, 1, 2), overall and on guided sources; median \|P − r\| ≤ max(0.5, 0.2r) at r = 1, 2, 3, 4 (4× disk) |
| G2 | sharp starts | gradient reach ‖∇_{x̂0} P‖ · 0.01‖x̂0‖ / 3 ≥ 0.05 in ≥ 90% of unguided start states |
| G3 | nuisance shortcuts (D V2–V4) | median \|P_bg\| ≤ 0.5 px for each nuisance, combination, subject-only blur and content change |
| G4 | gradient following (D step 5) | success (D's definition, all cases in the denominator) ≥ 60% at target 3; ≥ 50% at 1.5 and at 4.5; ≥ 50% on guided starts at target 3 |
| G5 | 100-step transfer | on the 100-step states matched to k = 20, 30, 40 and the final image: G1's monotonic and r = 3 accuracy conditions; and ascent success at target 3 on the 100-step unguided starts ≥ (50-step unguided success at target 3 on the same scenes) − 15 points |

**Pass = G1 ∧ G2 ∧ G3 ∧ G4 ∧ G5.**
- The current predictor (relative form) and an oracle ascent run through G4 as references.
- The dev scenes are regression checks only.
- **If the gate fails:** stop TFG generation experiments and report the failure. No checkpoint or configuration is
  substituted after test-split output exists.

## E. Results (A30, Nov 29; written after the gate): `outputs/steer51/d/eval/`

**Verdict: the predictor gate FAILS (G2 and G4). Per E5, TFG generation experiments (D step 6, plan steps 5–6) stop
here.** No other checkpoint or configuration was evaluated on the test split.

GPU time (ledger `outputs/steer51/d/ledger.json`):

| stage | GPU-h | cap |
|---|---|---|
| train-source + select/test/100-step generation (Ddata) | 0.54 | 2.0 |
| training C1–C3 (Dtrain; includes the 0.04 superseded bicubic run) | 1.39 | 1.5 |
| selection (Dsel) | 0.16 | 0.3 |
| select-split diagnostic (Ddiag, added after selection, before the gate) | 0.28 | 0.2 — **overran by 0.08** (the script ticked the ledger but did not stop at the cap) |
| gate (Dgate) | 0.52 | 1.0 |

### E3. Training
Each configuration stopped at its 0.45 GPU-h cap. Final training loss (Huber, last 500 iterations): C1 0.013,
C2 0.010, C3 0.014 (C3 saw fewer iterations because of its higher nuisance rate).

### E4. Selection (select split, 10 eligible scenes × 5 start states, target 3) — `selection.json`

| | C1 | C2 | C3 |
|---|---|---|---|
| ascent success at T = 3 | 0.02 | 0.02 | **0.04** |
| off-target / unmeasurable / exploitation | 38 / 9 / 2 | 45 / 4 / 0 | 44 / 3 / 1 |
| static: G1, G3 on select | pass | pass | pass |
| median \|P − 3\| at r = 3 (disk_sub) | 0.27 | 0.20 | 0.37 |

C3 was selected by the frozen rule (highest ascent success).

### Diagnostic before the gate (select split only) — `diag_select.json`, `diag_select/`
Added because the select ascent rate was near zero while every static check passed; it decides whether the failure is
the evaluator's or the predictor's. It uses eval51's own code and never reads the test split.

| arm (50 cases) | measured r, median [IQR] | on target | P median |
|---|---|---|---|
| known blur disk_sub, T = 1.5 / 3 / 4.5 | 1.54 / 3.04 / 4.52 [±0.05] | 100% / 100% / 100% | 1.25 / 2.70 / 4.28 |
| oracle latent ascent, T = 3 | 2.84 [2.32, 2.91] | 74% | — |
| C3 ascent, T = 3 | **0.25** [0.13, 0.47] | 8% | 3.08 (median 9 steps) |

The evaluator measures a known blur correctly, and a 3 px background blur is reachable through the same VAE decoder.
The predictor's ascent reaches its target in a few steps with a small edge-localised change (mean |Δ| 1–5 grey
levels; DINO 1.00; contrast ratio 1.00) that the disk fit reads as ≈ 0.25 px. This is predictor exploitation, not a
measurement fault, so the gate was run as frozen.

### E5. Gate (test split, 11 eligible scenes, run once) — `gate.json`

| check | result | pass? |
|---|---|---|
| G1 known blur | 50-step: monotonic 97% (all three families), 100% guided; median \|P − r\| 0.34 / 0.45 / 0.34 / 0.21 at r = 1/2/3/4 | ✅ |
| G2 gradient reach on sharp starts | 64% of unguided start states ≥ 0.05 (needs ≥ 90%) | ❌ |
| G3 nuisance | every nuisance median \|P\| ≤ 0.5 | ✅ |
| G4 gradient following | success 7% at T = 3 (needs 60%); 7% at 1.5, 9% at 4.5 (need 50%); 9% guided at T = 3 (needs 50%) | ❌ |
| G5 100-step transfer | static: monotonic 98%, \|P − 3\| 0.25; ascent 6% vs 6% at 50 steps | ✅ (only relative to a near-zero baseline) |

Ascent outcomes (55 cases per target; all cases in the denominator):

| arm | success at T = 3 | measured r median | P median | main failure |
|---|---|---|---|---|
| selected predictor C3 | **7%** | 0.13 | 3.09 | off target 51/55 |
| current predictor (relative form, reference) | 24% | 1.20 | 3.05 | off target 26, unmeasurable 11 |
| oracle ascent (reference) | 62% | 2.84 | — | off target 9 |

### Interpretation (scoped to this predictor, these 3 configurations and this ascent)
- **Static accuracy does not transfer to gradient following.** On unseen scenes the reference-conditioned predictor
  reads known blur monotonically and to within ≈ 0.4 px, and ignores the tested nuisances; the same predictor, used as
  an ascent objective, is satisfied by near-imperceptible edge perturbations. Its ascent success (7%) is below the
  current predictor's (24%), even though the current predictor fails every static check the new one passes.
- The target itself is reachable (oracle 62% on the same starts), so the failure is in the objective, not in the
  decoder path or the evaluator.
- What this does **not** show: that no predictor can work. Untested here: adversarial or ascent-in-the-loop training,
  input smoothing or randomised operators at read time, constraining the ascent to a blur-parameterised family, or
  longer training. Any such attempt would be a new, separately frozen predictor round with a fresh test split, since
  this test split has now been used.
- G5's pass is uninformative: it only says 100-step ascent is no worse than an already-failing 50-step ascent.

### Consequences for the remaining plan
- Steps 5–6 (repaired-TFG screen; 50 vs 100 steps with this predictor): **not run**, per the stop rule.
- Step 7 (bounded NA-RFM 100-step check) does not use the predictor; it still needs its own frozen plan before it runs.

## F. Explicit-target guidance diagnostic (plan frozen Nov 29, 2026, before any output of `target51.py`)

**Question.** When the objective explicitly specifies the desired image change, can diffusion follow it without
redrawing the scene? This is a diagnostic, not a method: the target already exists by post-processing. It tests
whether generation-time control works before any further learned objective is built. Motivated by the oracle latent
ascent (62% on the test starts), which does **not** show that the change survives continued denoising.

### F1. Reference and target (frozen)
- Reference y: the stored unsteered SD 1.5 final image of each eligible scene (DDIM 50 steps, CFG 7.5, 512),
  `d/{select,test}/scenes/<id>/final.png`, with its stored masks (`regions.npz`). Nothing is regenerated for the
  reference; the unguided arm must reproduce it (smoke check: mean |Δ| ≤ 0.5 grey levels).
- Target: q8(α·y + (1 − α)·disk_sub(y, 3)), α = feathered subject mask; the known 3 px background blur with the
  subject retained (disk_sub measures 3.04 under the evaluator, section E).

### F2. Guidance (one window, one objective, small strength grid)
- Objective: image-matching loss mean((decode(x̂0) − target)²) over the whole image, sRGB in [0, 1].
- Update, at each guided step k: x̂0 ← x̂0 − η‖x̂0‖ · g/‖g‖, 5 times (g = gradient with respect to the x̂0 latent,
  through the fp32 VAE decoder); then the unchanged DDIM update from the edited x̂0. No gradient through the UNet.
- Window: steps 34–44 (11 guided steps); steps 45–49 unguided, so the final image tests persistence.
- Strengths η per iteration: g1 0.001, g2 0.003, g3 0.009 (total movement per guided step 0.5%, 1.5%, 4.5% of ‖x̂0‖),
  plus `none` (η = 0).

### F3. Splits and selection
- Smoke: one train-split scene (regression of `none`; timing). Not scored.
- Strength choice on the **select** split (10 eligible scenes; arms none, g1, g2, g3): highest success; ties → smallest
  median |r − 3|. Applied mechanically; no strength is added after seeing results.
- Report on the **test** split (11 eligible scenes; arms none + the selected strength). The test split was used once
  before, for the predictor gate (a different question); no guidance choice is made on it.

### F4. Measurement (the final generated image, against the reference y; eval51's code)
- r: disk fit on the frozen background tiles of y (independent of the pixel loss).
- Success = measurable ∧ |r − 3| ≤ 1.33 ∧ subject preserved (DINOv2 CLS on the subject box ≥ 0.85, DoG log-ratio
  ≥ −0.35) ∧ background structure (grey-level std ratio ≥ 0.8). All cases in the denominator.
- Outcome per case, in this order: success; unmeasurable; content change (on target but preservation or structure
  fails); transient (decoded x̂0 at step 44 on target, final not); not reached.
- Also reported: final r and step-44 r medians, subject DINO, mean |final − target| on the background (vs the
  reference's own distance to the target) and on the subject.

| outcome pattern | reading (mentor's table) |
|---|---|
| success with preservation | the tested predictor objective was a major bottleneck; a working diagnostic baseline |
| mostly transient | persistence through sampling is a bottleneck |
| mostly content change or not reached | explicit target guidance is limited in this setup |

### F5. Budget
≤ 0.6 GPU-h (ledger stage Ftarget, enforced per case; unfinished cases recorded as incomplete). One A30 session:
smoke → select → test.

## F. Results (A30, Nov 29, 13:06–13:20; 0.23 GPU-h; written after the run): `outputs/steer51/d/target/`

**Verdict: 0 / 11 test successes (0 / 10 on select at every strength). The run does not answer F's question, because
the frozen update barely changes the sampling state (design flaw below).**

- Smoke: the unguided arm reproduces the stored reference exactly (mean and max |Δ| = 0).
- Selection: all strengths 0% success; g3 chosen by the tie-break (smallest median |r − 3|).

| split, arm | success | outcomes (transient / not reached / content / unmeasurable) | r at step 44 (x̂0), median | final r, median | subject DINO | background MAE to target (reference's own) |
|---|---|---|---|---|---|---|
| select, none | 0/10 | 1 / 9 / 0 / 0 | ≈ 0 | 0.00 | 1.000 | 9.02 (9.02) |
| select, g1 | 0/10 | 1 / 9 / 0 / 0 | ≈ 0 | 0.13 | 1.000 | 8.82 |
| select, g2 | 0/10 | 1 / 9 / 0 / 0 | 0.88 | 0.13 | 1.000 | 8.51 |
| select, g3 | 0/10 | 3 / 7 / 0 / 0 | 1.19 | 0.13 | 0.998 | 7.95 |
| test, none | 0/11 | 1 / 10 / 0 / 0 | ≈ 0 | 0.00 | 1.000 | 9.71 (9.71) |
| **test, g3** | **0/11** | 3 / 8 / 0 / 0 | 1.29 | 0.13 | 0.995 | 8.24 |

(The few "transient" cases in the `none` arm are scenes whose unguided step-44 estimate is itself soft.)

### Design flaw (found after the run, by checking the update arithmetic)
The frozen update edits x̂0 and then **recomputes the noise estimate from the unchanged latent**,
ε' = (z_t − √ᾱ_t x̂0′)/√(1 − ᾱ_t), before the DDIM step. With that arithmetic only a fraction
√ᾱ_{t−1} − √ᾱ_t·√((1 − ᾱ_{t−1})/(1 − ᾱ_t)) of the x̂0 edit enters z_{t−1}: **0.05 at step 34, 0.10 at step 42,
0.13 at step 44** (SD 1.5 schedule, 50-step DDIM). The rest is absorbed into ε' and re-predicted away at the next
step. Keeping ε fixed (the usual x̂0-guidance form) would carry 0.79–0.96 of the edit. The script inherited the
recompute from gen51's sampling arithmetic, where it is an identity because x̂0 is unedited.

### Interpretation (scoped)
- What the run shows: with x̂0 edits transmitted at 5–13% per step, guidance of up to 4.5% of ‖x̂0‖ per step moves the
  step-44 estimate to ≈ 1.2–1.3 px and the final image to ≈ 0.1 px, with the subject untouched (DINO ≥ 0.97 in every
  case) and the background only ≈ 15% closer to the target.
- What it does **not** show: that diffusion cannot follow an explicit target, or that the blur is lost by denoising.
  The drop from step 44 to the final image is what the attenuation predicts (the last 5 unguided steps re-predict x̂0
  from a latent that holds little of the edit), so "transient" outcomes here are not evidence about persistence.
- None of the mentor's three outcome patterns can be read from this run.

### Proposed amendment (not run; needs approval)
Same reference, target, loss, window (34–44, steps 45–49 unguided), strength grid, splits, selection rule and
measurement; one change: the DDIM step uses the **original** ε with the edited x̂0
(z_{t−1} = √ᾱ_{t−1} x̂0′ + √(1 − ᾱ_{t−1}) ε). Est. ≈ 0.25 GPU-h. The test split would then have been used for F twice;
that reuse would be disclosed, and only the amended arm would be reported as F's answer.

## F2. Corrected implementation (development rerun; amendment frozen before any output of `UPDATE=tfg`)

Status of the two runs: **F (first run) is kept in the record as an implementation diagnostic**; F2 asks whether the
repair helps **on these same scenes**. The select split is reused for the strength choice and the test split is
**reused evaluation** (its scenes and F's outputs on them have been inspected). F2 is therefore not an independent
success claim; that needs fresh scenes (F3 below).

### F2.1 Update algebra (checked against upstream before writing code)
- Intended formulation: upstream TFG's x̂0 (μ) guidance, `Training-Free-Guidance/methods/tfg.py` l. 118–129:
  x_{t−1} = DDIM(z_t, ε) + √ᾱ_{t−1} · Δ0, Δ0 = x̂0′ − x̂0, where DDIM(z_t, ε) is the ordinary η = 0 step from the
  model's own ε (so it uses the unedited x̂0). For η = 0 this equals √ᾱ_{t−1} x̂0′ + √(1 − ᾱ_{t−1}) ε.
- F's update instead stepped from ε′ = (z_t − √ᾱ_t x̂0′)/√(1 − ᾱ_t), which carries
  √ᾱ_{t−1} − √ᾱ_t √((1 − ᾱ_{t−1})/(1 − ᾱ_t)) of Δ0 (0.05–0.13 over steps 34–44).
- Earlier experiments that edit x̂0 and recompute ε (round 48 RFM / NA-RFM, night 50 activation steering and NA) **match
  their upstream method** (na-rfm `ddim_sampling.py` recomputes ε from the edited x0 in both the RFM-wrapper and
  `ddim_step` paths), so they are not implementation errors. The same one-step attenuation does apply to them, which
  limits what their weak or non-persistent effects say about persistence through sampling. The TFG runs (round 48,
  gen51 guided states) used upstream TFG code and are unaffected.

### F2.2 Checks before any scored case (smoke; train-split scenes t01a–t03a only)
1. Reproduction: the unguided arm reproduces the stored reference (mean |Δ| ≤ 0.5).
2. Algebra: diffusers' DDIM step equals √ᾱ_{t−1} x̂0 + √(1 − ᾱ_{t−1}) ε with the ᾱ_{t−1} the code uses (max error
   ≤ 1e-3 of scale), at k = 34, 39, 44.
3. **Direct propagation:** a known latent edit δ (seeded, 1% of ‖x̂0‖) applied to x̂0 at k = 34, 39, 44; measured
   coefficient ⟨Δz_{t−1}, δ⟩/‖δ‖² for both update forms must match the analytic value within 0.01.
4. Survival (reported, not gating): x̂0 replaced once by the VAE encoding of the target at k = 34, 39 or 44, then
   unguided to the end; final r and background distance to the target, both forms. One-step coefficients describe
   one step only; this measures what survives the remaining denoising.
Any failure of 1–3 stops the run before select.

### F2.3 Fixed from F
Reference, target, loss, window 34–44 (45–49 unguided), ITERS 5, strengths g1–g3, splits, selection rule,
measurement and outcome classes: unchanged. Only the DDIM step changes (`UPDATE=tfg`). Selection is repeated on
select; the selected arm and `none` are run on test and reported as reused evaluation. Outputs `d/target_tfg/`;
ledger stage Ftarget2, ≤ 0.5 GPU-h.

### F3. Confirmation (only if F2 shows success with preservation)
New scenes (new prompts and seeds, not used anywhere in study 3), the F2 configuration unchanged, specified and frozen
before generation.

**F2 amendment (after a failed smoke, before any scored output).** The first F2 smoke failed check 1: the unguided
arm differed from the stored reference by mean 0.55, max 45 grey levels (limit 0.5). Cause: the base DDIM step used
the model's ε directly, while the references were made with ε recomputed from x̂0 — equal algebraically, different in
float round-off, amplified over 50 fp16 steps; the size matches the sampler's documented numerical floor (round 48:
mean 0.4–0.7, max 40–42 from batch splitting alone). Fix without loosening the threshold: the base step uses ε
recomputed from the **unedited** x̂0 (the references' arithmetic), then + √ᾱ_{t−1}·Δ0 — the same TFG update
algebraically, and bitwise the reference when Δ0 = 0. The run stopped before select, as F2.2 requires; the smoke
output was overwritten by the rerun.

## F2. Results (A30, Nov 29, 13:29–13:44; 0.26 GPU-h; written after the run): `outputs/steer51/d/target_tfg/`

**Development rerun on reused scenes, not an independent result.** Test scenes x01–x12 were inspected in F and E.

### Checks (smoke, train scenes t01a, t01b, t02a)
| check | result |
|---|---|
| 1. unguided arm reproduces the stored reference | mean and max \|Δ\| = 0 (after the amendment above; the first F2 smoke, 0.55 / 45, is kept as `smoke_failed_floor.json` on DSMLP) |
| 2. DDIM step = √ᾱ_{t−1} x̂0 + √(1 − ᾱ_{t−1}) ε | max error 0 |
| 3. one-step propagation of a known edit, k = 34 / 39 / 44 | TFG form 0.789 / 0.885 / 0.958; recompute form 0.054 / 0.073 / 0.126; all within 2e-7 of the analytic values |

**Survival probe** (x̂0 replaced once by the encoded target at step k, then unguided to the end; 3 train scenes):

| k | TFG form: final r (per scene) | subject DINO | recompute form: final r |
|---|---|---|---|
| 34 | 2.29, unmeasurable, 2.68 | 0.78–0.97 | 0.00–0.25 |
| 39 | 2.59, 2.82, 2.85 | 0.80–0.98 | 0.00 |
| 44 | 2.94, 3.00, 2.99 | 0.89–0.99 | 0.00–0.80 |

A one-time full edit at step 44 survives the remaining 5 steps almost intact; an edit at step 34 keeps most of the
blur but lets later steps change content more.

### Selection (select split, 10 scenes)
| arm | success | transient / content / not reached / unmeasurable | final r | r at step 44 | subject DINO |
|---|---|---|---|---|---|
| none | 0.0 | 1 / 0 / 9 / 0 | 0.00 | 0.00 | 1.000 |
| g1 | 0.0 | 1 / 0 / 9 / 0 | 0.19 | 0.99 | 0.997 |
| g2 | 0.2 | 3 / 0 / 4 / 1 | 1.21 | 1.82 | 0.978 |
| **g3** | **0.6** | 2 / 1 / 0 / 1 | 2.36 | 2.79 | 0.950 |

g3 selected (frozen rule).

### Test split (11 scenes, reused evaluation)
| arm | success | transient / content / not reached / unmeasurable | final r | r at step 44 | \|r − 3\| | subject DINO | background MAE to target (reference's) |
|---|---|---|---|---|---|---|---|
| none | 0/11 | 1 / 0 / 10 / 0 | 0.00 | 0.00 | 3.00 | 1.000 | 9.71 (9.71) |
| **g3 (F2)** | **6/11 (55%)** | 1 / 2 / 1 / 1 | **2.66** | 2.81 | 0.34 | 0.952 | 3.94 |
| g3 (F, recompute) | 0/11 | 3 / 0 / 8 / 0 | 0.13 | 1.29 | — | 0.995 | 8.24 |

Per case (F2, g3): successes x05, x07, x08, x09, x10, x11 (final r 2.58–2.80, DINO 0.91–0.98); content change x03
(snail, r 2.69, DINO 0.82: shell texture softened) and x12 (fisherman, r 2.28, DINO 0.51: very small subject box);
transient x01 (koala: r 2.52 at step 44, 0.00 final; its background is already soft, reference-to-target MAE 1.73);
not reached x04 (r 1.30); unmeasurable x02.

Figure: `outputs/steer51/figs/f2_test_grid.jpg`. Columns: reference, target, F (recompute), F2; rows: x07, x10, x08,
x03, x12, x01.

### Interpretation (scoped: SD 1.5, DDIM 50, one window 34–44, x̂0-space image-matching guidance, these scenes)
- **The repair is what changes the outcome.** Same scenes, target, loss, window, strengths and measurement: 0/11 →
  6/11, median final r 0.13 → 2.66. F's null result was the update arithmetic, not diffusion.
- **Mentor's table:** the dominant pattern is "target blur survives sampling with preservation" (6/11; 6/10 on
  select). Persistence is not the main bottleneck here: the median drop from step 44 to the final image is 0.15 px,
  and only 1/11 case is transient. The remaining failures are content change on the subject (2/11) and one each of
  not reached, transient and unmeasurable.
- **Relation to the predictor result (E)** (wording revised after mentor review): explicit-target guidance
  establishes feasibility; the learned predictors tested so far have not supplied comparably useful guidance. This
  does **not** isolate the predictor as the only bottleneck: the explicit target carries far more information than a
  scalar blur score, and E's 7% (latent ascent from saved states) and F2's 6/11 (guided sampling from noise) are
  different tests. F2 is a diagnostic baseline, not a method, because the target is post-processing.
- **Limits:** reused scenes and selection on 10 scenes with a 3-point grid; n = 11; g3 is the largest strength tried
  (the optimum may lie above it); subject preservation by DINO on the subject box is weak for very small subjects;
  subject pixels still change (median subject MAE to reference ≈ 9 grey levels) even when DINO passes. Passing the
  DINO criterion therefore means "subject preserved by that criterion", not "subject unchanged".
- **Earlier experiments:** round 48 and night 50 NA-RFM / activation edits use the recompute arithmetic of their
  upstream method. The probe shows that arithmetic transmits 5–13% of an x̂0 edit per late step, and that even a full
  one-time replacement under it leaves r ≈ 0–0.8 in the final image. Their weak or non-persistent late effects should
  therefore not be read as evidence that diffusion erases late edits. Those results **remain valid for the update rule
  they tested**: the recompute rule is upstream NA-RFM's own, so it is not an implementation bug there. Running
  NA-RFM with TFG's propagation rule would be a **new NA-RFM variant**, to be named and reported separately from the
  original method.

### Next (not run)
F3 confirmation on fresh scenes with the F2 configuration unchanged (g3, window 34–44), frozen before generation.

## F3. Confirmation on fresh scenes (plan frozen Nov 29, 2026, before any F3 generation)

**Question.** Can an explicit photographic edit be introduced during sampling and retained with acceptable
preservation? No strength or configuration tuning: F2's configuration is run once on new scenes.

| item | frozen |
|---|---|
| configuration | F2 unchanged: TFG-form update (base step bitwise the unsteered sampler, + √ᾱ_{t−1}·Δ0); g3 (η = 0.009·‖x̂0‖, 5 iterations per guided step); window 34–44, steps 45–49 unguided; SD 1.5, DDIM 50, CFG 7.5, 512; target q8(α·y + (1 − α)·disk_sub(y, 3)); loss mean((decode(x̂0) − target)²) |
| inputs | 36 new prompts (`prompts51.CONFIRM_F3`, ids f01–f36, seeds 601–636); no subject noun appears in any earlier prompt (dev, confirm, train, select, test); one seed each |
| eligibility | from the unsteered image only: round-48 masks, subject area ≥ 0.005 and background area ≥ 2% (the study 3 rule); decided before guidance runs on that scene |
| primary outcome | success = target blur (measurable, \|r − 3\| ≤ 1.33) **and** subject preservation (DINOv2 CLS ≥ 0.85, DoG log-ratio ≥ −0.35) **and** background structure (grey std ratio ≥ 0.8), on the final image |
| denominator | every eligible scene; unmeasurable, unfinished or budget-truncated scenes count as failures and are listed |
| statistics | success rate with a scene-level 95% Wilson interval; medians with scene-bootstrap 95% CIs (10,000 resamples, seed 0) |
| pre-stated reading | Wilson lower bound ≥ 0.30 → F2's feasibility replicates on fresh scenes; upper bound < 0.30 → it does not replicate; otherwise inconclusive |
| preservation, reported separately | subject DINO; subject pixel change vs the reference (mean \|Δ\| on the subject mask, on its 8 px-eroded interior, fraction of subject pixels changed > 10 grey levels); background MAE to the target; visual failures (below). Passing DINO is reported as "preserved by the criterion", never as "unchanged" |
| visual review | before any metric is read (the run log prints progress only): a contact sheet of reference / target / guided final for every eligible scene, labelled by id; each scene gets one or more of V1 subject change (identity, shape, texture or pose visibly altered), V2 scene change (background object added, removed or moved beyond blurring), V3 artifact (noise, colour shift, banding, halo at the subject edge), V0 none. Recorded in `d/f3/visual.json` and committed before `f3_report.py` is first run. Reviewer: Claude; not blind to arm (the guided image is identifiable) |
| baseline | the post-processing operation itself (the target image), measured with the same evaluator and preservation metrics. Guidance cannot be "better" by approaching it; the baseline shows what the operation alone gives, and the comparison is whether sampling-time guidance can introduce and retain it with acceptable preservation |
| cost | ledger stage F3 (cap 0.8 GPU-h) covers unsteered reference generation, masks, target construction, guided sampling and measurement; per-phase seconds reported |
| code | `f3_51.py` (generation and measurement), `f3_report.py` (analysis), both committed with this plan |

Contingencies: if the budget cap truncates the run, unfinished eligible scenes are failures and the report says so;
no scene is regenerated or replaced.

## F3. Results (A30, Nov 29, 14:14–14:26; 0.19 GPU-h; written after the run): `outputs/steer51/d/f3/`

Visual review (`visual.json`, commit 8f70368) was recorded before any metric was read; the analysis is the frozen
`f3_report.py` (`f3_report.json`).

**Scenes.** 36 generated; 32 eligible; excluded by the mask rule from the unsteered image: f05 seal, f18 teddy bear,
f19 sailboat, f23 volleyball. No scene failed to finish.

### Primary outcome
**20 / 32 successes (62.5%; 95% Wilson 45–77%). Pre-stated reading: F2's feasibility replicates on fresh scenes**
(lower bound 0.45 ≥ 0.30).

| outcome | n |
|---|---|
| success | 20 |
| content change (on target; preservation or structure criterion fails) | 6 (f16, f17, f29, f32, f33, f35) |
| transient (on target at step 44, not in the final image) | 2 (f03, f13) |
| not reached | 2 (f02, f06) |
| unmeasurable | 2 (f04, f10) |

### Secondary (medians, scene-bootstrap 95% CI)
| quantity | guided (g3) | post-processing baseline (target itself) |
|---|---|---|
| success under the same criterion | 20/32 (45–77%) | 25/32 (61–89%) |
| final r | 2.15 [1.98, 2.54] (n 30 measurable) | 3.04 [3.04, 3.04] |
| r at step 44 → final drop | 2.64 → 2.15; drop 0.28 [0.18, 0.36] | — |
| subject DINO | 0.961 [0.930, 0.967] | 0.957 [0.941, 0.980] |
| subject pixel change, mean \|Δ\| (mask / 8 px interior) | 9.3 / 9.4 grey levels | 0.006 / 0.0 |
| fraction of subject pixels changed > 10 grey levels | 0.45 [0.35, 0.49] | ≈ 0 |
| background MAE to the target (reference's own) | 4.9 (7.3) | 0 |

Visual review (32 scenes): V1 subject change 5 (f09 toucan beak/feathers softened, f10 beaver fur redrawn, f21
watch face softened, f26 watering can softened, f36 beekeeper face/suit softened); borderline 3 (f07, f12, f15);
V2 scene change 0; V3 artifacts 0. Layout and background content were preserved in every scene. Mask problems
noted in 4 scenes (f16 canister masked as "kettle", f17 narrow strip, f32 drummer head only, f34 pilot jacket only).

Sensitivity (not pre-registered): success **and** visual V0: 16/32 (50%; Wilson 34–66%). Among the 25 scenes where
the baseline itself passes the criterion: 19/25 (76%; 57–89%).

Cost (F3 ledger 0.19 GPU-h, A30): unsteered reference generation 103 s, target construction 4 s, guided sampling 442 s,
masks + measurement ≈ 127 s, for 36 scenes (32 guided). Guidance costs ≈ 14 s per scene against ≈ 3 s for the
unsteered sample.

Figure: `outputs/steer51/figs/f3_grid.jpg` (reference / target / guided; f14, f28 success; f36 success with V1; f10
unmeasurable with V1; f06 not reached; f03 transient).

### Interpretation (scoped: SD 1.5, DDIM 50, x̂0 image-matching guidance, window 34–44, g3, these 32 scenes)
- **Answer to F3's question: yes, with qualifications.** An explicit 3 px background blur can be introduced during
  sampling and retained to the final image in most fresh scenes (26/32 reach |r − 3| ≤ 1.33; 20/32 also pass the
  preservation criterion), with no scene redrawn.
- **Persistence through the unguided steps is a small loss, not a barrier:** median 0.28 px between step 44 and the
  final image. The delivered blur undershoots the target (median 2.15 vs 3; F2 2.66).
- **Preservation is the weak point, and the criterion is imperfect in both directions.** The subject is not pixel-
  stable (median 9 grey levels; 45% of subject pixels change > 10), and 5 scenes show visible subject change, 4 of
  which the DINO criterion scores as preserved. Conversely the criterion fails the post-processing operation itself in
  7/32 scenes, because the background-contrast check penalises legitimate blur and the DINO box includes background
  and depends on the mask. "Preserved" therefore means "passes this criterion", not "unchanged".
- **Against the baseline:** the operation applied after generation delivers exactly 3 px with an untouched subject;
  sampling-time guidance delivers ≈ 2.2 px and alters subject pixels. The diagnostic value is that generation-time
  control of this edit is feasible; nothing here shows an advantage over post-processing.
- **For learned guidance:** this is the feasibility baseline against which a learned objective can now be compared
  under the same sampler, update, window and measurement.

## G. Next round (mentor review after F3): preservation first, then source anchoring

Bokeh Diffusion (Fortes et al.) availability, checked Nov 29: released weights are a FLUX.1-dev adapter only (no SD 1.5
checkpoint); the condition is a global scalar 0–30 (units not stated), no spatial map; requires CUDA 12.6, flash-attn
and FLUX.1-dev. It is related work and a capability comparison, not a drop-in baseline on this SD 1.5 setup or the
1080 Ti.

### G1. Repaired preservation evaluation (frozen before any output of `pres52.py`)
F3 showed the old criterion fails both ways: it failed the post-processing operation itself in 7/32 scenes
(background-contrast check penalises legitimate blur; DINO box includes background; mask errors) and passed 4/5
visible subject changes. G1 replaces it and validates the replacement before it is used.
- Regions: subject interior (subject eroded 8 px), boundary band (±8 px), background beyond the band — reported
  separately.
- Metrics: interior DINO (CLS on the subject box with everything outside the interior set to a constant), interior
  high-frequency log-ratio (both directions), interior SSIM, interior and band mean |Δ|, and blur-matched background
  structure (DINO patch similarity to the target re-rendered at the candidate's own measured blur, so legitimate blur
  of any amount does not count against it).
- Validation on train-split scenes only (63 eligible; first 31 calibrate, last 32 check): should-pass cases (identity,
  post-processing blur 1.5/3/4.5, JPEG q85, VAE round trip), should-fail cases (subject interior softened r = 1, 2;
  subject replaced by the other seed's image; four background tiles replaced).
- Thresholds: 1st percentile of calibration should-pass cases per metric (and 99th for sharpening); then pass and
  detection rates on the check scenes, and agreement with F3's pre-recorded visual labels. F3 is re-scored as a
  secondary analysis; its primary result stands.
- Budget ≤ 0.2 GPU-h (ledger stage G1).
- **Budget amendment (after the first session stopped at the 0.2 GPU-h cap at 43/63 scenes, before any threshold or
  summary was computed):** each scene costs ≈ 17 s, so the full validation needs ≈ 0.3 GPU-h; cap raised to 0.4.
  Nothing else changes; the run resumes from the saved cases.

## G1. Results (A30, Nov 29; 0.32 GPU-h in two sessions; written after the run): `outputs/steer51/d/pres/pres.json`

Thresholds (1st / 99th percentile of the 31 calibration scenes' should-pass cases): interior DINO ≥ 0.890; interior
high-frequency log-ratio in [−0.065, +0.170]; interior SSIM ≥ 0.686; background structure ≥ 0.843.

### Validation on the 32 check scenes
| case | should | subject OK | background OK | interior \|Δ\| | band \|Δ\| |
|---|---|---|---|---|---|
| N1 identity | pass | 1.00 | 1.00 | 0.0 | 0.0 |
| N2 post-processing blur 1.5 / 3 / 4.5 | pass | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 0.97 | 0.0 | 2.1 / 4.2 / 5.4 |
| N3 JPEG q85 | pass | 0.97 | 1.00 | 3.8 | 6.2 |
| N4 VAE round trip (reference / blurred) | pass | 0.97 / 0.88 | 0.97 / 1.00 | 5.4 / 5.8 | 5.3 / 8.0 |
| P1 subject interior softened r = 1 / 2 | fail subject | **0.00 / 0.00** | 1.00 | 5.4 / 9.3 | 0 |
| P2 subject replaced (other seed) | fail subject | **0.00** | 1.00 | 84 | 40 |
| P3 four background tiles replaced | fail background | 1.00 | **0.71** | 0 | 4.2 |

The repaired evaluation separates every tested subject alteration from legitimate blur, JPEG and the VAE round trip.
Its weaker points: 12% false failures on an extra VAE encode–decode round trip of a blurred image (a control for
decoder-type change, not an unavoidable floor: generated images are decoded once, not round-tripped), and 71% sensitivity to a modest background change (4 tiles ≈ 6% of the image).

### F3 re-scored (secondary analysis; F3's primary result stands)
| | old criterion | repaired criterion | of which: subject fails / background fails |
|---|---|---|---|
| post-processing baseline | 25/32 | **32/32** (Wilson 89–100%) | 0 / 0 |
| guided g3 | 20/32 | **15/32 (47%; Wilson 31–64%)** | 13 / 4 (26/32 on target) |

Why guided outputs fail the subject check: interior high-frequency energy **increases** beyond the calibrated range in
11/32 (median log-ratio +0.13 vs +0.03–0.04 for the VAE round trip), DINO in 5, SSIM in 2; none fails for softening.
*(Wording revised after mentor review.)* Subject-detail statistics changed: fine-detail energy rose. That is
consistent with re-synthesised texture, but also with sharpening, artifacts or content change; the metric alone does
not tell them apart. The F3 visual notes described f09, f21, f26 and f36 as "softened"; the measurement points the
other way, and both observations are kept as recorded. The interior pixel change (median 9.4) is above the VAE
round-trip control (5.4–5.8).

Agreement with the pre-recorded visual labels: of 5 visual V1 cases, 3 fail the repaired subject check (f09, f10,
f26; f21 and f36 pass); of 24 visual V0 cases, 10 fail it. The disagreement is not resolved: the review used 300 px
sheets and subject crops, and the measured texture changes may be real but hard to see. Neither source is ground
truth for the other.

### Consequences
- The repaired criterion is used for G2 onward (thresholds frozen above).
- F3's primary claim stands under its pre-registered criterion. Under the repaired criterion the guided success rate is
  15/32 (31–64%): feasibility still holds on the lower bound's 0.30 threshold only marginally. A change in subject-detail
  statistics (interior high-frequency gain) is the leading *measured* failure; it is not an established explanation
  for every unsuccessful image, and higher fine-detail energy alone does not prove texture was re-synthesised. G2 tests whether
  anchoring the subject addresses it.

## G2. Source anchoring vs output restoration (plan frozen Nov 29, 2026, before any output of `anchor52.py`)
Question (narrow): **does preserving the subject during sampling work better than restoring it afterward?**

- **Data (development, reused):** the 21 eligible select + test scenes (s01–s10, x01–x05, x07–x12), already used in
  F2. They are development data, not confirmation. F3's 32 scenes are not used. One configuration is frozen from G2
  before any fresh-scene confirmation.
- **Reference and masks:** the stored unsteered final image y and stored regions; al = feathered subject (σ 3), the
  target's own mask. Target = target_of(y, al) (3 px background blur), as in F2/F3.
- **Guidance (all guided arms):** the F3 configuration unchanged (TFG update, g3, window 34–44, 5 iterations).
- **Arms**
  | arm | definition |
  |---|---|
  | A0 none | guided sample, no anchoring; must reproduce F2's stored g3 output (mean \|Δ\| ≤ 0.5 per scene, else stop) |
  | A1 latent anchoring | after the DDIM update at every step k = 34–49: z ← λm·z_ref + (1 − λm)·z, λ = 1; z_ref = the unsteered trajectory's latent at the same timestep; m = al mean-pooled 8×8 to 64×64 (no dilation). Steps < 34 are unguided, so anchoring there is a no-op and is not applied |
  | A2 output restoration | paired with A0: round(al·y + (1 − al)·A0) on A0's exact image, same mask; blur re-measured |
  | A3 post-processing | the target itself |
  | C VAE control | VAE round trip of A3, scored with every metric (a control for decoder-type change; not an unavoidable floor); not an arm |
- **Checks before scoring (smoke, train scene t01a only):** the recording run reproduces the stored reference;
  λ = 1 with no guidance reproduces the unsteered image (anchoring to itself is a no-op); λ = 0 with g3 equals
  target51's sampler bitwise. In the main run every scene's A0 is compared with F2's stored output.
- **Scoring:** G1's repaired criterion with its frozen thresholds; subject interior, boundary band and background
  reported separately for every arm and the VAE control. Interior metrics will pass for A2 and A3 by construction
  (interior copied from y) and very likely for A1 (interior latents anchored to the end); the comparison between A1
  and A2 is therefore decided by blur attainment, the band and the background.
- **Primary:** per arm, "3 px reached (|r − 3| ≤ 1.33) **and** subject preserved **and** background preserved" over all
  21 scenes (unmeasurable = failure), Wilson 95% CI. Paired McNemar (exact) for A1–A0, A1–A2, A1–A3, A2–A3;
  "better" requires p < 0.05, otherwise "no demonstrated difference" (n = 21; not an equivalence claim).
- **Boundary flag:** band MAE above the same scene's VAE control.
- **Secondary, matched delivered blur:** a scene counts as matched for a pair of arms when both r are measurable and
  differ by ≤ 0.5 px; paired median differences of every region metric on matched scenes (scene bootstrap CI);
  unmatched scenes listed with both r, never dropped silently.
- **Visual review (blinded, fixed resolution):** one sheet per scene — the reference and the four arms in a seeded
  random order (letters A–D, key stored separately), full images at 512 px and the subject crop at 1:1. Labels V0 none,
  V1 subject change, V2 background/scene change, V3 artifact (including seams), recorded before any metric or the key
  is read. The reviewer is the assistant; the sheets are kept for a human review. The metric is not the sole judge.
- **Decision rule** (each row evaluated; not exclusive):
  | result | operational test | interpretation |
  |---|---|---|
  | R1 | A1 better than A0 (McNemar p < 0.05) and A1 on-target ≥ A0 on-target − 1 | useful internal preservation mechanism |
  | R2 | A1 not better than A2 | no demonstrated benefit from anchoring during sampling |
  | R3 | A1 and A2 subject OK ≥ 90%, but background OK < 90% or boundary flag ≥ 25% in either | preservation remains unresolved |
  | R4 | A3 success ≥ every guided arm's | no practical advantage established for guidance on this task |
- **Not done:** attention injection (PnP), anchoring-strength or guidance-strength tuning.
- **Budget:** ≤ 0.5 GPU-h (ledger stage G2). Code: `anchor52.py` (GPU), `g2_report.py` (CPU, frozen with this plan).

### G2 amendment (Nov 29, after the smoke check failed; before any G2 scene was generated)
The smoke check "λ = 0 with g3 equals target51's sampler bitwise" failed (max |Δ| 57). Diagnostic `det52.py` (train
scene t01a): **target51's own g3 sampler run twice differs by mean 0.19, max 49 grey levels, 14% of pixels**; λ = 0 vs
target51 differs by the same amount (0.19 / 47 / 14%); `torch.use_deterministic_algorithms` does not remove it (the
VAE decoder's memory-efficient attention backward has no deterministic implementation). The G2 code is therefore
equivalent to target51's; **guided sampling (F2, F3 and G2) is not bitwise reproducible run to run**, which was not
known before. Unguided sampling is (the reference checks are 0.0).
Changes: (1) the λ = 0 smoke check becomes mean |Δ| ≤ 0.5, the tolerance of the other reproduction checks; (2) control
C_f2 — F2's stored g3 output, scored like the arms; A0 vs C_f2 outcome flips measure run-to-run noise alone and are
reported next to every arm comparison. Nothing else changes.

### G2 amendment 2 (Nov 29, 21:37 stop at scene 15/21; only reproduction-check values were read, no metric)
The run stopped on x05 under the rule "A0 vs F2's stored g3 output, mean |Δ| ≤ 0.5". Check values on the 15 scenes
run: references reproduce exactly (0.0 in all); A0 vs F2 mean |Δ| 0.09–0.41 in 14 scenes and **0.71 on x05** (max
pixel |Δ| 22–215). This is the run-to-run non-determinism of guided sampling (amendment 1), which varies by scene more
than the single smoke scene suggested; 0.5 was set from that one scene. Change: the reference check stays a stop rule
(unguided sampling is deterministic); A0 vs F2 becomes a reported diagnostic, with its effect on outcomes measured by
the C_f2 control. Scenes s01–x04 are kept; x05 (saved without scores) is regenerated on resume. Nothing else changes.

## G2. Results (A30, Nov 29, 21:26–22:03 in two sessions; 0.28 GPU-h; written after the run): `outputs/steer51/d/anchor/`

Checks: smoke passed (reference 0.0; self-anchoring 0.0; λ = 0 vs target51 mean 0.21, within the run-to-run noise).
Every reference reproduced exactly. Noise control: A0 (fresh run) vs C_f2 (F2's stored run) — **0/21 outcome flips**,
median |Δr| 0.003 px, so GPU non-determinism does not move any result below.

### Primary: 3 px reached and subject and background preserved (21 development scenes; Wilson 95%)
| arm | success | on target | subject OK | background OK | boundary flag | median r |
|---|---|---|---|---|---|---|
| A0 guided, no anchoring | 10/21 (28–68%) | 15 | 12 | 17 | 8 | 2.58 |
| A1 latent anchoring (λ = 1, steps 34–49) | **3/21 (5–35%)** | 15 | **8** | 17 | 1 | 2.36 |
| A2 guided + subject restored afterwards | 15/21 (50–86%) | 15 | 21 | 19 | 0 | 2.58 |
| A3 post-processing | **21/21 (85–100%)** | 21 | 21 | 21 | 0 | 3.04 |
| C VAE round trip of A3 (control) | 19/21 | 20 | 20 | 21 | 0 | 3.11 |
| C_f2 F2's stored guided output (noise control) | 10/21 | 15 | 13 | 17 | 9 | 2.58 |

Paired (exact McNemar; discordant counts): A1 vs A0 0–7 (p 0.016, **A1 worse**); A1 vs A2 0–12 (p 0.0005); A1 vs A3 0–18;
A2 vs A3 0–6 (p 0.031).

**Decision rule:** R1 (useful internal mechanism) **no**; R2 (no demonstrated benefit of anchoring during sampling over
restoring afterwards) **yes**; R3 (subject fixed but background/boundary still changes) no; R4 (post-processing remains
best) **yes**.

### Why latent anchoring fails the criterion (region metrics, medians)
| | interior DINO | interior HF log-ratio | interior SSIM | interior \|Δ\| | band \|Δ\| | background structure |
|---|---|---|---|---|---|---|
| A0 none | 0.956 | **+0.104** | 0.883 | 7.6 | 9.3 | 0.888 |
| A1 latent | 0.995 | **−0.120** | 0.981 | 3.6 | 5.2 | 0.890 |
| A2 restore | 1.000 | 0.000 | 1.000 | 0.0 | 3.6 | 0.895 |
| A3 post | 1.000 | 0.000 | 1.000 | 0.0 | 4.5 | 1.000 |
| C VAE | 0.974 | +0.022 | 0.895 | 6.3 | 9.3 | 0.944 |
- A1 keeps the subject closer to the reference than any other generated image: DINO, SSIM and pixel change are better
  than the VAE round-trip control. It fails the subject check through the **softening** side of the high-frequency
  test (below −0.065 in 13/21 scenes). The size is about half of G1's 1 px interior-softening case (−0.215). A likely explanation
  (not tested): the anchored subject latents are decoded next to blurred background latents, and the decoder carries
  that softness into the subject's outer interior. Anchoring removes A0's detail gain but overshoots into mild
  measured softening.
- A1 also reduces the boundary change (band |Δ| 9.3 → 5.2; boundary flag 8 → 1), and does not change delivered blur
  materially (on target 15 = 15; median r 2.36 vs 2.58).
- Matched delivered blur (|Δr| ≤ 0.5 px; secondary): A1–A0 and A1–A2 matched on 18/21 (unmatched: s06 2.31 vs 2.83;
  s08 and x02 unmeasurable in both). On matched scenes A1 vs A2: interior HF −0.12 [−0.19, −0.03], interior |Δ| +3.3
  [+1.6, +5.5], band |Δ| +2.3 [+1.2, +3.8]; background structure no difference. A2–A3 matched on only 10/21: the
  guided arms deliver less blur than post-processing (unmatched list in `g2_report.json`).

### Blinded visual review (512 px + 1:1 subject crops; labels committed before unblinding, `visual.json`)
| arm | V0 none | V1 subject change | V2 scene change | V3 artifact |
|---|---|---|---|---|
| A0 none | 10 | 10 | 2 | 1 |
| A1 latent | 20 | 0 | 1 | 0 |
| A2 restore | 20 | 1 | 1 | 0 |
| A3 post | 19 | 2 | 0 | 0 |
- **Visual and metric disagree on A1:** 17 A1 images judged unchanged fail the metric (the softening is not visible
  at this resolution). Visually, anchoring and restoration both remove A0's subject changes (10 → 0 / 1).
- The reviewer's false-alarm rate is visible in A3, whose subject interior is identical to the reference by
  construction: 2/21 V1 (s02, x07). A2's V1 (s06) is on pumpkins outside the subject mask.

### Interpretation (scoped: SD 1.5, F3 guidance, λ = 1 anchoring at steps 34–49, these 21 reused scenes)
- **No demonstrated advantage for this anchoring configuration** (λ = 1, steps 34–49, g3; wording per mentor review).
  It does not show that internal control is unnecessary in general. Latent anchoring did not do better than
  restoring the subject afterwards: under the frozen criterion restoration wins 12–0; on the metrics both keep the subject far
  better than no anchoring, restoration exactly, anchoring with mild measured softening.
- Anchoring's real advantages are smaller boundary change than unanchored guidance and no visible subject change;
  restoration has those too (band |Δ| 3.6, the lowest of the generated arms).
- **Post-processing remains best** for this masked-blur task (21/21; even after a VAE round trip 19/21). That is a
  strong baseline for this task only; it does not establish optical correctness at complex boundaries or on glass. The guided arms' remaining gap is
  delivered blur: only 15/21 reach 3 px, with median 2.4–2.6 px. Restoration cannot fix that.
- Not tested: λ < 1 or a shorter anchoring window (which might trade the softening against texture gain), anchoring
  with a dilated or eroded latent mask, attention injection. Any of these would be a new frozen run; these 21 scenes
  are development data and a chosen configuration would still need fresh-scene confirmation.

## G2b. Strength grid, controls and selection (plan frozen Nov 30, 2026, before any output of `anchor53.py`)
A mentor review written before G2 ran asked for items G2 did not include. **Disclosure:** this plan is frozen after
G2's results (single strength g3) were seen. Items G2 already met: exact scene list; restoration from the unsteered
state after the same step; anchoring through the final step; frozen masks with one segmentation for both
restorations; guidance-off reproduction of the reference (21/21 exact); unchanged thresholds.

- **Scenes:** the same 21 reused development scenes: s01–s10, x01–x05, x07–x12. Fresh scenes are reserved for
  confirmation.
- **Grid:** guidance strength η ∈ {0.009, 0.018, 0.036} (g3, 2×, 4×) for both sampling arms (A0 none, A1 latent
  anchoring with G2's settings). A2 restores each A0 output. A3 post-processing has no strength. η = 0.009 reuses G2's
  runs (independent reruns flipped 0/21 outcomes in G2). The grid extends upward because every guided arm
  undershot 3 px at g3.
- **Implementation controls** (train scenes t01a, t01b, t02a; stop if any fails):
  1. guidance off and anchoring off reproduces the stored reference;
  2. an unsteered run anchored to its own trajectory changes nothing;
  3. full-image anchoring (m = 1) with g3 guidance reproduces the unsteered trajectory (max |Δz| ≤ 1e-3 over steps
     34–49) and final image (mean |Δ| ≤ 0.5), in the same process.
- **Primary, practical control:** for each method, select one η on these development scenes. Rule: most successes;
  ties go to the smaller median |r − 3|, then the smaller η. Freeze the selection, then evaluate target attainment and
  preservation **on fresh scenes** (round G3, frozen separately after G2b, with a new prompt set). The G2b numbers are
  development numbers.
- **Secondary, matched-blur diagnosis:** per scene, the closest pair of configurations within 0.5 px (A1 vs A0, and
  A1 vs A2). Subject-OK McNemar test and paired region differences on matched scenes; unmatched and unmeasurable
  scenes are listed.
  - Q1 (anchoring improves on unanchored guidance at comparable blur): A1 wins subject-OK with p < 0.05.
  - Q2 (advantage over restoration without worse boundary or background): A1 wins subject-OK with p < 0.05, the
    band-MAE difference CI is ≤ 0, and the background-structure difference CI is ≥ −0.01. Otherwise the reading is
    "no demonstrated advantage for this anchoring configuration".
- **Reference-assisted** (diagnostic, labelled): each scene's η closest to 3 px. This is not a practical controller.
- **Disputed subject changes** (after the run, CPU): every case where the visual label and the subject metric disagree
  (G2's A1 and A2 at g3, plus the selected configurations) is shown as blinded full-resolution crops of the subject
  interior at 2× nearest-neighbour zoom: the reference beside the candidate, alongside a decoy (the same scene's other
  arm), in random order. Each is labelled same / softer / sharper / different before unblinding. Thresholds are not
  changed.
- **Budget:** ≤ 0.6 GPU-h (ledger stage G2b), covering trajectory collection, controls, generation and scoring
  (estimate ≈ 0.45). Incomplete configurations are recorded.
- Plug-and-Play attention injection stays deferred until a remaining failure it could plausibly address is
  identified.

## G2b. Results (A30, Nov 30, 07:51–08:15; 0.40 GPU-h; written after the run): `outputs/steer51/d/anchor/grid.json`, `g2b_report.json`

**Implementation controls (t01a, t01b, t02a): all exactly 0.0.** Guidance off and anchoring off reproduces the reference;
an unsteered run anchored to itself is unchanged; full-image anchoring with g3 guidance reproduces the unsteered
trajectory (max |Δz| 0) and final image.

| configuration | success /21 | on target | subject OK | background OK | boundary flag | median r |
|---|---|---|---|---|---|---|
| A0 none η 0.009 / 0.018 / 0.036 | 10 / 9 / 7 | 15 / 17 / 17 | 12 / 11 / 10 | 17 / 17 / 16 | 8 / 13 / 16 | 2.58 / 2.76 / 2.81 |
| A1 latent η 0.009 / 0.018 / 0.036 | 3 / 2 / 3 | 15 / 15 / 17 | 8 / 7 / 6 | 17 / 16 / 16 | 1 / 2 / 2 | 2.36 / 2.68 / 2.74 |
| A2 restore η 0.009 / 0.018 / 0.036 | 15 / **16** / 15 | 15 / 17 / 17 | 21 / 21 / 21 | 19 / 18 / 17 | 0 / 0 / 0 | 2.58 / 2.76 / 2.81 |
| A3 post-processing | **21** | 21 | 21 | 21 | 0 | 3.04 |

- **Selected for fresh confirmation** (frozen rule, development data): A0 η 0.009, A1 η 0.036 (tie on 3 successes broken
  by |r − 3|), A2 η 0.018.
- More guidance raises delivered blur slightly (median 2.58 → 2.81 px; on target 15 → 17) but costs subject and
  boundary preservation without anchoring (boundary flag 8 → 16).
- **Matched blur (secondary; 19 matched scenes, s08 and x02 unmeasurable everywhere):**
  - Q1, anchoring vs unanchored guidance at comparable blur: subject OK 3 vs 7 discordant (p 0.34). **No.**
  - Q2, anchoring vs restoration: 0 vs 14 (p 0.0001). **No: no demonstrated advantage for this anchoring
    configuration.**
- **Reference-assisted** (per scene, the η closest to 3 px; not a practical controller): A0 8, A1 3, A2 15 of 21.

### Disputed subject changes (G2 at g3; blinded 2× crops, labels committed before unblinding: `disputed/labels.txt`)
13 scenes where A1 looked unchanged but failed the subject metric, each shown next to the reference with A2 (subject
interior pixel-identical to the reference) as the decoy:
- A1 called softer and the decoy the same: 2 (s02, s04; metric −0.43, −0.22).
- Both called softer: 3 (x03, x05, x08). Both the same: 7. Decoy alone called softer: 1 (x10).
- **Limitation:** the crop windows extended beyond the eroded interior into blurred surroundings, so the decoy was
  called softer in 5/13 despite an identical interior. The check confirms visible softening only where the metric is
  strongest; elsewhere the measured softening is not distinguishable by eye at 2×. Thresholds unchanged.

### Reading
Latent anchoring at λ = 1 (steps 34–49) does not improve subject preservation over unanchored guidance at
comparable blur, and output restoration is better at every strength tested. A learned or explicit internal
mechanism has not shown an advantage on this masked-blur task. Repeating this anchoring unchanged is not
recommended. Fresh-scene confirmation of the selected configurations is optional; the comparison it would confirm
(restoration ≥ anchoring) is already one-sided on development data.

