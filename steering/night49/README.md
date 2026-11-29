# Night 49: does the learned blur direction cause blur, and does targeting the background and the steps help?

Frozen before any output of this program existed (Nov 27, 2026). Dev data only; **the 12 held-out prompts are not
generated.** No refocusing, no glass training. Driver: `night49.py`, run by `night49.sh` on DSMLP pods. A cron job
on the login node (`relaunch49.sh`) relaunches the pod after the 6-hour pod limit, so the run does not depend on a
laptop. Outputs:
- Stage 1: `outputs/pareto48L/`;
- Stages 2–4 and the ledger: `outputs/night49/`.

**GPU budget.** At most **8.0 GPU-hours** of pod run time, excluding queue time. The driver keeps a ledger and checks
it before every unit of work. Stage caps:

| stage | cap (GPU h) |
|---|---|
| 1 | 3.0 |
| 2 | 1.0 |
| 3 | 1.5 |
| 4 | 2.0 |

**GPU type.** **GTX 1080 Ti (11 GB)** (amended Nov 28, 07:05, before any output).
- The earlier A30-only rule (Nov 27, 21:30) left the pod pending for about 9.5 h.
- DSMLP's admission check gives every DSC180A_FA26_001 GPU pod `gpu-class=small` (verified with server-side dry runs), and the
  only small-class A30, n57, has been disabled since the workspace-mount failures reported on Nov 26.
- The 1080 Ti is the only small-class GPU currently schedulable.
- Budget caps and stop rules are unchanged. The slower GPU means fewer configurations fit under each cap; unfinished work is
  reported as not run, never extrapolated.

Each session's GPU and record count are logged (`gpu_sessions.jsonl`).

**Stop rules.**
- A failed check stops the stages that depend on it.
- Budget left over is not spent for its own sake.
- When the driver finishes it writes `DONE`, the pod exits, and the cron job removes itself.

## Stage 1: finish and assess the layer sweep

- **What runs:** `pareto48` "Full layer sweep" with its Nov 27 amendments: learned/random pairs, layer-major attn,
  late, mid. Missing configurations are resumed, never rerun. The frozen gate and verdict are kept unchanged.
- **Scoring:** `analyze48b.py`. On target ∧ preserved is the clearly labelled target-based analysis; |r − 3| on the
  same measurable scenes; coverage shown.
- **Figure, also showing:**
  - the pilot's BokehDiff point;
  - post-hoc blur, labelled as a **constructed control** (it is the scene-change reference itself).
- **Layers carried into Stage 2, frozen rule:** rank the layers that have ≥ 6 learned configurations by
  1. best on target ∧ preserved;
  2. then best response ∧ preserved;
  3. then lowest median |r − 3| among configurations with ≥ 5 measurable scenes.

  Take the top two. If fewer than two layers are covered, fill with `mid` (pilot coverage).

## Stage 2: does the learned direction cause blur? (component ablation)

**Data:** 12 CamEdit **val** pairs. Distinct scenes; the first 12 val ids in sha1 order. The directions were trained
on the train split, and val was used only for RFM early stopping. These pairs are diagnostic dev data.

**Setup:**
- **Noise level:** the 50-step schedule index k_c whose σ is closest to 0.344 (the collection level). Both σ values
  are reported.
- **Model call:** empty prompt, a single conditional call, as in collection.
- **Noise:** the sharp latent is noised with the pair's seeded ε (`scene_seed`).

**Edit at k_c, built with the sampler's arithmetic** (`SD.sample`):
- x0 = x0c + s·(x0h − x0c) [activation] + γ·(W_class − W_full)(z/√ᾱ, σ) [noise alignment];
- s = 4m and γ = γ0·m with the pilot's γ0;
- the hook is h + w‖h‖ d̂ with w = 0.7·sign.

**Conditions, predefined:**
- m ∈ {0.5, 1}, sign ∈ {+, −} (the negative sign flips both d̂ and γ).
- Components:
  - `act` (activation only);
  - `na` (noise alignment only; layer-independent, computed once);
  - `full`;
  - `rand_act`: seeded random d̂ of the same size, no noise alignment;
  - `rand_full`: random d̂ **with the same noise-alignment term as `full`**.
- Plus the zero edit.

**Measured:**
- **Immediate:** decoded x0 at k_c.
- **Final after continuing DDIM to step 49:** `final_one` (edit at k_c only) and `final_all` (edit at k_c…49, the
  persistence variant).
- **Regions per pair, from the CamEdit pair itself:**
  - *blur region:* local DoG(1→3) energy of the blurred source ≤ 0.6 × the sharp source, smoothed over 31 px;
  - *focus region:* ratio ≥ 0.9.
- **Blur:** disk-fit added radius (round 40 TileStack) on texture tiles in the blur region of the unedited reference
  (immediate: unedited x0; final: unedited continuation); DoG ratio in the blur region.
- **Preservation:**
  - DINOv2 patch change 1 − cos against the same reference;
  - low-pass ΔE;
  - log DoG ratio in the focus region.

**Checks (all must pass, or Stage 2 is invalid and Stage 4 is skipped):**
1. The zero edit reproduces its matched baseline bit-for-bit (immediate and both finals).
2. All outputs and measurements are finite where defined.
3. Intended blur controls are detected on the immediate references: known disk blur r = 1 recovered within ±0.5 px,
   and r = 3 within ±1.0 px, in ≥ 9 of the measurable pairs (≥ 10 measurable).
4. The real CamEdit blurred counterpart, noised with the same ε, reads ≥ 0.5 px added radius in ≥ 8/12 pairs.

**Question and rule** (per layer, m, sign +, component c ∈ {act, full}; at the immediate and `final_all` levels):
- **Blur:** ≥ 8/12 measurable and median added radius ≥ 0.25 px.
- **Beyond random:** the paired radius exceeds the matched random control (act vs rand_act, full vs rand_full) in
  ≥ 10 of the pairs measurable for both (exact sign test p < 0.05 at n = 12).
- **Preserved:** median DINOv2 change ≤ 0.05 and median ΔE ≤ 4.
- **A credible learned blur response** = blur ∧ beyond random ∧ preserved for `act` or `full` at some layer and m, at
  the immediate or `final_all` level.
- The negative sign and `na` alone are reported, not decided.

## Stage 3: transfer across noise levels (diagnostic; retraining only on evidence)

**Noise levels:** schedule indices k ∈ {8, 25, 38, k_c, 48}. Same two layers; existing directions.

**Reported:**
- AUC and paired accuracy of the raw projection h·d̂ on the val + test scenes (scene split), from a fresh collection
  of all 321 pairs at each k (seeded ε, empty prompt);
- mean ‖h‖, the hook's added norm (w‖h‖), and ‖s(x0h − x0c)‖ / ‖x0c‖;
- the Stage-2 immediate test (m = 1, sign +, act vs rand_act) repeated at each k;
- split-half stability at the collection level: DualRFM retrained on even- and odd-sha1 train scenes (the pilot's
  stored activations, same hyperparameters), with cosines between the halves and with the original, and test AUC.

**Noise-level mismatch, frozen rule, per layer:** either
- AUC ≥ 0.95 at k_c but ≤ 0.75 at some other k; or
- median paired (act − rand_act) radius > 0.25 px at k_c but ≤ 0.05 px at some other k.

**Only on a mismatch:** train band directions at k ∈ {8, 25, 38} (train split) and report their AUC, their cosine
with the original, and the immediate test with each band direction. This is a new variant with the original as
baseline; Stage 4 still uses the original directions (one factor at a time). High AUC is never read as effective
steering.

## Stage 4: masked steering and step-count pilot (only if Stage 2 finds a credible response)

**Setup:**
- **Layer:** the one with the credible response. If more than one has it, the better Stage-1 rank.
- **Screening prompts:** 4 dev prompts (d01, d03, d04, d05).
- **Noise alignment:** disabled (γ = 0) in every arm. A masked activation hook does not make an unmasked
  noise-alignment update spatially selective.

**Factors:**

| factor | conditions |
|---|---|
| spatial | original edit; background-masked edit |
| timing | last 5, 10, 20 steps |
| direction | learned; matched random |
| strength | m ∈ {1, 2} (s = 4m, w = 0.7) |

**Masked edit:**
- The hook adds (w‖h‖ d̂) ⊙ M with **no renormalisation**.
- M is the frozen reference background mask (`regions/dev`), area-averaged to the layer's spatial grid (soft).
- The ratio ‖edit ⊙ M‖ / ‖edit‖ is logged.
- This is **reference-assisted steering**: it needs one unsteered render per prompt for the mask; that cost is
  reported.

**Advance to all 10 eligible dev prompts only if** both hold:
- a configuration is on target ∧ preserved in ≥ 3/4 screening cases;
- the learned direction beats its random control on paired |r − 3| in ≥ 3/4 cases (unmeasurable = worst; both
  unmeasurable = tie, not better).

**Selection, frozen before the expansion:** most on target ∧ preserved, then lowest median |r − 3|, then lowest
median scene change. The selection is written before the 10-prompt run, which includes its random control.

**Provisional dev success:** on target ∧ preserved in ≥ 7/10, with measurement failures counted explicitly. This is
not held-out confirmation.

## Stage 5: TFG target repair (diagnosis only tonight)

Not run on GPU tonight. Three reasons:
- **Target mismatch:** the guider requested an *absolute* predictor reading of 3 (`tfg48.BlurGuider`), while the task
  is 3 px *added* relative to the unsteered image.
- **No validated label:** the repair the review proposes is a reference-conditioned, σ-conditioned added-blur
  predictor trained on model-predicted clean images of separate scenes. It needs a validated label for "added blur
  on an intermediate estimate". A known blur added to an intermediate image defines an incremental transformation
  only, not that image's absolute or final blur.
- **Not testable unattended:** building and validating that predictor safely without supervision is beyond tonight.

The report states the objective options (absolute vs added) and the validation tests a predictor must pass, per the
review's stop rule: stop with a diagnosis rather than train a misleading predictor.

## Stage 5 diagnosis: TFG's target is an absolute reading, the task is added blur

No GPU was used. The evidence is round 48's code and audit (`steering/pareto48/README.md`, "C. TFG").

**What the guider optimises.**
- `tfg48.BlurGuider.get_guidance`:
  - log p(x̂0) = −(P̄(decode(x̂0)) − T)², with T = `T_BLUR` = 3.0;
  - P̄ is the predictor's mean reading over the background mask.
- P was trained to read the **absolute** disk radius of a clean image's background.
- The evaluator scores **added** radius: the steered final against the unsteered final of the same seed (disk fit on
  the reference's tiles).

**Why that mismatch matters.**
1. **The guider stops at the wrong point.**
   - If the unsteered image's background already reads b₀ (absolute), the guider is satisfied at about 3 − b₀ px of
     added blur, not 3. It pushes toward sharpening if b₀ > 3.
   - The undershoot grows with how blurry the prompt's background already is.
   - The guider never sees the reference, so it cannot correct for this.
2. **It reads blur on an intermediate estimate, which isn't the final image.**
   - The x̂0 that TFG decodes is a posterior-mean estimate. Its softness depends on σ and mostly disappears by the
     final step.
   - The audit measured P's slope on known disk blur at 0.92 on clean references but 0.58 on in-trajectory x̂0, while
     the disk fit stays at 1.01.
   - An absolute reading of x̂0ₜ therefore mixes three things: the scene's own blur, the estimate's σ-dependent
     softness, and the edit.
3. **The audit's numbers are consistent with both effects.**
   - P gained 2.3–2.4 px. The independent disk fit gained 1.1–1.8 px on the finals, measurable in only 5–7 of 10
     cases.
   - Gradients are correct (finite-difference error 0.18%), so TFG optimised this objective faithfully.
   - Effect 1 (b₀ > 0) is a mechanism, not a measurement. Per-prompt b₀ was not logged and is the first number to
     record.

**Objective options.**

| option | objective | needs | open problem |
|---|---|---|---|
| A. per-prompt absolute target | −(P̄(x̂0ₜ) − (b₀ + 3))², b₀ = P̄ of the unsteered final | one reference render per prompt (reference-assisted, as in Stage 4) | still reads σ-dependent softness (slope 0.58) |
| B. difference of readings | −(P̄(x̂0ₜ) − P̄(x̂0ₜ^ref) − 3)², reference trajectory at the same step and seed | reference trajectory in lockstep (≈ 2× cost) | the shared softness cancels only to first order; slope < 1 still under-reads the edit |
| C. added-blur predictor | −(Q(x̂0ₜ, x̂0ₜ^ref, σₜ) − 3)², Q trained to predict the **final** added radius | a validated label (below) | building and validating Q |

**Label problem (why C was not built tonight).** "Added blur on an intermediate estimate" has no direct ground truth.
Blurring x̂0ₜ with a known disk defines an increment applied to that image. It says nothing about the final image's
blur after the remaining denoising steps. A usable label is the **final** added radius, measured by the disk fit on
completed steered and unsteered trajectories, paired with every intermediate x̂0ₜ along them. That requires
generating labelled trajectories. It cannot be done safely unattended.

**Tests a predictor must pass before any guided run.** These follow the review's stop rule: if a test fails, stop and
report rather than guide.
1. **Final-image validity:** on held-out final images, Q(ref ⊛ disk r, ref) recovers r with slope 0.9–1.1 and
   Spearman ≥ 0.95, matching the disk fit.
2. **Intermediate calibration:** in each guided σ bin, Q(x̂0ₜ, x̂0ₜ^ref, σ) predicts the eventual final added radius
   with slope 0.8–1.2 on held-out trajectories. This is the test P failed (0.58).
3. **Nuisance invariance:**
   - Halving the contrast, a median filter, and content change at matched DINOv2 distance each read below the
     response of r = 1 px. These are the same gates P passed on clean images.
4. **Exploitation check:**
   - Gradient ascent on Q alone, applied to a frozen image, must raise the disk-fit radius by at least half of Q's
     gain (the audit's E1).
   - An independently trained second predictor must read at least half of Q's gain (E3).
5. **Separation:** training scenes and prompts are disjoint from all dev and confirmation prompts. The 12 held-out
   prompts stay ungenerated.

## Follow-up: Stage 2 coverage check (frozen Nov 28, 12:30, before it ran)

**Why.** Stage 2 hit its 1.0 GPU-hour cap after 10 of the 12 planned pairs. Only 8 of those 10 were blur-measurable,
and check 3 needs ≥ 10 measurable. So the frozen decision was never made, and Stage 4 stays skipped.

**What runs** (`elig49.py`): in the same pod job after the driver writes DONE, on the same ledger (8-hour total; it
does not run if the budget is spent). Baseline only, with no steering edit:
- for every CamEdit val pair (49) in sha1 order, the unedited immediate reference at k_c and its continuation;
- blur-region tiles;
- known disk blur r = 1 and r = 3;
- the real CamEdit blurred counterpart.

Pairs 1–10 must reproduce Stage 2's logged controls (determinism check).

**Rule, fixed now:**
- **If planned pairs 11 and 12 are both measurable with controls in range,** completing them can resolve the original
  test (10 measurable). Running them is a separate GPU request, not part of tonight's budget, and goes to the user
  first.
- **Otherwise the original 12-pair test cannot pass check 3,** and any further test is an explicitly amended one:
  - **Eligibility:** baseline-measurable with controls in range, from `elig.json` only.
  - **Selection:** the first 12 eligible val pairs in sha1 order.
  - Fixed before any intervention is run on newly selected pairs. Pairs are never swapped after outcomes are seen.
  - Disclosure: the descriptive rows of pairs 1–10 have already been seen (`ablate49.py`).

## Outcome labels used in the report

- Learned direction works locally but fails during generation → investigate transfer or persistence.
- Masked steering improves target attainment and preservation → freeze for a later held-out test.
- No useful response → report the tested limitations and stop; no new models or datasets.

## Results (Nov 28, 2026)

**Run.**
- **Hardware:** one GTX 1080 Ti (n05), one pod session for the driver and one for the coverage check.
- **GPU time:** **5.62 h** of 8.0, excluding queue time.

| stage | used | cap |
|---|---|---|
| 1 | 3.43 h | 3.0 h |
| 2 | 1.02 h | 1.0 h |
| 3 | 0.97 h | 1.5 h |
| coverage check | 0.20 h | |

- **Stage 1 overran its cap by 0.43 h.** The budget is checked before each configuration starts, and the last one
  began at 2.83 h.
- **Release:** the pod was released at 13:00 and the cron entry removed itself at 13:10.
- **Smoke test:** passed.
- **Unsteered floor:** this GPU reproduces the pilot's references (scene change 0.008).

Files are in `results/`.

**Stage 1 (capped; attention layer only, 5 of 12 configurations; late and mid layers not run).**
- **Configurations run:** late steps at m = 0.5, 1 and 2; middle steps at m = 0.5 and 1.
- **On target ∧ preserved:** 0/10 in every learned configuration.
- **Measurability:** the learned direction was measurable in only 1–4 of 10 scenes.
- **Scene change:** it changed the scene far more than the matched random control (median 0.23–0.41 on all scenes,
  against 0.06–0.17).
- **Learned vs random:** 10 exact sign tests, unadjusted for multiple comparisons. None is significant, and every
  nonzero difference favours random.
- **Frozen gate:** fails for this layer.
- **Ranking:** no layer reached the 6 configurations needed, so Stage 2 used `mid` by rule.
- **Scope:** this is the attention layer at late and middle steps only. Early and all-step schedules and the other two
  layers were not tested.

**Stage 2 (capped after 10 of 12 pairs; frozen decision not made; Stage 4 therefore skipped).**
- **Checks that ran:**
  - zero edit bit-identical 20/20;
  - all outputs finite;
  - disk controls in range 8/8 measurable;
  - CamEdit blur ≥ 0.5 px in 8/10.
- **Why no decision:** only 8 of 10 pairs were measurable, and check 3 needs ≥ 10.
- **The driver's Stage 4 log line is inaccurate.** It says "Stage 2 invalid (checks failed)"; the accurate reason is
  "capped at 10 of 12 pairs".

**Descriptive ablation (`results/ablation49.md`): not a verdict.**
- **Noise alignment accounts for nearly all the measured response.** `full`, `na` and `rand_full` (random activation plus the same
  noise alignment) are nearly identical.
  - Immediate, m = 1, +: ≈ 1.05 px added radius (7/10 measurable) and DoG 0.90. DINOv2 change 0.085–0.092 exceeds the
    0.05 preservation limit.
  - `final_all`: 0.60 px (`na`) and 0.88 px (`full`), with DINOv2 change 0.051–0.057.
  - `final_one`: back to the 0.13 px floor, so a single-step edit does not persist.
  - Negative sign at `final_all`, m = 1: 0/10 measurable and DINOv2 change 0.29, so this term is not a symmetric blur
    axis.
- **The activation edit is small.**
  - Size: ‖term‖/‖x0c‖ of 0.042 at m = 1, against 0.19 for noise alignment.
  - Effect: 0.13 px, the measurement floor. Paired against random it wins 4–5 of 8 pairs and loses 1–3, with a median
    difference of 0.00–0.13 px.
  - Preservation is fine (DINOv2 change ≤ 0.016).
- **Measurability:** the activation edit leaves it unchanged (8/10). Noise alignment lowers it (7/10, and 0–5/10 at the
  negative sign).

**Stage 3 (mid layer; complete).**

| k | σ | AUC (val + test) | paired acc | mean ‖h‖ | x0 edit size (act, m = 1) | immediate act − rand_act (median, n both) |
|---|---|---|---|---|---|---|
| 8 | 5.63 | 0.870 | 0.960 | 712 | 0.191 | unmeasurable (0) |
| 25 | 1.52 | 0.996 | 1.000 | 877 | 0.185 | 0.68 px (6) |
| 38 | 0.62 | 0.999 | 1.000 | 973 | 0.082 | 0.13 px (9) |
| **44 = k_c** | 0.346 (collection 0.344) | 0.999 | 1.000 | 992 | 0.042 | 0.00 px (10) |
| 48 | 0.14 | 0.999 | 1.000 | 988 | 0.013 | 0.00 px (10) |

- **Split-half:**
  - the halves agree at cosine 0.82;
  - each agrees with the original at 0.94–0.95;
  - test AUC is 0.998 and 1.000.
- **Mismatch rule:** not triggered. AUC never falls to 0.75 or below, and the immediate effect is not above 0.25 px at
  k_c. No band directions were trained.
- **Reading:**
  - The direction *detects* blur at every noise level from σ 1.5 down.
  - Its immediate *effect* is largest at high noise, which is also where the x0-level edit is largest (the same hook
    gives a 4× larger x0 change at k = 25 than at k_c).
  - So "effect versus noise level" is confounded with edit size. It is not evidence of transfer failure.
  - The k = 25 value rests on 6 pairs and is descriptive.

**Stage 4:** skipped, as the stop rule requires.

**Stage 5:** see the diagnosis above. No GPU was used.

**Coverage check (`results/elig.json`; baseline only, no interventions).**
- **Determinism:** pairs 1–10 reproduce Stage 2's controls exactly (identical tile counts, maximum difference 0).
- **Planned pairs 11 and 12** (0073154: 6 tiles; 0079679: 7 tiles) are both measurable with controls in range.
- **The original test can therefore be resolved:**
  - 10/12 measurable;
  - disk controls 10/10;
  - CamEdit blur ≥ 0.5 px in 10/12.
- **Cost:** completing pairs 11–12 takes about 12 GPU-minutes on the 1080 Ti and is not yet run (user decision).
- **All val pairs:** 44/49 are measurable with controls in range, if an amended test is ever needed.

**Outcome label.** "No useful response" for the activation direction **as tested**:
- the attention layer at late and middle steps;
- the mid layer at one noise level with edit size 0.04.

Untested, and so not ruled out:
- the activation direction at a matched, larger edit size;
- the late and mid layers in generation;
- the original Stage 2 decision.

Noise alignment produces measurable blur but fails preservation immediately. It has no matched control yet, because
`rand_full` keeps it.

## Completing Stage 2 with planned pairs 11 and 12 (frozen Nov 28, before it ran)

**Approved by the user** after the coverage check showed both pairs measurable.

**What runs:** `s2finish49.py`, one pod, with the same settings as pairs 1–10:
- **Pairs:** exactly planned pairs 11 and 12 (0073154, 0079679).
- **Unchanged:** checkpoint, GPU type (GTX 1080 Ti), layer (`mid`), k_c, conditions, controls and scoring.
- **Code:** the per-pair code was moved into `s2_pair` without changing its logic, and the driver's `s2` now calls it.

**Verdict:** the frozen `decide_s2`, unchanged, across all 12 planned pairs. Measurable and unmeasurable pairs are
listed explicitly.

**Bookkeeping:**
- Runtime goes on the night-49 ledger as `s2_finish`.
- The pairs 1–10 rows are kept as `rows_first10.json`.
- No other stage runs, and the pod is released afterwards.

### Stage 2 verdict, all 12 planned pairs (Nov 28, 13:59)

This supersedes the capped Stage 2 and the 10-pair ablation notes above. Files: `results/stages/s2_complete.json`
and `results/ablation49.md` (12 pairs).

**Run.**
- Pairs 11–12 ran on a 1080 Ti (n06) and took 0.20 GPU-h.
- **Ledger total: 5.82 h** of 8.0.
- Pod `s2x` released.

**Checks: all pass, so the test is valid.**
- Zero edit bit-identical: 24/24.
- All outputs finite.
- 10/12 pairs measurable, with disk controls 10/10 (1 px) and 10/10 (3 px).
- CamEdit blur ≥ 0.5 px: 10/12.
- Measurable pairs: 0043536, 0061109, 0048063, 0052904, 0084926, 0080002, 0005341, 0084603, 0073154, 0079679.
- **Unmeasurable pairs:**
  - 0076853 (0 tiles in the blur region);
  - 0061997 (1 tile; 2 are needed).

**Verdict (frozen rule): no credible learned blur response.** At no layer, m or level does `act` or `full` meet
blur ∧ beyond random ∧ preserved. Sign +, mid layer:

| component | m | level | measurable | r median (random) | wins / losses vs random (n) | DINOv2 / ΔE | blur | beyond random | preserved |
|---|---|---|---|---|---|---|---|---|---|
| act | 0.5 | imm | 10 | 0.13 (0.13) | 5 / 4 (10) | 0.006 / 0.21 | no | no | yes |
| act | 0.5 | final_all | 10 | 0.13 (0.13) | 5 / 4 (10) | 0.004 / 0.17 | no | no | yes |
| act | 1 | imm | 10 | 0.06 (0.00) | 4 / 2 (10) | 0.016 / 0.41 | no | no | yes |
| act | 1 | final_all | 10 | 0.13 (0.19) | 4 / 5 (10) | 0.013 / 0.35 | no | no | yes |
| full | 0.5 | imm | 9 | 0.13 (0.13) | 1 / 6 (9) | 0.034 / 0.90 | no | no | yes |
| full | 0.5 | final_all | 9 | 0.25 (0.13) | 4 / 3 (9) | 0.030 / 1.00 | yes | no | yes |
| full | 1 | imm | 8 | 1.05 (1.02) | 5 / 3 (8) | 0.089 / 1.82 | yes | no | no |
| full | 1 | final_all | 8 | 0.57 (0.43) | 3 / 4 (8) | 0.056 / 1.51 | yes | no | no |

"Beyond random" needs ≥ 10 wins (exact sign test p < 0.05 at n = 12). The largest is 5. The exact sign-test p-values
in `s2_complete.json` are unadjusted for the 24 per-layer cells. None would pass even unadjusted.

**Reading.**
- **The learned activation direction does not cause blur** at the collection noise level on the mid layer:
  - median added radius 0.06–0.13 px, the measurement floor;
  - no better than a random direction of the same norm (4–5 wins of 10);
  - it preserves the scene, but preservation with a negligible blur response is not useful control. A likely reason
    is that the edit is small (0.04 of ‖x0c‖); that is an interpretation, not tested.
- **Noise alignment accounts for nearly all the measured response.**
  - `full` and `rand_full` (random activation, same noise alignment) are close: 1.05 vs 1.02 px immediately, 0.57 vs
    0.43 px at `final_all`. That is closeness, not proof of an exact decomposition.
  - `na` alone gives 1.00 px immediately and 0.43 px at `final_all`.
  - At m = 1 that response fails preservation: DINOv2 0.08–0.09 immediately, and 0.05–0.06 at `final_all`.
- **Scope:** one layer (`mid`), one edit noise level (k_c, σ 0.346), w = 0.7, s = 4m with m ≤ 1, empty prompt, and 12
  CamEdit val pairs.
  - A larger activation edit, other layers, other noise levels, or prompted generation were not tested.
  - **Noise alignment has not been tested against a control of its own.** `rand_full` randomizes only the activation
    direction.

**Outcome label (frozen list): "No useful response"** for the learned activation direction as tested. In the
review's words: the tested activation directions have not produced useful blur control. That is not a claim that
steering cannot work.

**Summary.** The tested activation direction can recognise blur (AUC ≈ 0.999), but adding it does not produce useful
blur control. Noise alignment accounts for nearly all the measured response. This is a component diagnosis, not a
successful method for controllable depth of field.

**Next step (proposed, not run).** The four-arm decomposition (none / activation / noise alignment / both) has now
been run, so it is not repeated. The new question:

> Does the blur-specific noise-alignment term produce more useful blur than an equally strong nonspecific
> perturbation?

| arm | purpose |
|---|---|
| no intervention | baseline |
| blur-class noise alignment | candidate intervention |
| shuffled-label noise alignment | tests whether the sharp/blurred labels carry useful information |
| norm-matched random update | tests whether a generic perturbation gives a similar effect |

**Design constraints.**
- **Comparable controls:** the same training scenes, fitting procedure and update magnitudes.
- **Seeds:** several random seeds for each control.
- **Levels:** report immediate effects and final outputs, since the response weakens during continued denoising.
- **Scope of the first test:** one fixed noise level and a small strength grid.
- **Gate:** measurable blur ∧ preservation ∧ advantage over both controls, before any repeated-update or timing sweep.
- **Data:** development data only; the held-out prompts stay ungenerated.

This bears on the mentors' question because noise alignment is part of the implemented NA-RFM pipeline.

## Figures (`results/figs/`)

| file | content |
|---|---|
| `fig_ablation.png` | Stage 2, 12 pairs: median added blur and scene change per component (m = 1, sign +), immediate vs final image; measurement floor and preservation limit marked |
| `fig_noise_levels.png` | Stage 3: AUC, x0 edit size and the immediate learned − random blur vs σ (the last is confounded with edit size; descriptive) |
| `fig_stage1_grid.jpg` | Stage 1: unsteered vs learned and random attention edits on the 4 frozen screening prompts (d01, d03, d04, d05), labelled with measured blur and scene change |
| `grid_imm_m1.jpg`, `grid_final_all_m1.jpg` | Stage 2 images: the first 6 planned pairs (fixed order, no selection), sharp, real CamEdit blur, then `na`, `act`, `rand_act`, `full`, `rand_full` at m = 1 |

**Stage 2 grid provenance.**
- Regenerated after the run, because the capped stage saved metrics only. Same GPU type, same code path.
- All 30 regenerated outputs reproduce the stored Stage 2 radii exactly (`grid_repro.json`).
- A first regeneration's check was vacuous (a lookup bug compared 0 images). It was fixed and rerun.
- Cost: 0.22 GPU-h. **Ledger total 6.04 h.**

**Visual observation (interpretation, not a measurement).**
- In the real CamEdit column the background is visibly defocused.
- The noise-alignment columns (`na`, `full`, `rand_full`) instead show a mostly **global tone and contrast change**:
  darker sky, more saturated colour, crisper edges. The disk fit nonetheless reads about 1 px of added radius in the
  blur region.
- A next noise-alignment test should therefore check whether its "blur" is background defocus or a global appearance
  change, for example by scoring the focus region and colour statistics, not only the blur region.
