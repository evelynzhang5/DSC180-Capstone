# Study 10: output-constrained RFM steering — does a usable selective-blur edit exist at this hook, and can RFM features reach it? (plan frozen Dec 1, 2026, before any code or output)

Branch `q2-rfm510` (off `q2-blur59`). RTX A5000, home storage, **≤ 3.0 GPU-h** (ledger cap). A new, bounded study
after study 9's stopping rule: it changes how the edit is **chosen and constrained**; it does not scale the stopped
shared intervention. Development experiment; no claim of novelty (Jacobian-based local editing, LOCO Edit, and
subspace editing exist).

**Hypothesis.** RFM identifies blur-related information, but useful control may require separating it from directions
that change scene content.

**Question, in order (each part gates the next):**
- **A.** Is the preservation measure valid independently of blur attainment?
- **B.** Does *any* per-scene activation edit at this hook give selective background blur with the scene preserved?
  (Upper bound: every projected or subspace edit below is a special case of it.)
- **C.** If so, can RFM features reach such edits once subject-sensitive components are removed (C2), or with
  scene-specific coefficients in an RFM subspace (C3)?

## Fixed (all parts)
- SD 1.5, 512 px, DDIM 50, CFG 7.5; frozen UNet and VAE; A5000 references and regions (study 6's regenerations).
- **Hook:** `mid_block` (8×8×1280 = 81,920 values), hooked conditional call, h ← h + w·‖h‖·v/(‖d0‖ + 1e-8),
  x0-level strength s = 4; the unhooked conditional prediction from its own batch-1 call (study 9's form, so v = 0
  adds nothing). No grounding, no noise-alignment term, no activation-grid mask except in the masked comparison arm.
- **Task: selective background blur.** Target `t_bg` = reference subject composited (feathered subject mask) over the
  reference background blurred with a 3 px disk (study 7's target).
- **Scenes:** training = t03a–t06a (study 7's tiny set); development = those 4 + study 7's 8 validation scenes
  (t32a–t36b), 12 in all. The 21 development scenes of studies 5–6 are not used.
- **Scoring (full 50-step sampling, never a training loss), against the reference:** delivered blur r (`pres52` disk
  fit on background tiles); subject kept = study 6's frozen thresholds on the subject interior vs the reference
  (DINO ≥ 0.890, HF ∈ [−0.065, 0.170], SSIM ≥ 0.686); background structure kept (blur-matched, ≥ 0.843);
  measurable, on target (|r − 3| ≤ 1.33), **preserved = subject kept ∧ background kept, success = on target ∧
  preserved**; every scene in the denominator.

## Part A — preservation validation (existing references only; no new sampling beyond one control set)
On the 12 development scenes, score these images against each scene's reference:

| Control | Built from | Expected |
|---|---|---|
| Reference | the reference itself | preserved |
| Background-only post-processing at 1, 2, 3, 4, 5 px | subject composited over disk-blurred background (as `t_bg`) | preserved; r increasing with the radius |
| Whole-image 3 px blur | reference blurred everywhere | subject **not** kept (the subject is blurred) |
| Different seed, same prompt | one full sample with seed + 1000 (a genuinely different image) | **not** preserved |

**Criterion A (frozen):** reference preserved 12/12; background-only post-processing preserved in ≥ 54/60; whole-image
blur fails the subject check in ≥ 10/12; different-seed images not preserved in ≥ 11/12; median r of the post-processed
controls increases monotonically with the radius. **If A fails, the study stops** and reports which control the
measure misclassifies; no thresholds are changed in this study.

## Part B — feasibility upper bound: a free per-scene edit at this hook
For each training scene separately, optimise the full edit v_s (81,920 values) with study 9's optimiser unchanged:
steepest descent on the unit gradient with backtracking (α₀ = 0.01, α ≤ 0.1, ≤ 10 halvings, Armijo c = 1e-4,
accept only if the training loss falls), 40 iterations, directional-derivative check at α ∈ {0.03, 0.01, 0.003,
0.001} at the start. Initialisation v = d0 (study 9's zero start was step-limited: the gradient did not predict the
loss at v = 0). Loss: mean over the image of (x − t_bg)² for that scene. **Two schedules:** steps 17–49 and 34–49
(0–49 is excluded: it redrew the scene in study 9). Full-sampling checkpoints at iterations 0, 20, 40; judged on the
final edit.

**Criterion B (frozen): a usable edit exists if ≥ 2/4 training scenes reach success with their final edit in at
least one schedule.** Both schedules are reported for every scene; the per-scene "either schedule" rule is part of
the criterion, not a post-hoc choice.

**If B fails, the study stops: Part C is not run** (projected and subspace edits are restricted cases of the free
edit at the same hook, schedule and budget). The reading is then that no usable per-scene edit was found at
`mid_block` with this parameterisation, objective, schedules and budget — not that none exists.

## Part C — RFM-constrained edits (only if B passes)

**C1. Refit RFM keeping the eigenvectors.** Only the combined top-1 direction was saved in round 48. Re-extract
`mid_block` activations of the CamEdit sharp / background-blurred pairs exactly as round 48 did (same shard, split
rule, timestep with σ ≈ 0.344, empty prompt, shared noise per pair), refit upstream DualRFM with round 48's settings,
and keep the top 8 eigenvectors V (orthonormal). Check: cos(refit top-1, saved d0) ≥ 0.99; if lower, it is reported
and the refit V is used throughout C with its own top-1 as the "original" direction (no mixing).

**C2. Subject-protected direction (12 development scenes; no optimisation).** For each scene and each hooked step k
of the 34–49 schedule, on the unsteered reference trajectory: J_k = derivative of the **subject-masked latent x0
prediction** (64×64 subject mask, feathered) with respect to the `mid_block` activation. U_k = top-r right singular
subspace of J_k from a randomised range finder (r + 8 probes, one power iteration). Protected direction
P_k d = (I − U_k U_kᵀ) d, applied at step k. **Not renormalised**; the surviving fraction ‖P_k d‖/‖d‖ is reported.
Arms (each at strength w ∈ {0.7, 1.4, 2.8}, steps 34–49):
1. original d (top-1);
2. masked d (study 7's background mask on the 8×8 grid);
3. protected d, r = 8;
4. protected d, r = 32;
5. protected random direction (a seeded random unit vector through the same projection, r = 32).

Reported per arm and strength: median r, coverage, subject kept, background kept, success, surviving fraction, and
preservation among outputs with r ∈ [1.67, 4.33] (on target) for comparison at matched delivered blur.
**Reading (frozen):** protection helps if arm 4 (or 3) has more successes than **both** arm 1 and arm 5 by ≥ 2 scenes
at ≥ 2 of the 3 strengths. Otherwise: not supported in the tested configuration.

**C3. Scene-specific coefficients in an RFM subspace (4 training scenes; reference-target-assisted).** Edit
v_s = V a_s with a_s ∈ ℝ⁸ per scene, a_s initialised to the top-1 coordinate (v = d), optimised against t_bg with the
part-B optimiser and budget (40 iterations, schedule 34–49; gradient g_a = Vᵀ g_v). Control: an 8-dimensional seeded
random orthonormal subspace with the same initial edit size. **Labelled reference-target-assisted**: it uses the
target image, which ordinary NA-RFM does not. **Reading (frozen):** the RFM subspace is useful if it reaches success on
≥ 2/4 scenes **and** on more scenes than the random subspace. Only then is a coefficient controller or response
predictor justified (a later study).

## Stopping rule for this study
- A fails → stop; the measure is fixed first, in a new plan.
- B fails → stop RFM-constrained steering at `mid_block`; the project's contribution is the explanation (studies 5–10)
  and the BokehDiff applications.
- B passes but neither C2 nor C3 meets its reading → the usable edit is not accessible within the tested RFM
  directions; no controller is trained.
- No thresholds, arms, strengths, ranks or budgets are changed after outputs are seen; any implementation-forced change
  is recorded here as an amendment before launch.

## Implementation checks (before parts B and C; stop on failure)
1. v = 0 reproduces the reference exactly (max |Δ| 0).
2. Differentiable run and full sampling agree (max |Δ| ≤ 1 grey level) for v = d0, schedules 17–49 and 34–49.
3. UNet weights frozen (no `requires_grad`; checksums unchanged after a backward pass).
4. (C1) V orthonormal (max |VᵀV − I| ≤ 1e-4); top-1 vs saved d0 cosine reported.
5. (C2) The projection is exact: max |U_kᵀ P_k d| ≤ 1e-4 · ‖d‖ at every hooked step on scene t03a. The residual
   subject sensitivity ‖J_k P_k d‖ / ‖J_k d‖ (r = 8 and 32) is **reported as a result, not a check**: a low-rank
   projection may leave much of the subject sensitivity in place.

## Cost (estimates; the ledger cap of 3.0 GPU-h is binding)
From study 9's timings: A ≈ 0.05 (12 different-seed samples + DINO); B ≈ 4 scenes × (17–49 ≈ 0.2 + 34–49 ≈ 0.1)
≈ 1.2; C1 ≈ 0.2 (activation re-extraction + fit); C2 ≈ 12 scenes × 15 samples ≈ 0.25 + Jacobians ≈ 0.15; C3 ≈ 2 ×
0.4 = 0.8. Total ≈ 2.65 GPU-h, so C3 may be cut by the cap; if so it is reported as incomplete, not run in a later
session under this plan.
Order: checks → A → B → C1 → C2 → C3. A part cut by the cap is recorded as incomplete; the parts before it stand.
Home-directory headroom (10 GB quota) is checked before launch.

## Amendment 1 (Dec 1, 2026, while implementing; before launch and before any output)
- **Cost:** the C2 subject basis needs, per scene and hooked step, 40 probe backward passes and 80 finite-difference
  forward passes twice (range finder + one power iteration + singular-value ordering). That is ≈ 0.6–0.7 GPU-h over 12
  scenes × 16 steps, not the 0.15 estimated, so the total (≈ 3.2) exceeds the cap.
- **Order change, C3 before C2:** C3 (scene-specific subspace coefficients) is the part a later controller would build
  on and reuses part B's optimiser; running it first means a cap cut falls on C2 (whose remaining scenes are then
  reported as incomplete) rather than on C3. No criterion, arm, strength, rank, budget or threshold changes.
- **Implementation details fixed here:** J q is computed by central finite differences with step 0.03 (in units of
  ‖d0‖, inside the range where study 9's directional derivatives were linear); probe backwards in batches of 4,
  forwards in batches of 8; the subject mask on the 64×64 latent grid is the feathered subject mask average-pooled by 8.
  Checks 1–3 run once at the start (before part A).

## Results (A5000, one session, 1.48 GPU-h; `outputs/rfm510/rfm510.json`)

**Checks 1–3 passed:** v = 0 reproduces the reference exactly; the differentiable run and full sampling agree exactly
(max |Δ| 0) on 17–49 and 34–49; UNet frozen; gradients finite.

**Part A passed (every condition).** On the 12 development scenes:

| Control | Preserved | Subject kept | Median delivered r |
|---|---|---|---|
| Reference | 12/12 | 12/12 | 0 |
| Background-only post-processing 1 / 2 / 3 / 4 / 5 px | 12/12 at every radius | 12/12 | 1.20 / 2.08 / 3.04 / 4.04 / 5.03 |
| Whole-image 3 px blur | 0/12 | 0/12 | 3.04 |
| Different seed, same prompt | 0/12 | 0/12 | not measurable |

Against the reference, the measure separates selective background blur from subject blur and from a different image,
and the blur estimator tracks the applied radius within 0.2 px. (This replaces study 9's target-based subject check,
which failed the unchanged reference in 2/4 scenes.)

**Part B failed: 0/4 training scenes reached success in either schedule** (criterion ≥ 2/4). **Part C was not run**
(stopping rule).

| Scene, schedule | Accepted | Loss start → final (do nothing) | r at it 0 → 20 → final | Subject kept | Background kept | Max distance moved from d0 (Σα) |
|---|---|---|---|---|---|---|
| t03a, 17–49 | 31 (no descent at it 32) | 0.0147 → 0.0071 (0.0075) | n/m → 0.25 → 0.13 | no | yes | 0.42 |
| t03a, 34–49 | 40 | 0.0084 → 0.0045 (0.0075) | 0 → 0.95 → 1.06 | yes | yes | 2.01 |
| t04a, 17–49 | 40 | 0.0042 → 0.0020 (0.0027) | 0.96 → 1.17 → 1.20 | no | yes | 0.28 |
| t04a, 34–49 | 40 | 0.0029 → 0.0018 (0.0027) | 0 → 0.80 → 0.95 | yes | yes | 1.29 |
| t05a, 17–49 | 40 | 0.0025 → 0.0011 (0.0021) | 1.91 → 0.25 → 0.83 | no | yes | 0.73 |
| t05a, 34–49 | 40 | 0.0021 → 0.0011 (0.0021) | 0.25 → 1.02 → 1.01 | yes | yes | 1.31 |
| t06a, 17–49 | 38 (no descent at it 39) | 0.0073 → 0.0039 (0.0049) | n/m → 0.25 → 0.25 | yes | yes | 0.31 |
| t06a, 34–49 | 40 | 0.0057 → 0.0031 (0.0049) | 0.13 → 0.42 → n/m | yes | no | 1.85 |

(n/m = not measurable; Σα = sum of accepted step sizes in units of ‖d0‖ = 1, an upper bound on ‖v_final − d0‖.)
Directional derivatives agreed with the predicted slope in every arm (e.g. t04a 34–49: −0.006 to −0.015 vs −0.009;
t05a 34–49: −0.0012 to −0.0023 vs −0.0022).

### Reading (bounded to the tested configuration)
- **The preservation measure is valid for the selective task** (Part A): it no longer confounds blur with preservation.
- **No usable per-scene edit was found at `mid_block`** with this parameterisation, whole-image matching to the
  selective target, schedules 17–49 and 34–49, and 40 checked descent steps from d0. Every arm lowered the training
  loss below doing nothing (to 0.5–0.8× it), yet the largest delivered blur was 1.20 px (on-target band 1.67–4.33).
  Steps 34–49 kept the scene (subject kept 4/4, background 3/4) but delivered 0.95–1.06 px where measurable; steps
  17–49 softened the subject in 3/4 scenes (interior HF −0.075 to −0.099, below the −0.065 limit) with ≤ 1.2 px.
- This repeats studies 7 and 9 with the shared edit replaced by a per-scene one: **lowering whole-image MSE to the target
  through this hook does not translate into delivered blur.** Part C was not run because the frozen gate failed. The
  gate's rationale (projected and subspace edits are special cases of the free edit) only bounds what *this finite,
  local, MSE-driven search* found; it does not show that a fixed projected RFM direction would fail, since that
  direction is not obtained by the same optimisation. Part B was therefore not an exhaustive upper bound.
- **What this does not establish:** that no blurring edit exists at this hook. The search was local: edits moved at most
  0.3–0.7 (17–49, where the steps shrank to ≤ 1e-5 and two arms stopped with no descent) or 1.3–2.0 (34–49) units from
  d0. Other objectives (e.g. a blur-sensitive loss rather than MSE), other hooks or resolutions, and larger budgets
  were not tested.
