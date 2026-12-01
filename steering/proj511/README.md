# Study 11: subject-protected projection of the existing RFM direction (plan frozen Dec 1, 2026, before any code or output)

Branch `q2-proj511` (off `q2-rfm510`). RTX A5000, home storage, **≤ 2.0 GPU-h** (ledger cap). One new mechanism with
its own bounded plan; not an extension of study 10's optimisation. Development experiment; no claim of novelty
(Jacobian-based local editing, e.g. LOCO Edit, exists). Study 10 closed under its frozen rule.

**Main question.** Does removing subject-sensitive components improve the RFM blur–preservation trade-off beyond simply
weakening the intervention?

Two separate outcomes are reported and never merged:
- **Protection works:** the projected RFM direction damages the subject less than the *original direction scaled to the
  same norm*, at comparable genuine blur.
- **RFM adds specificity:** the projected RFM direction gives a better blur–preservation trade-off than a *random
  direction under the same projection*. A random arm that produces no comparable blur cannot establish superior
  preservation (see the specificity rule).

## Fixed
- SD 1.5, 512 px, DDIM 50, CFG 7.5; frozen UNet and VAE; A5000 references and regions (study 6's regenerations).
- **Direction:** the existing round-48 RFM `mid_block` direction d (`outputs/pareto48L/narfm/directions.pt`, unit norm).
  **RFM activation term only:** no noise-alignment term, no grounding.
- **Hook and sampler:** study 10's (h ← h + 0.7·c·‖h‖·v/(‖d‖ + 1e-8) on the hooked conditional call, x0-level strength
  s = 4, unhooked conditional prediction from its own batch-1 call so v = 0 adds nothing). **Steps 17–49**, with a
  separate direction v_k at each step k. Strength multiplier **c ∈ {1, 2}** for every arm.
- **Scoring:** study 10's validated reference-based measure (part A passed): delivered blur r (`pres52` disk fit,
  background tiles), subject kept (study 6's thresholds: interior DINO ≥ 0.890, HF ∈ [−0.065, 0.170], SSIM ≥ 0.686),
  background kept (blur-matched structure ≥ 0.843), measurable, on target (|r − 3| ≤ 1.33).

## Scenes (no selection on evaluation scenes)
- **Development (pilot, implementation checks, runtime): t03a–t06a** (used in studies 7–10).
- **Evaluation (fresh): the "a" scene of prompts t07–t14** (t07a … t14a), in this order; if one is ineligible under
  study 7's eligibility rule (subject area ≥ 0.5 %, background area ≥ 2 %), the next prompt's "a" scene (t15a, …)
  replaces it. They were never steered in any study; their A5000 references were used only in study 6 to validate the
  preservation thresholds (measurement controls, no steering). Prompts are disjoint from the development scenes.
- The eight t32–t36 scenes informed study 7's strength selection, so they count as development and are not used.

## Subject-sensitivity basis and projection
At each step k of 17–49, on the scene's unsteered reference trajectory, linearised at v = 0:
- **Latent-region Jacobian** J_k^lat = ∂(m_lat ⊙ ε_cond,hooked(z_k; v))/∂v, m_lat = the feathered subject mask
  average-pooled to the 64×64 latent grid. (Proportional to the x0-level effect of the edit within the step.)
- **Decoded-subject Jacobian** J_k^dec = ∂(m_pix ⊙ VAE-decode(x̂0_cond,hooked(z_k; v)))/∂v, m_pix = the feathered
  subject mask at 512 px.
- **Basis:** top-32 right singular subspace U_k of the chosen Jacobian (randomised range finder: 40 probes, one power
  iteration, J q by central finite differences with step 0.03, columns ordered by singular value); U_k^(8) = its
  first 8 columns. Projection P_k^(r) = I − U_k^(r) U_k^(r)ᵀ, applied to the unit direction; **no renormalisation after
  projection.** The retained norm ‖P_k^(r) d‖ is reported per step.
- **Which Jacobian (decision D1, mechanical, made by the pilot):** the decoded-subject basis is used if the pilot's
  measured cost of computing it for 8 evaluation scenes × 33 steps, plus all evaluation samples, fits the remaining
  cap; otherwise the **latent-region basis** is used and the study is labelled a *latent-region projection*. (Expected:
  latent-region; the decoded basis needs a VAE decode and backward per probe.)
- **Prerequisite (decision D2): the projection must protect the decoded subject locally.** Immediate decoded response
  ratio ρ_k^(r) = ‖J_k^dec P_k^(r) d‖ / ‖J_k^dec d‖ (finite differences through the decoder). Pass if, for r = 32, the
  median over the 33 steps is ≤ 0.5 in ≥ 3/4 development scenes. **If it fails, the study stops before evaluation**:
  the projection does not protect decoded subject pixels even locally. (Rank 8 reported.)
- **Fit (decision D3):** if the pilot's measured runtime shows the full evaluation (both ranks, all arms, both
  strengths, 8 scenes) would exceed the remaining cap, the study stops before evaluation and reports the pilot. No arm,
  rank, strength or scene is dropped to make it fit.

## Arms (each evaluation scene, steps 17–49, c ∈ {1, 2})

| Arm | Direction at step k | Purpose |
|---|---|---|
| none | — | reference (one sample; equals the reference image) |
| original | d | baseline |
| for r = 8 and r = 32 separately: | | |
| projected-r | P_k^(r) d | candidate |
| norm-matched-r | (‖P_k^(r) d‖ / ‖d‖) · d | does projection merely weaken the edit? (intentionally scaled) |
| projected-random-r | P_k^(r) ρ (ρ: one seeded random unit vector, the same for all scenes) | is RFM specific? |

15 full samples per evaluation scene. Immediate decoded response ratios (ρ_k for every arm direction vs the original)
are reported on the evaluation scenes too.

## Comparable blur (frozen before any output)
- **Usable output:** measurable and r ≥ **0.75 px** (minimum meaningful blur; near-null edits gave ≤ 0.25 px in study 10).
- **Matched pair** for arms A vs B in a scene: one usable output of each (either strength) with |r_A − r_B| ≤ **0.5 px**;
  if several, the pair with the smallest |Δr|, ties to the smaller summed strength.
- **Matching coverage:** scenes with a matched pair. Unmatched and unmeasurable scenes are listed in the report.

## Readings (frozen)
For each rank r separately, with A = projected-r:
- **Protection works (B = norm-matched-r):** matching coverage ≥ 5/8 **and** among matched scenes
  (#A subject kept, B not) − (#B kept, A not) ≥ 2 **and** median paired Δ interior HF (A − B) ≥ 0.
- **RFM specificity (B = projected-random-r):** if matching coverage ≥ 5/8, the same rule. If < 5/8: preservation
  specificity is **not testable**; blur retention is compared instead: (#scenes with a usable A output) − (#scenes with a
  usable B output) ≥ 3 → "RFM retains more blur than a random direction under the same projection".
- **Blur disappears:** projected-r usable in ≤ 2/8 scenes → preservation and the blur effect are entangled in this
  direction (whatever the subject outcome).
- **Immediate protection works, final fails:** D2 passed but "protection works" fails → a local, per-step constraint is
  insufficient across the sampling trajectory.
- **Continue (a later study; multiple sampling states, then the RFM subspace) only if** protection works **and** RFM
  specificity holds for the same rank. If the projection only makes the edit smaller, stop; no controller.
Also reported per arm and strength: coverage, median r, subject kept, background kept, on target, success, retained
norm; the original arm is reported against both projected arms at matched blur as a secondary comparison.

## Implementation checks (on t03a; stop on failure)
1. v = 0 reproduces the reference exactly (max |Δ| 0).
2. Per-step directions are applied at the right steps: a full sample with v_k = d at every k equals one with the
   constant direction d (max |Δ| 0).
3. Projection exact: max |U_kᵀ P_k d| ≤ 1e-4 at every step; norm-matched exact: |‖s_k d‖ − ‖P_k d‖| ≤ 1e-5.
4. UNet and VAE frozen (no `requires_grad`; checksums unchanged after a backward pass).

## Order and cost (≤ 2.0 GPU-h)
1. Checks (≈ 0.02). 2. **Pilot on the 4 development scenes:** latent-region bases at 33 steps (≈ 0.37, measured),
   one decoded-subject basis step timed (≈ 0.05), D2 ratios (≈ 0.05); decisions D1–D3 recorded before any evaluation
   output. 3. **Evaluation:** bases for 8 scenes (latent ≈ 0.75) + 120 samples (≈ 0.3) + immediate ratios (≈ 0.05).
Total ≈ 1.6 GPU-h. A part cut by the cap is recorded as incomplete; parts before it stand. Home quota headroom
checked before launch.

## Implementation notes (recorded before launch; no design change)
- The decoded-basis step used to time D1 is computed at step 17 of t03a during the checks; if it runs out of GPU
  memory, the decoded basis is recorded as infeasible on this GPU (D1 → latent-region) and a single decoded backward
  pass is used for check 4 instead.
- D1/D3 runtime estimates use the measured per-scene latent-basis time, the measured decoded-basis step time × 33 steps
  × (8 evaluation + 4 development scenes, since a decoded choice also recomputes D2 with the decoded basis), and the
  measured sample time × 1.15 × 15 samples × 8 scenes.
- Immediate decoded ratios for the norm-matched arms equal the retained norm s_k exactly (the response is linear in v),
  so they are recorded as s_k rather than recomputed.
- **Fix after a crash at launch (Dec 1, 15:16; no pilot or evaluation output existed, ledger 0 GPU-h):** the first
  decoded-basis step failed in the SVD (non-converged; consistent with fp16 overflow in the probe backward pass, since
  random probes over 786k decoded pixels were multiplied by the loss scale). Fixes, no design change: probes are
  normalised to unit length before each backward pass (the span the range finder recovers is unchanged), the same
  for the latent probes (study 10's latent code, which never ran, had the same pattern); every Jacobian product is
  checked to be finite (non-finite values stop the run with a named error); singular-value ordering uses a float64
  eigendecomposition of the small p × p Gram matrix instead of an SVD of the tall matrix (same right singular vectors).

## Results (A5000, 0.30 GPU-h; `outputs/proj511/proj511.json`): stopped at the pilot, D2 failed

**Checks passed:** v = 0 reproduces the reference exactly; per-step and constant application of d agree exactly;
UNet and VAE frozen after a decoded backward pass; projection exact (max |Uᵀ P d| ≤ 1.1e-8) and norm matching exact
(≤ 6e-8).

**Pilot decisions (t03a–t06a), made mechanically as frozen:**
- **D1 → latent-region basis.** One decoded-subject basis step took 35 s, so the decoded basis for 12 scenes × 33 steps
  would need ≈ 3.9 GPU-h (+ 0.18 h of samples) against 1.70 h left. The latent-region basis took ≈ 255 s per scene.
- **D2 failed.** Immediate decoded subject response of the projected direction relative to the original,
  ‖J_dec P d‖ / ‖J_dec d‖, median over steps 17–49 (min–max across steps):

| Scene | rank 8 | rank 32 | retained norm ‖P₃₂ d‖ |
|---|---|---|---|
| t03a | 0.85 (0.49–1.16) | **0.74** (0.34–0.96) | 0.999 |
| t04a | 0.91 (0.80–0.98) | **0.73** (0.63–0.99) | 0.998 |
| t05a | 0.92 (0.69–1.17) | **0.82** (0.67–1.04) | 0.999 |
| t06a | 0.93 (0.80–0.99) | **0.87** (0.72–0.99) | 0.999 |

  Criterion: median ≤ 0.5 at rank 32 in ≥ 3/4 scenes; 0/4 met it. **D3** (fit) would have passed (0.75 h needed).
- **Evaluation (t07a–t14a) was not run.** No full-sampling blur or preservation result exists for this study.

### Reading (bounded to the tested configuration)
- **A latent-region projection of rank ≤ 32 does not protect the decoded subject even locally:** it removes 13–27 % of
  the RFM direction's immediate effect on decoded subject pixels at rank 32 (7–15 % at rank 8), while keeping 99.8–99.9 %
  of the direction's norm. The part removed is a small, high-gain component; most of the direction's subject effect lies
  outside the top-32 latent subject-sensitive directions, or reaches decoded subject pixels through latent locations
  outside the latent subject mask (the decoder mixes neighbouring latents).
- So in this configuration the question "does blur survive protection?" could not be reached: the protection itself did
  not hold. Per the frozen plan this is the "local protection fails" outcome, not evidence about blur retention or RFM
  specificity.
- **Not tested:** a decoded-pixel basis (≈ 3.9 GPU-h at this resolution, over the cap), ranks above 32, other hooks.
- A reporting limitation: the projected-random ratios are relative to the original RFM direction's response (0.53–0.77
  at rank 32), not to the unprojected random direction's, so they are not a measure of how much protection removes
  from the random direction; they are reported but not interpreted.
