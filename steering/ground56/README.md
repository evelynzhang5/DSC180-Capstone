# Study 6: does grounding improve a blur intervention that works? (plan frozen Nov 30, 2026, before any output)

Branch `q2-ground56` (off `q2-ground55`). A development diagnostic, not a method claim.

**Question.** Study 5 found that grounded self-attention keeps NA-RFM's background layout but does not produce selective
background blur. Was that a failure of the preservation mechanism or of the NA-RFM blur signal? Explicit-target
guidance (study 3) already delivers background blur (10/21 alone on these scenes). So: **does grounding improve
preservation for explicit guidance at matched delivered blur, and does it beat restoring the subject afterwards?**

**Status of grounding.** Same untrained, inference-time adaptation of Bokeh Diffusion's Eq. 11 as study 5, on frozen
SD 1.5. Nothing here tests what Bokeh Diffusion's fine-tuning contributes.

## Fixed (unchanged from earlier studies)
- **Hardware and scenes:** RTX A5000 (medium class, home storage), deterministic run to run for unguided sampling
  (study 5). The 21 development scenes (s01–s10, x01–x05, x07–x12) with their prompts and seeds.
- **References and masks:** every arm uses the **same A5000 reference and the same A5000 regions** per scene:
  - the reference is the unguided A5000 generation, regenerated in recording mode (deterministic; study 5);
  - the regions are study 5's A5000 regions (`outputs/ground55/img/<scene>/regions.npz`), loaded, not recomputed.
- **Explicit guidance:** study 3 F2 / G2b exactly (`target51.sample`, UPDATE = tfg): target = q8(α·y + (1 − α)·
  disk_sub(y, 3)), with y the A5000 reference and α its feathered subject mask; guided steps 34–44, 5 iterations per
  step, η ∈ **{0.009, 0.018, 0.036}** (the G2b grid); steps 45–49 unguided.
- **Grounding:** study 5's GroundProc unchanged: all 16 attn1 layers, conditional CFG row only, Q/K recorded from the
  unguided reference run; window **Wall (0–49)**. Before step 34 the guided and reference trajectories coincide, so
  grounding there is self-grounding (≈ no-op, study 5); a W60 window (0–29) would end before guidance starts and is not
  run.
- **Measurement:** round 51 G1 criterion (`pres52.Pres.score`): added background blur r; on target |r − 3| ≤ 1.33;
  subject preserved (interior DINO, HF both sides, SSIM); background preserved (blur-matched structure); boundary flag
  = band |Δ| above the scene's VAE control.
- **Joint success** = on target ∧ subject preserved ∧ background preserved. **Every scene is in every denominator**;
  an unmeasurable output counts as a failure and as "not on target".

## Arms (21 scenes)
| arm | configurations | purpose |
|---|---|---|
| reference | — | unguided baseline (recording run) |
| G only | Wall | preservation mechanism alone (should equal the reference, as in study 5) |
| A0 explicit guidance | η × 3 | blur performance on this hardware |
| **AG guidance + grounding** | η × 3, Wall | does grounding improve a working blur intervention |
| A2 guidance + final subject restoration | η × 3 (from A0's outputs) | existing preservation baseline |
| A3 post-processing | — | existing task baseline (the target itself) |
| C_vae | — | VAE round trip of A3, boundary-flag control only |

Generations per scene: 1 reference + 1 G only + 3 A0 + 3 AG = 8. The grid is fixed; no tuning.

## Stages, in order; each must pass before the next
### 1. Implementation checks (train scenes t01a, t01b, t02a)
1. Unguided determinism: recording run vs plain run, max |Δ| = 0.
2. `target51.sample` at η = 0 with processors installed equals the plain reference, max |Δ| = 0.
3. Self-grounding through the guided sampler (η = 0, Wall) vs reference: mean |Δ| ≤ 0.5.
4. Guided sampling (η = 0.009) with processors installed, grounding off, vs without processors: mean |Δ| ≤ 0.5
   (guided sampling is not bitwise reproducible; study 3 G2 amendment). The run-to-run noise of guided sampling
   (same configuration twice, no processors) is measured and reported as the floor for interpreting differences.

### 2. Threshold validation on A5000 controls (before any scored output)
The preservation thresholds were calibrated on A30 images. They are re-validated on A5000 images with study 3 G1's
exact suite (`pres52`) before use:
- the 63 eligible train scenes are regenerated on the A5000 and their regions recomputed with `metrics48.regions`
  (G1's calibration / check split is kept: first 31 sorted ids / remaining 32);
- the same should-pass cases (N1 identity, N2 post-processing blur 1.5 / 3 / 4.5, N3 JPEG, N4 VAE round trips) and
  should-fail cases (P1 subject interior softened r = 1 / 2, P2 subject replaced by the other seed's, P3 four
  background tiles replaced) are scored with the frozen A30 thresholds.
- **Rule:** on the 32 check scenes, for every case kind, the A5000 rate must be within 0.10 of G1's A30 rate in the
  bad direction: should-pass kinds subject-OK and background-OK rates ≥ G1 − 0.10; P1 / P2 subject-OK rates ≤ G1 +
  0.10; P3 background-OK rate ≤ G1 + 0.10.
  - Pass → the A30 thresholds are used unchanged.
  - Fail → thresholds are recalibrated on the A5000 calibration scenes with G1's rule (1st percentile of should-pass
    cases; int_hf also 99th) and the check-scene comparison is repeated; pass → the A5000 thresholds are used and
    reported as such; fail again → **stop before any scored output**.

### 3. Main run (21 scenes, all arms)

## Analysis (`report56.py`, frozen with this plan)
**Per configuration**, all 21 scenes in the denominator: joint success (Wilson 95%), coverage, on target, subject OK,
background OK, boundary flag, median r over measurable outputs.

**Selected configuration per method** (A0, AG, A2): the η with the most joint successes; ties → smaller |median r − 3|,
then the smaller η (G2b's rule). Development selection only.

**Matched delivered blur** (G2b's rule): for each scene and method pair, among all (η_x, η_y) with both r measurable and
|r_x − r_y| ≤ 0.5 px, the pair with the smallest |r_x − r_y| (ties: equal η, then smaller η). On matched scenes:
McNemar on subject OK, on background OK and on joint success; bootstrap 95% CIs (10,000, seed 0) of paired median
differences in interior DINO / HF / SSIM / |Δ|, band |Δ| and background structure. Unmatched scenes are listed with
every configuration's r and stay failures in every success count.

**Readings** (exact McNemar, two-sided, unadjusted; the number of tests is reported):
- **H, grounding helps a working blur intervention:** AG vs A0 at matched blur, subject-OK McNemar p < 0.05 in AG's
  favour, background-OK not significantly worse (p ≥ 0.05 or in AG's favour), **and** selected AG joint success ≥
  selected A0 joint success. → Strengthens the case that the tested NA-RFM blur intervention, not grounding, is the
  limiting component in study 5.
- **S, grounding reduces blur or softens the subject again:** at ≥ 2 of 3 η, AG median r ≤ A0 median r − 0.5 px; **or**
  at matched blur the AG − A0 median interior-HF difference has CI upper < 0 and AG's median interior HF is below the
  lower threshold. → The preservation mechanism itself needs further investigation.
- **R, internal preservation beats final restoration:** selected AG vs selected A2, joint-success McNemar p < 0.05 in
  AG's favour; **or** AG joint successes ≥ A2's with the matched band-|Δ| difference CI upper < 0 and background
  structure difference CI lower ≥ −0.01. Otherwise: **no demonstrated benefit from internal preservation over final
  subject restoration** for this task.
- H and S can both fail (no clear effect); H and S both holding is reported as a mixed result.
- Post-processing (A3) is reported alongside; it is built from the reference the measure compares against, so its
  scene change is zero by construction and it is an upper anchor, not a competitor.

**x03 sensitivity analysis.** x03's A5000 subject mask overlaps its A30 mask only 0.29 (small subject partly redrawn).
It stays in the primary analysis. Every table and reading is repeated with x03 excluded (n = 20) and reported side by
side; any reading that changes is flagged.

## Budget and cost
≤ 1.5 GPU-h (ledger `outputs/ground56/ledger.json`): stages 1–2 ≤ 0.5, stage 3 ≤ 1.0. Incomplete configurations are
recorded. Per-image time is reported per arm.

## Results (RTX A5000, n30, Nov 30, 21:26–22:19; 0.60 GPU-h; written after the run): `results/`

**Implementation checks: all pass.** Unguided determinism max 0; η = 0 through the guided sampler equals the
reference (max 0); self-grounding mean 0.07–0.17; guided sampling with processors vs without: mean 0.15–0.24, the same
as guided run-to-run noise (mean 0.19–0.24, max 45–119).

**Threshold validation on A5000 controls: passed; the A30 thresholds are used unchanged.** Check-scene rates (A5000 |
G1 A30), subject OK / background OK: identity 1.00 / 1.00 | 1.00 / 1.00; post-processing blur 1.5 / 3 / 4.5 px all
1.00 / 1.00 | 1.00 / 0.97–1.00; JPEG 0.94 / 1.00 | 0.97 / 1.00; VAE round trip of the reference 0.94 / 0.94 | 0.97 /
0.97 and of the blurred image 0.78 / 1.00 | 0.88 / 1.00; subject softened r 1 / 2 and subject swap detected 100% (0.00
subject OK) | 100%; background tiles detected 39% (0.61 background OK) | 29%. Every kind is within the 0.10 band.

| configuration (21 scenes) | joint success | coverage | on target | subject OK | background OK | boundary flag | median r | median interior HF |
|---|---|---|---|---|---|---|---|---|
| G only (Wall) | 0 | 21 | 0 | 21 | 21 | 0 | 0.13 | 0.00 |
| A0 guidance η 0.009 / 0.018 / 0.036 | **11** / 10 / 9 | 19 | 15 / 17 / 17 | 13 / 12 / 13 | 16 / 17 / 16 | 10 / 14 / 17 | 2.55 / 2.78 / 2.81 | +0.10 / +0.10 / +0.08 |
| **AG guidance + grounding** η 0.009 / 0.018 / 0.036 | **0 / 0 / 0** | 21 / 17 / 5 | 4 / 15 / 5 | 1 / 1 / 0 | 21 / 12 / 0 | 15 / 21 / 21 | 1.25 / 2.56 / 3.65 | −0.36 / −0.62 / −0.57 |
| A2 guidance + restoration | 14 / **16** / 16 | 19 | 15 / 17 / 17 | 21 | 17 / 18 / 18 | 0 | 2.55 / 2.78 / 2.81 | 0.00 |
| A3 post-processing | **21** | 21 | 21 | 21 | 21 | 0 | 3.04 | 0.00 |

Selected (development rule): A0 η 0.009, AG η 0.018, A2 η 0.036.

**Matched delivered blur** (15 of 21 scenes matched within 0.5 px; 6 unmatched, failures in every count):
- AG vs A0: subject OK 0 vs 10 discordant (p = 0.002, **in A0's favour**); background OK 0 vs 3 (p = 0.25); joint
  success 0 vs 10 (p = 0.002). Paired median differences AG − A0: interior HF −0.60 [−0.76, −0.51], interior SSIM
  −0.18 [−0.23, −0.06], interior |Δ| +9.8 [6.6, 12.0], band |Δ| +7.4 [4.4, 8.4].
- AG vs A2: joint success 0 vs 14 (p = 0.0001); band |Δ| +12.5 [8.7, 15.2].

**Readings (frozen rule; 3 unadjusted McNemar tests, all p ≤ 0.002 against grounding):**
- **H (grounding helps a working blur intervention): no.** At matched blur, grounding makes subject preservation
  significantly worse, not better.
- **S (grounding reduces blur or softens the subject again): yes**, through subject softening: the matched interior-HF
  difference is −0.60 (CI upper −0.51 < 0) and grounded guidance's median interior HF (−0.57) is far below the lower
  threshold (−0.065). Delivered blur drops by ≥ 0.5 px at one η of three (η 0.009: 1.25 vs 2.55), so the blur-reduction
  limb alone does not hold.
- **R (internal preservation beats final restoration): no.** No demonstrated benefit from this internal preservation
  over restoring the subject afterwards.
- **x03 sensitivity:** no reading changes without x03.

**What this shows:**
- **The tested grounding adaptation harms preservation even with a working blur intervention.** On its own,
  grounding is a no-op (21/21 preserved). Combined with explicit guidance, it *softens the subject* **in the tested
  configurations** (interior HF
  −0.36 to −0.62, against +0.08 to +0.10 for guidance alone) and damages the subject boundary (boundary flag 15–21/21).
  Study 5 showed the same subject softening with NA-RFM, so in these configurations it is not specific to the
  NA-RFM direction: **NA-RFM is not the only bottleneck.**
- In the images (`results/grid56.jpg`, 3 scenes; with queue 1's guidance-window variant), grounded outputs keep layout
  and look plausible, but the crab and meerkat are visibly softer than with guidance alone.
- Guidance alone does not soften: its subject failures come from **added** high-frequency detail (median +0.10), as in
  study 3.
- Restoration after guidance (16/21) and post-processing (21/21) remain the best configurations on this task.

**Interpretation (not tested):** Eq. 11 takes queries from the reference but values from the edited run. When the
edited run's background changes, reference queries can draw edited (blurred) values into subject positions, which
would soften the subject. Whether the change arises immediately in the modified attention or accumulates over later
steps is not tested here (next: grounding audit on identical saved states). A trained model might learn to avoid it;
this run does not test that.

**Scope:** untrained adaptation of Bokeh Diffusion's grounding on frozen SD 1.5 (all attn1 layers, conditional branch,
Wall window); development scenes only. It does not test the trained Bokeh Diffusion model. Study 7 queue 1 adds
grounding during the guidance steps only; it is worse still (0/21 at every η; reported there).
