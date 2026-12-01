# Study 9: final feasibility test — can this activation parameterisation learn whole-image blur? (plan frozen Dec 1, 2026, before any output)

Branch `q2-blur59` (off `q2-audit58`). RTX A5000, home storage, **≤ 3.0 GPU-h**. Stage 1 of the roadmap; this is the one
bounded follow-up allowed by the stopping rule.

**Question.** Once the competing subject term and oversized updates are removed, can the existing activation
parameterisation learn whole-image blur on four training scenes, judged by full sampling?

**Stopping rule (from the main README).** If no arm below meets the training-scene success criterion, **stop scaling
this activation intervention**; the project then explains the failure and improves the BokehDiff applications.

## Fixed
- SD 1.5, 512 px, DDIM 50, CFG 7.5; frozen UNet and VAE; A5000 references and regions (study 6's train-split
  regenerations).
- **Intervention:** the existing parameterisation and hook: `mid_block`, hooked conditional call,
  h ← h + 0.7·‖h‖·v/(‖d0‖ + 1e-8) (v not renormalised, so a gradient exists at v = 0), x0-level strength s = 4.
  One change from study 7: the unhooked conditional prediction comes from its own batch-1 call (round 48's
  `same_batch` form), so that v = 0 adds exactly nothing (check 1).
- **No grounding, no masks, no noise-alignment term.**
- **Task:** whole-image 3 px disk blur of the reference (one fixed radius).
- **Scenes:** training = study 7's tiny set (t03a–t06a); transfer = study 7's 8 validation scenes (separate prompts),
  evaluation only. The 21 development scenes are not used.

## Objective and optimisation
- **Loss:** whole-image target matching, mean over the image of (x − target)², averaged over the four scenes (one
  deterministic full batch). **No separately averaged subject term; no weighting.** Reported with the loss of the
  unchanged reference (doing nothing) as the comparison.
- **Two initialisations:** v = d0 (the existing direction) and **v = 0** (tests whether optimisation can build a useful
  edit from the reference rather than undo a damaging one).
- **Updates:** steepest descent on the unit gradient with backtracking: try α = min(2·α_prev, 0.1) (α₀ = 0.01, in units
  of ‖d0‖ = 1), halve up to 10 times, **accept only if the actual training loss falls** (Armijo, c = 1e-4). If no
  step is accepted, the arm stops and records "no descent found".
- **Directional derivative check** at the start of every arm: finite-difference slope of the loss along −ĝ at
  α ∈ {0.03, 0.01, 0.003, 0.001}, against the predicted slope −‖g‖. Reported for each arm.
- **Budget per arm: 40 iterations** (equal optimisation budget across arms).

## Phases
1. **Fixed schedule (steps 17–49), both initialisations.**
2. **Schedules, only if descent is established in phase 1:** for the initialisation with the lower final
   loss / do-nothing loss, descent is established if ≥ 10 updates were accepted and the final loss ≤ 0.95 × the starting
   loss. Then steps 34–49 and 0–49 are run with the same initialisation and the same 40-iteration budget (17–49 is
   reused from phase 1). Otherwise phase 2 is skipped (an optimiser failure would confound a schedule comparison).
3. **Transfer:** each arm's final intervention evaluated on the 8 transfer scenes (and the starting direction d0 as a
   baseline).

## Evaluation (full 50-step sampling; never the training loss)
Per scene, against the scene's A5000 reference and its 3 px whole-image target:
- **Delivered blur r:** the independent disk-fit estimator (`pres52`, background tiles, vs the reference).
- **Scene preserved:** subject content kept (interior DINO vs the whole-image target ≥ 0.890, study 6's frozen DINO
  threshold) **and** background structure kept (blur-matched, ≥ 0.843). Interior HF and SSIM are reported, not
  used: both respond to the amount of blur.
- **Coverage:** r measurable.
- On target (|r − 3| ≤ 1.33) and joint success are also reported.
- Controls on the training scenes: the exact target (should pass) and the unchanged reference (no blur).
- Checkpoints at iterations 0, 10, 20, 30, 40 and the final.

## Success criterion (frozen; judged on each arm's **final** intervention — the loss only ever falls, so no
checkpoint selection)
- **Training-scene feasibility (primary):** coverage ≥ 3/4, **median delivered blur r ≥ 2.0 px**, scene preserved
  ≥ 3/4.
- **Transfer (secondary, reported separately):** coverage ≥ 6/8, median r ≥ 2.0 px, preserved ≥ 6/8.
- **Readings:**
  - some arm meets the training criterion → feasible: stage 1 continues (transfer and schedules inform the next step);
  - no arm meets it → **stop scaling this activation parameterisation** (stopping rule), and report why from the
    loss curves, directional-derivative checks and delivered blur;
  - descent never established → the optimisation, not only the parameterisation, failed; reported as such.

## Implementation checks (before any arm; stop on failure)
1. v = 0 reproduces the reference exactly (max |Δ| 0).
2. The differentiable run from step 17 and full sampling agree (max |Δ| ≤ 1 grey level) for v = d0.
3. The gradient at v = 0 is finite and nonzero.
4. UNet weights frozen (no `requires_grad`; checksums unchanged after a backward pass).

## Cost
Per iteration ≈ 4 scenes × (forward + backward) plus 1–3 backtracking evaluations: about 50 s for 17–49, so ≈ 0.55
GPU-h per phase-1 arm, ≈ 0.3 for 34–49 and ≈ 0.8 for 0–49; evaluations ≈ 0.2. Total ≈ 2.4 GPU-h, capped at 3.0 by the
ledger (an arm stopped by the cap is finalised and recorded as such).

## Resume note (Dec 1, 2026, recorded before relaunch; no design change)
The first session (07:47–09:44) completed the checks, controls and both phase-1 arms and saved the phase-2 gate
(descent established for d0), then the pod exited one minute into phase 2 without a logged cause (the session log
stopped updating at 08:46; results file and images intact). The same driver is relaunched unchanged on the A5000: it
resumes from `blur59.json`, skips finished arms, and runs phase 2 (34–49, 0–49) and transfer within the remaining
ledger budget (1.08 of 3.0 GPU-h; an arm or transfer cut off by the cap is recorded as such). The resumed session
logs to a separate file.
Cause found at relaunch: the DSMLP home directory was over its 10 GB user quota (writes failed with "Disk quota
exceeded"), consistent with the session log no longer being written. Freed space by deleting an old VS Code server
copy (no study data touched); the session-1 results were backed up to `blur59_session1.json` before resuming.

## Results (A5000; two sessions, 3.02 GPU-h; `outputs/blur59/blur59.json`)

**Checks.** All four passed: v = 0 reproduces the reference exactly (max |Δ| 0); the differentiable run and full
sampling agree exactly (max |Δ| 0); the gradient at v = 0 is finite and nonzero (norm 0.26); UNet frozen.
**Controls (4 training scenes).** The exact 3 px target: coverage 4/4, median r 3.05, preserved 4/4, success 4/4, so
the criterion is attainable by the target image. The unchanged reference: r = 0, and preserved only 2/4: the subject
check against the blurred target (DINO ≥ 0.890) fails for the sharp reference in t03a (0.853) and t05a (0.780). The
preservation measure is therefore partly sensitive to the amount of blur; this does not affect the verdict, which
fails on delivered blur in every arm.

**Every arm, judged on its final intervention under full sampling** (do-nothing loss 0.00521):

| Arm | Accepted updates | Training loss | Median delivered r (it 0 → 10 → 20 → 30 → 40) | Coverage | Preserved | Meets criterion |
|---|---|---|---|---|---|---|
| d0, steps 17–49 | 40/40 | 0.00744 → 0.00401 | 1.43 → 1.24 → 0.78 → 0.60 → **0.61** | 4/4 | 2/4 | **No** |
| zero, steps 17–49 | 40/40 | 0.00521 → 0.00489 | 0 → 0.13 → 0.13 → 0.13 → **0.25** | 4/4 | 2/4 | **No** |
| d0, steps 34–49 | 40/40 | 0.00554 → 0.00343 | 0.06 → 0.34 → 0.66 → 1.08 → **1.08** | 3/4 | 1/4 | **No** |
| d0, steps 0–49 (stopped by the GPU cap after 18 updates) | 18/18 | 0.01793 → 0.00516 | unmeasurable → 2.26 (1 scene) → **1.66** (final) | 2/4 | 0/4 | **No** |

The phase-2 gate passed (d0: 40 accepted updates, final loss 0.54× the start). **Transfer was not run:** the ledger
cap (3.0 GPU-h) was reached during the 0–49 arm (`transfer_incomplete`), so no transfer result is reported.

**Directional-derivative checks** (finite-difference slope along −ĝ at α = 0.03, 0.01, 0.003, 0.001 vs predicted):
- d0, 17–49: −0.033, −0.039, −0.039, −0.031 vs −0.039 (agrees).
- d0, 34–49: −0.008, −0.010, −0.013, −0.013 vs −0.011 (agrees).
- d0, 0–49: −0.21, −0.56, −1.21, −0.82 vs −0.19 (descent confirmed; slope varies strongly with α, so the loss is far
  from linear at this scale).
- zero, 17–49: +0.0085, +0.0085, +0.0086, +0.019 vs −0.063 (**disagrees in sign**): at v = 0 the computed gradient did
  not predict the loss change at these step sizes. Backtracking found accepted steps only at α ≈ 3–6 × 10⁻⁴, and after
  40 updates ‖v‖ = 0.015 (vs ‖d0‖ = 1), so this arm is limited by step size; it does not show what a zero-initialised
  intervention could reach with a larger budget.

### Reading (bounded to the tested configurations)
- **No arm meets the training-scene criterion → stopping rule applies: stop scaling this activation
  parameterisation** (mid_block hook, h ← h + 0.7‖h‖v/‖d0‖, s = 4, whole-image MSE to a 3 px target, backtracked
  steepest descent, 40 iterations, schedules 17–49, 34–49 and 0–49 with 0–49 cut at 18 updates by the cap).
- **Descent worked, blur did not follow.** With the competing subject term removed and every step checked, the
  optimiser reliably lowered the training loss below doing nothing (17–49 and 34–49), but the largest final median
  delivered blur among arms with ≥ 3/4 coverage was 1.08 px, against 2.0 required and 3.0 targeted. In the 17–49 arm
  blur fell from 1.43 to 0.61 px as the loss fell, as in study 7. The final outputs of the d0-initialised arms
  differ from the reference by 9.5–11.1 grey levels (median per-scene mean absolute difference) and from the target
  by 10.5–12.7, about as far from the target as the unchanged reference is (12.4), so most of the change the
  intervention makes is not the requested blur. This is consistent with whole-image MSE being lowered more cheaply by reducing
  unwanted scene change than by adding blur through this hook; it is not a test of other objectives or hooks.
- **Later schedule, more blur, less preservation:** 34–49 raised blur steadily (0.06 → 1.08 px) while preservation fell
  (2/4 → 1/4); 0–49 reached the most blur (1.66 px on 2 measurable scenes) but preserved 0/4, matching the earlier
  blur-versus-redrawing trade-off.
- **What this does not establish:** a failure of activation steering in general, of other hooks or finer-resolution
  interventions, of other objectives, or of larger budgets (the zero arm and the 0–49 arm were budget- or
  step-limited). Transfer was not measured.
