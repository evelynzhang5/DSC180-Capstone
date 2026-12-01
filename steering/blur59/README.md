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
