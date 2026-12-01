# Study 7: overnight queue — can a directly trained activation direction learn selective blur? (plan frozen Nov 30, 2026, before any output)

Branch `q2-steer57` (off `q2-ground56`). One RTX A5000, at most **8 GPU-h**. A development study: the 21 development
scenes are used for evaluation only; no steering parameter is ever updated or selected on them.

**Main effort:** learn a better activation intervention by optimising its actual effect on generated images. The queue is
ordered so that it yields a useful result even if training fails (queue 1 and the queue 2 gate come first).

## Shared setup (all queues)
- SD 1.5, 512 px, DDIM 50, CFG 7.5, the established prompts and seeds; RTX A5000, home storage.
- **References and masks:** A5000 references and regions throughout. Development scenes: study 6's reference
  (`outputs/ground56/img/<scene>/reference.png`) and study 5's regions. Training scenes: study 6's A5000
  regenerations and regions of the train split (`outputs/ground56/val/`).
- **Thresholds:** frozen from study 6's hardware validation (the A30 thresholds passed the A5000 controls unchanged:
  no case kind outside the 0.10 band). Not changed after any experimental output.
- **Primary endpoint:** joint success = 3 px requested blur reached (|r − 3| ≤ 1.33) ∧ subject preserved ∧ background
  preserved, all scenes in the denominator, unmeasurable = failure. Also reported separately: delivered blur,
  coverage, subject texture (interior HF), boundary damage (band |Δ|).
- **x03:** reported inside the full set and in a labelled sensitivity analysis without it (A5000 subject mask overlaps
  its A30 mask only 0.29).
- Saved: outputs, configurations, timing, peak memory, every checkpoint. **No sweep is expanded automatically.**

## The intervention (audited round-48 hook)
- `mid_block` output, hooked conditional call, x0-level term s·(x0_hooked − x0_cond) with s = 4 (NA-RFM m = 1), hook
  h ← h + 0.7·‖h‖·c·v/(‖d0‖ + 1e-8). With v = d0 (round 48's unit `mid` direction) and c = 1 this is round 48's
  SteerHook arithmetic exactly (check 0.b). Unlike round 48, v is not renormalised, so its magnitude is learned.
- No noise-alignment term in the trained interventions (it is a fixed learned term, not part of the direction); the
  round-48 NA-RFM with its term is evaluated as a baseline.
- **Steered steps 17–49** (round 48's middle and late thirds) in training and evaluation alike. Steps 0–16 are the
  unsteered reference trajectory.
- **Masked variant:** v is multiplied by the background fraction of each 8×8 mid_block cell (64×64 px blocks). This is
  coarse: the audited hook's spatial resolution is 8×8.

## Training (queues 2 and 3)
- Parameter: v ∈ ℝ^81,920, initialised at d0; UNet and VAE frozen. Adam, lr 5e-5; static loss scale 1024 for the fp16
  UNet backward (non-finite steps skipped and counted).
- Forward: the reference trajectory to step 17 (no gradient), then a **differentiable 33-step continuation** (steps
  17–49) with the intervention, gradient checkpointing per step, fp32 VAE decode.
- Loss (image targets only; the blur estimator and preservation tests are evaluation tools, never optimised):
  - whole-image task: MSE(x, disk-blur 3 px of the whole reference);
  - background-only task: background MSE to the 3 px background-blurred target + subject MSE to the reference
    (feathered subject mask);
  - plus 1e-4·‖v‖² (magnitude penalty).
- Checkpoints are evaluated through the **complete 50-step sampling** (not the training continuation).

## Queues
### Queue 0 — setup and training-path checks (cap 0.5 GPU-h; failure stops queues 2–3)
a. Strength 0 (s = 0) reproduces the reference exactly (max |Δ| 0).
b. VHook with v = d0, steps 17–49, no NA term equals round 48's `SD.sample` (SteerHook) exactly; b2. the same with the
   NA term on all steps (round-48 NA-RFM) equals `SD.sample` exactly.
c. Controls: study 6's A5000 validation (unchanged-image, known-blur, subject-softening, subject-swap, tile-swap) is
   reused; it was run with this reference, model, hardware and code.
d. Reference masks: study 5's A5000 regions; x03 documented separately.
e. UNet and VAE weights frozen (no `requires_grad`; parameter checksums unchanged after updates).
f. Gradients reach v: finite and nonzero.
g. An update changes v.
h. Seconds per training iteration and peak memory (sets the iteration counts below).

### Queue 1 — explicit guidance + grounding (cap 1.5 GPU-h)
Study 6 (frozen, run on the same references, masks, hardware and code) supplies: guidance alone at η 0.009 / 0.018 /
0.036, guidance + grounding on all steps, grounding control, final subject restoration, post-processing. Added here:
**guidance + grounding during guidance only (steps 34–44)** at the three η. Decoded x0 at steps 34, 39, 44 saved for
five predetermined scenes (s02, s06, x04, x07, s10) for A0, AG and AGw; no activations stored. Analysed with study 6's
readings (H, S, R), with the guidance-only window as an additional AG configuration.

### Queue 2 — tiny training gate (cap 1.0 GPU-h)
- Four train scenes (t03a–t06a, or the next eligible 'a' scenes), two tasks (whole-image, background-only), one
  direction each, unmasked.
- Iterations per task: min(200, (0.45 h − evaluation time) / measured s per iteration). Five checkpoints plus the
  start, each evaluated on the four scenes by full sampling.
- **Gate (per task):** some checkpoint has ≥ 3/4 scenes measurable and median added background blur ≥ the starting
  direction's + 1.0 px (or ≥ 1.0 px if the start is unmeasurable). A falling training loss alone does not qualify.
- Queue 3 runs if either task passes. If neither passes (whole-image blur cannot be learned on four scenes), training
  is not scaled and the failure is saved for diagnosis.

### Queue 3 — direction A vs B (cap 3.0 GPU-h; only if queue 2 passes)
- 24 training and 8 validation train-split scenes, scene- and prompt-disjoint (t01/t02 excluded; validation = the
  last prompts). Background-only task at 3 px.
- A: one direction, no spatial restriction. B: one direction, background-masked **in the intervention**. Same
  initialisation, hook, examples, target, optimiser, iteration count: min(1000, (1.25 h − evaluation) / s per iteration).
- Eight checkpoints each, evaluated on the 8 validation scenes; selected checkpoint = most validation joint successes,
  then |median r − 3|, then earlier.

### Queue 4 — development evaluation (cap 1.5 GPU-h)
- Interventions: E (existing direction, same hook and steps as training), EM (E with the background mask), A, B (if
  trained), and matched random controls RE, REM, RA, RB (seeded random direction, scaled to the counterpart's norm,
  same mask setting and strength grid).
- **Strength:** for each of E, EM, A, B, c* = the multiplier in {0.25, 0.5, 1, 2, 4} with the most joint successes on
  the 8 **validation** scenes (ties: |median r − 3|, then closer to 1). Development grid: {0.5c*, c*, 2c*}.
- Round-48 NA-RFM baseline (all steps, NA term) at m 1 and 2, unmasked and with the same background mask.
- If ≥ 0.25 GPU-h remain: grounding (all steps) added to whichever of A / B did better **on validation**, at its c*.
  It is chosen before any development result and is not presented as independent confirmation.
- Queue 1's guidance arms, restoration and post-processing are included in the report.

### Queue 5 — report (CPU, `report57.py`)
Joint success (all 21 in the denominator) per arm; blur vs preservation plot; coverage at every strength; fixed-scene
grids including failures; subject interior vs boundary error; training curves; runtime and peak memory; every skipped
or stopped stage with its reason; x03 within the full set and as a sensitivity analysis.

## Decision tree (reported, not acted on overnight)
| outcome | next action |
|---|---|
| tiny-pair training fails | diagnose the objective or gradient path; do not scale training |
| whole-image blur learned, background-only not | investigate localisation and cross-region effects |
| new direction improves blur but damages subjects | test preservation mechanisms around the stronger intervention |
| masked direction improves the trade-off | confirm on fresh scenes before expanding the model |
| learned and random comparable | reconsider this activation parameterisation or hook |
| explicit guidance benefits from grounding, NA-RFM does not | stronger evidence that the tested steering intervention is the limiting component |

## Pods
Two sequential pod sessions on the same A5000 class (each under the 6 h pod limit): **A** = queues 0, 1, 2; **B** =
queues 3, 4. A shared ledger enforces every cap. Priority if time runs short: queue 1 and the queue 2 gate.
