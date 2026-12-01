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

## Results (RTX A5000, Nov 30 22:45 – Dec 1 00:44, two pods; 1.57 GPU-h of the 8.0 cap; written after the run): `results/`

**Run record.** Pod A: queues 0, 1, 2 (q0 0.02, q1 0.40, q2 0.63 GPU-h). Pod B: queue 3 **skipped (queue 2 gate not
passed)**, queue 4 0.52 GPU-h. No stage crashed; nothing was expanded. Peak memory 11.0 GB.

### Queue 0 — all checks pass
Strength 0 reproduces the reference (max 0); the trainable hook reproduces round 48's SteerHook (max 0) and full
NA-RFM with its noise term (max 0); study 6's A5000 controls kept the A30 thresholds; UNet and VAE frozen (checksums
unchanged, no `requires_grad`); gradients reach v (finite, norm 0.74, all elements nonzero); an update changes v;
9.0 s per training iteration, 8.9 GB peak.

### Queue 1 — grounding during guidance only (steps 34–44) is worse than grounding on all steps
| configuration (21 scenes) | joint success | coverage | on target | subject OK | background OK | median r | median interior HF |
|---|---|---|---|---|---|---|---|
| guidance alone η 0.009 / 0.018 / 0.036 | 11 / 10 / 9 | 19 | 15 / 17 / 17 | 13 / 12 / 13 | 16 / 17 / 16 | 2.55 / 2.78 / 2.81 | +0.10 / +0.10 / +0.08 |
| + grounding, all steps | 0 / 0 / 0 | 21 / 17 / 5 | 4 / 15 / 5 | 1 / 1 / 0 | 21 / 12 / 0 | 1.25 / 2.56 / 3.65 | −0.36 / −0.62 / −0.57 |
| + grounding, steps 34–44 | 0 / 0 / 0 | 15 / 4 / 0 | 9 / 3 / 0 | 1 / 0 / 0 | 13 / 0 / 0 | 1.97 / 3.85 / — | −0.30 / −0.56 / −0.26 |
| guidance + restoration | 14 / 16 / 16 | 19 | 15 / 17 / 17 | 21 | 17 / 18 / 18 | as guidance | 0.00 |
| post-processing | 21 | 21 | 21 | 21 | 21 | 3.04 | 0.00 |

Study 6's readings with the guidance-window version as AG: H no, S yes, R no (matched blur, 12 scenes: subject OK
1 vs 8, p = 0.04, against grounding). x03 changes no reading. Decoded x0 at steps 34 / 39 / 44 for s02, s06, x04, x07,
s10 are saved on DSMLP (`outputs/steer57/q1/<scene>/*_states.npz`) for diagnosis.

### Queue 2 — tiny training gate: **not passed for either task**
Four train scenes (t03a–t06a), 113 iterations per task (set by the measured 9.0 s per iteration), no non-finite steps.
| checkpoint (full 50-step sampling, 4 scenes) | 0 (start) | 22 | 44 | 66 | 88 | 113 |
|---|---|---|---|---|---|---|
| whole-image task: median r (measurable /4) | 1.42 (2) | 1.82 (2) | 1.24 (3) | 0.69 (4) | 0.62 (4) | 0.41 (4) |
| whole-image task: median mean \|Δ\| to reference | 12.0 | 9.8 | 9.8 | 9.7 | 9.9 | 10.3 |
| background task: median r (measurable /4) | 1.42 (2) | 1.67 (2) | 1.32 (2) | 1.27 (2) | 1.11 (3) | 1.02 (3) |
| background task: median mean \|Δ\| | 12.0 | 9.2 | 8.7 | 8.5 | 8.2 | 7.9 |

- The gate needed ≥ 3/4 measurable and median r ≥ start + 1.0 px. The best checkpoint gained 0.4 px with 2/4
  measurable; by the end delivered blur had **fallen** below the start in both tasks.
- What training did learn: **less scene change** (mean |Δ| 12.0 → 7.9–10.3) and more measurable outputs, while the
  training loss fell (noisy, per scene). The direction's norm stayed at 0.995–1.009.
- Per the plan, training was not scaled and queue 3 was skipped. Decision tree: *tiny-pair training fails → diagnose
  the objective or gradient path.*
- **Interpretation (not tested):** the loss is dominated by the scene-matching part (most pixels are background whose
  target differs from the reference only by 3 px blur), so the cheapest descent direction is to change the scene
  less, not to blur. The trajectory before step 17 is fixed, and 113 iterations at lr 5e-5 moved v little.

### Queue 4 — development evaluation of the existing direction, masked and random controls, round-48 NA-RFM
No learned direction (queue 3 skipped), so the optional grounded arm did not run.

**Strength selection was degenerate:** every multiplier had 0/8 validation successes, so selection fell to the
|median r − 3| tie-break over 2–3 measurable validation scenes (E: c* = 2; EM: c* = 4). Reported as such: **these strengths are not validated operating points**; it does
not reflect a controllable setting.

| intervention (steps 17–49 unless noted; 21 scenes) | joint success | coverage | on target | subject OK | background OK | median r | median mean \|Δ\| |
|---|---|---|---|---|---|---|---|
| E existing direction c 1 / 2 / 4 | 0 / 0 / 0 | 7 / 3 / 1 | 1 / 2 / 0 | 6 / 0 / 0 | 2 / 0 / 0 | 1.05 / 2.45 / 4.92 | 13.0 / 18.7 / 21.7 |
| RE random, same norm, c 1 / 2 / 4 | 0 / 0 / 0 | 18 / 11 / 3 | 0 / 2 / 0 | 16 / 8 / 2 | 18 / 7 / 0 | 0.25 / 0.25 / 1.21 | 5.5 / 11.6 / 19.4 |
| EM existing, background-masked, c 2 / 4 / 8 | 1 / 0 / 0 | 9 / 1 / 0 | 3 / 0 / 0 | 7 / 4 / 2 | 3 / 0 / 0 | 0.25 / 1.36 / — | 13.3 / 19.4 / 21.1 |
| REM random, masked, c 2 / 4 / 8 | 0 / 0 / 0 | 13 / 5 / 2 | 1 / 2 / 0 | 14 / 8 / 2 | 10 / 1 / 0 | 0.25 / 0.94 / 2.87 | 7.1 / 13.6 / 20.3 |
| NA-RFM round 48 (all steps, noise term) m 1 / 2 | 0 / 0 | 3 / 0 | 2 / 0 | 0 / 0 | 0 / 0 | 4.28 / — | 29.7 / 39.2 |
| NA-RFM masked m 1 / 2 | 0 / 0 | 2 / 0 | 1 / 0 | 1 / 0 | 1 / 0 | 4.01 / — | 24.2 / 33.3 |

- **No intervention reaches joint success** beyond 1/21 (EM c 2).
- At equal strength the learned direction changes the image more than the norm-matched random one (mean |Δ| 13.0 vs
  5.5 at c 1) and, where measurable, adds more blur; but it does so by redrawing content (`results/grid57_q4.jpg`:
  rock texture, the snowman's scarf, a mailbox appearing in s10), so coverage collapses. At matched *scene change*
  (E c 1 vs RE c 2, |Δ| 13.0 vs 11.6) neither delivers measurable selective blur.
- **Masking at this hook does not provide effective spatial isolation.** EM changes the subject about as much as E
  (interior |Δ| 11.7 vs 13.5 at similar total change). The coarse 8×8 hook and downstream mixing in later layers
  **may explain** this; this run does not isolate their contributions.
- x03: inside the full set above; the sensitivity analysis without it is in `results/report57.json`.

### Reading
- **NA-RFM is not the only bottleneck.** Explicit guidance does not benefit from grounding (study 6 and queue 1), and
  neither does NA-RFM (study 5): grounding softens the subject **in the tested configurations** (this untrained
  adaptation; all attn1 layers; conditional branch; all-step and guidance-window schedules). The decision-tree row
  "guidance benefits, NA-RFM does not" did **not** occur; the tested grounding adaptation harms preservation even
  with a working blur intervention and needs investigation in its own right.
- **Directly training the activation direction on image targets did not learn blur** on four scenes in 113
  iterations; it changed the scene less. **The training loss fell while delivered blur fell**, so this objective is not
  a reliable indicator of successful blur control. Gradients reaching v shows connectivity, not that they encourage the
  intended edit. Larger training runs and learning-rate sweeps are paused until the objective is audited (next
  section).
- **The existing direction and its masked variant remain redraw interventions**; learned vs random differ in how much
  they change the image, not in selective blur.
- Restoration after explicit guidance (16/21) and post-processing (21/21) remain the best development results.

### Next (decided after this run): objective audit and grounding audit, before any further training
**Objective audit** (tiny set, no training):
1. Score known outputs with the training loss: unchanged reference, exact blur target, partially blurred target, a
   damaged image. The exact target should score best; measure its margin over doing nothing.
2. Separate the background and subject losses: values and gradient magnitudes with respect to v. Does subject
   preservation dominate the update, or does background matching itself favour an ineffective compromise?
3. One update in both directions: a small step along and against the gradient, then full sampling; measure loss and
   actual delivered blur. Does improving the objective improve the final output?
4. Short training continuation vs full sampling for the same v: does an effect on the training objective survive,
   vanish or turn into damage in the final image (training–inference mismatch)?

**Grounding audit:** normal attention, self-grounding and reference grounding applied to identical saved states (from
queue 1's saved guided trajectories), to locate whether subject detail changes immediately through the attention
modification or accumulates over later steps.
