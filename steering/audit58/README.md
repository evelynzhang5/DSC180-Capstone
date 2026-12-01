# Study 8: objective audit and grounding audit (plan frozen Dec 1, 2026, before any output)

Branch `q2-audit58` (off `q2-steer57`). RTX A5000, home storage, ≤ 1.0 GPU-h. **No training.** A diagnostic of two
failures in study 7, bounded to the tested configurations:
- the training loss fell while delivered blur fell (queue 2);
- the tested grounding adaptation softened the subject with explicit guidance (study 6, queue 1).

Fixed from study 7: the VHook intervention at `mid_block` (steps 17–49, s = 4, w = 0.7), its training loss
(background MSE to the 3 px background-blurred target + subject MSE to the reference, feathered mask; whole-image
variant: MSE to the 3 px whole-image blur), the differentiable continuation from step 17, A5000 references and
regions, study 6's thresholds (A30, validated on A5000 controls), the evaluation (`pres52` + 3 ± 1.33 px).

## Implementation checks (t01a; stop on failure)
1. The audit's guided sampler at η = 0 reproduces the reference exactly (max |Δ| 0).
2. At η = 0.018 it matches `target51.sample` within guided-sampling noise (mean |Δ| ≤ 0.5; study 6 measured 0.19–0.24).
3. The same with grounding on all steps (mean |Δ| ≤ 0.5).

## Part A — objective audit (study 7's four tiny-set scenes t03a–t06a)
1. **Known outputs scored with the training loss** (both tasks, with the background and subject parts separately):
   unchanged reference, exact 3 px background target, exact 3 px whole-image target, partial 1.5 px background
   target, VAE round trip of the reference and of the target (the decoder floor), two damaged images (subject replaced
   by the other seed's; four background tiles replaced), and full-sampling outputs of v0 (the starting direction) and
   of study 7's two final checkpoints. Each is also measured (delivered blur r, preservation).
2. **Background vs subject loss gradients** with respect to v at v0, through the continuation: norms, the ratio
   subject / background, cosines (background–subject, total–each part, background task–whole-image task).
3. **One step along and against the gradient** (unit gradient of the background-task loss, per scene and averaged
   over the four scenes; step 0.1 and 0.3 with ‖v0‖ = 1), then the continuation loss **and** full sampling: loss,
   delivered blur, scene change, preservation.
4. **Continuation vs full sampling** for v0 and the two checkpoints: image difference, loss, delivered blur.

**Readings (pre-stated; descriptive, 4 scenes, no significance tests):**
- **A1, target margin.** The exact target should score lowest. Reported: L(reference) − L(target) (the margin over
  doing nothing), against L(VAE target) − L(target) (what the decoder alone costs). *If the decoder floor is ≥ the
  margin in ≥ 3/4 scenes, the objective cannot separate the target from doing nothing at the precision the generator
  reaches.*
- **A2, which part dominates.** *Subject preservation dominates the update* if the subject-gradient norm exceeds the
  background-gradient norm in ≥ 3/4 scenes; *background matching itself favours a compromise* if not, and the
  descent step (A3) still lowers r.
- **A3, does improving the objective improve the output?** *Misaligned* if in ≥ 3/4 scenes the descent step lowers
  the continuation loss but does not raise delivered blur (Δr ≤ 0 or unmeasurable) at either step size; *aligned* if
  it raises r by ≥ 0.3 px in ≥ 3/4 scenes at some step size. A3 is read on the per-scene gradient; the four-scene mean gradient
  is reported alongside.
- **A4, training–inference mismatch.** *None* if continuation and full sampling differ by max ≤ 2 grey levels and
  their losses by < 1% for every v and scene; otherwise the mismatch is reported per v.

## Part B — grounding audit (21 development scenes, explicit guidance η = 0.018)
Per scene: record the reference's Q/K; run guidance alone (A0), saving the latent state z_k before steps
k ∈ {34, 39, 44}. At each saved state:
- **Immediate effect on identical states:** the CFG x0 prediction at z_k with (a) normal attention, (b) self-grounding
  (Q/K recorded from z_k itself; mathematically equal to (a)), (c) reference grounding (study 5/6's Eq. 11). Measured
  between decoded x0: (c) vs (a) subject interior HF / SSIM / |Δ|, background structure; (b) vs (a) as the numerical
  floor.
- **Accumulation:** continue guided sampling from z_k with (i) no grounding, (ii) grounding at step k only, (iii)
  grounding from k to 49. Final images scored against the reference (interior HF, preservation, r). (i) vs A0 gives the
  guided-sampling noise floor.

**Readings (pre-stated; descriptive):**
- **B1, immediate change.** Median over scenes of the interior-HF log ratio of (c) vs (a) at each k, against (b) vs
  (a). *Immediate* if (c)'s median is below −0.065 (the subject-HF threshold) at some k while (b)'s is within ±0.01.
- **B2, accumulation.** Per scene and k, softening = int_hf(i) − int_hf(·). *Mostly immediate* if the median
  single-step softening is ≥ 50% of the from-k-on softening; *accumulates* if < 50%. Reported per k (does starting
  later in the window soften less?).
- These localise where the change appears for this untrained adaptation at these steps; they do not explain why.

## Outputs
`outputs/audit58/audit58.json` (all numbers), `grad_<scene>.pt` (gradients), `grd/<scene>/` (decoded x0 and finals at
each k). Report: `report58.py` (CPU), frozen with this plan.

## Amendment 1 (Dec 1, 2026, 06:45; no audit output exists)
**What happened.** The first session (06:42–06:44, < 0.02 GPU-h) stopped at the implementation checks: check 1 max
|Δ| 0 (pass); check 3, with grounding, mean 0.033 / max 2 (pass); **check 2 mean 0.525 / max 95 against the 0.5
limit (fail).** The audit's guided sampler is a line-for-line copy of `target51.sample`'s arithmetic, and guided
sampling is not bitwise reproducible run to run (study 3 G2: up to 0.71 mean on x05; study 6: 0.19–0.24 on t01a–t02a).
**Change.** Check 2 also runs `target51.sample` twice in the same session and passes if the audit sampler is within
mean 0.5 **or** within 1.5 × that measured run-to-run noise. Both numbers are reported. Checks 1 and 3 and every audit
reading are unchanged. The failed session's check record is set aside (`audit58_checks_failed.json`) so the new
session reruns all checks.

## Results (RTX A5000, n30, Dec 1, 06:45–07:29; 0.73 GPU-h incl. the failed first session; written after the run): `results/`

**Checks (session 2): pass.** η = 0 reproduces the reference (max 0); audit sampler vs `target51.sample` mean 1.32,
equal to `target51.sample` vs itself in the same session (mean 1.32, max 123), so within the measured noise; with
grounding mean 0.03 (max 1). This session's guided-sampling noise (1.32) is larger than study 6's (0.19–0.24).

### Part A — objective audit (t03a–t06a; descriptive, 4 scenes)
Training loss (background task, ×10⁻³) of known outputs:

| scene | reference (do nothing) | exact 3 px target | partial 1.5 px | VAE round trip of target | damaged: bg tiles / subject swap | generated: start v0 / bg-trained / whole-trained |
|---|---|---|---|---|---|---|
| t03a | 8.05 | 0.25 | 1.81 | 6.65 | 12.2 / 156 | 41.4 / 15.1 / 25.6 |
| t04a | 3.21 | 0.08 | 0.64 | 4.23 | 4.4 / 203 | 10.5 / 3.9 / 6.2 |
| t05a | 2.13 | 0.09 | 0.48 | 1.10 | 14.5 / 148 | 4.1 / 2.5 / 2.3 |
| t06a | 5.99 | 0.15 | 1.37 | 3.47 | 12.8 / 79 | 11.9 / 8.0 / 7.3 |

- **A1 (target margin): the exact target scores lowest in 4/4, and its margin over doing nothing exceeds the decoder
  floor in 3/4** (t04a: floor 4.1 > margin 3.1). By the pre-stated rule the target is separable from doing nothing.
  **But every generated output scores worse than doing nothing** (start v0: 1.9–5.1× the reference's loss; even the
  trained checkpoints are ≥ the reference in 3/4). The blur term (margin 2–8 ×10⁻³) is small next to the scene change
  that any steered generation introduces, so lowering this loss mostly means changing the scene less. This matches
  study 7's queue 2, where scene change fell and blur fell with it.
- **A2: subject preservation dominates the update in 4/4.** Subject-gradient norm / background-gradient norm =
  3.8, 2.6, 6.3, 3.7; cosine between the two parts 0.16–0.57; the magnitude penalty's gradient is negligible
  (2×10⁻⁴). The subject term is averaged over the subject area only, so it weighs far more per pixel than the
  background term.
- **A3 (does a step that lowers the loss raise blur?): mixed (0/4 misaligned, 1/4 aligned).** The finding behind
  this: **a step of 0.1 or 0.3 (relative to ‖v0‖ = 1) along the negative per-scene gradient *raised* the continuation
  loss in 4/4 scenes**; only the four-scene mean gradient at 0.1 lowered it (3/4). Moving against the gradient
  normally lowers the loss, so this needs checking: progressively smaller steps and a verified directional derivative
  were not tested here, so the cause (step size beyond the linear range, or a problem in the gradient path) is not
  established. Steps against the gradient raised the
  loss further and, where measurable, raised blur with more scene change (t05a: +10 px at 0.3, mean |Δ| +4.6).
- **A4: no training–inference mismatch.** For v0 and both checkpoints, the training continuation and full sampling
  produce identical images (max |Δ| 0) and the same delivered blur; losses differ < 0.11% (uint8 rounding).

### Part B — grounding audit (21 development scenes, guidance η 0.018)
| k | immediate, identical state: reference vs normal (interior HF / interior SSIM / bg structure) | self vs normal (mean \|Δ\|) | final interior HF softening: single step / from k on (median) | subject OK: none / single / from k on |
|---|---|---|---|---|
| 34 | 0.00 / 1.00 / 1.00 | 0.16 | 0.001 / **0.70** | 12 / 13 / 1 |
| 39 | +0.26 / 0.43 / 0.67 | 0.09 | 0.002 / **0.53** | 13 / 15 / 1 |
| 44 | −0.00 / 0.52 / 0.71 | 0.06 | 0.003 / **0.24** | 13 / 8 / 6 |

- **B1: no immediate subject softening on identical states** (reading: no immediate change beyond threshold). At
  k = 34 the guided state still equals the reference state (guidance starts at step 34), so reference grounding there
  is self-grounding; this is a property of the design, not a result. At k = 39 and 44 one grounded step **does**
  change the x0 prediction substantially (interior SSIM 0.43–0.52, background structure 0.67–0.71), but not by
  softening (interior HF +0.26 and −0.00).
- **B2: the softening accumulates.** Grounding at a single step leaves the final subject essentially unchanged
  (median softening ≤ 0.003; subject OK as without grounding), while grounding every step from k on softens it (0.70,
  0.53, 0.24 from k = 34, 39, 44) and subject OK falls to 1–6/21. Fewer grounded steps soften less.

### Reading
- **For these four scenes and this continuation, training and full sampling agree exactly** (A4), so the proposed
  continuation mismatch is ruled out here (it does not address the separate LoRA slider failure). The objective
  rewards retreating from a damaging starting intervention: the subject term dominates the update (A2) and the
  starting direction adds more unwanted change than useful blur (A1). That does not show image matching is
  inherently wrong; it may also reflect the limits of the direction being optimised. Steps of 0.1–0.3 against the
  gradient raised the loss (A3); smaller steps and the directional derivative were not tested.
- **Grounding's subject softening builds up over repeated grounded steps**; a single grounded step changes the x0
  prediction but the sampler recovers. This is a stage-2 diagnostic; grounding is not revisited before stage 1 works.
- These readings describe this objective, hook and schedule on four training scenes (A) and this grounding
  adaptation at η 0.018 on 21 development scenes (B); they do not explain why the loss landscape is rough.

### For the one stage-1 follow-up (to be frozen separately; ≤ 3 GPU-h)
Whole-image task only, on these training scenes. What the audit points to, as candidates to freeze, not results:
- *Correction (Dec 1):* an objective on the "change from the reference", ‖(x − ref) − (target − ref)‖², is
  identical to ‖x − target‖² and gives the same gradients; it is not a different objective. The follow-up instead
  removes the separately averaged subject term (whole-image target matching) and reports loss relative to doing
  nothing; any blur-emphasising weighting would be a defined hypothesis with an unweighted comparison;
- small updates with backtracking (accept only updates that lower the actual training loss) and a directional
  derivative check;
- timestep schedules tested separately (e.g. steps 17–49 vs 34–49 vs 0–49), and checkpoints evaluated by full
  sampling, which A4 shows is identical to the training forward pass.
