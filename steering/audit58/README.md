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

## Amendment 1 (Dec 1, 2026, 06:50; no audit output exists)
**What happened.** The first session (06:42–06:44, < 0.02 GPU-h) stopped at the implementation checks: check 1 max
|Δ| 0 (pass); check 3, with grounding, mean 0.033 / max 2 (pass); **check 2 mean 0.525 / max 95 against the 0.5
limit (fail).** The audit's guided sampler is a line-for-line copy of `target51.sample`'s arithmetic, and guided
sampling is not bitwise reproducible run to run (study 3 G2: up to 0.71 mean on x05; study 6: 0.19–0.24 on t01a–t02a).
**Change.** Check 2 also runs `target51.sample` twice in the same session and passes if the audit sampler is within
mean 0.5 **or** within 1.5 × that measured run-to-run noise. Both numbers are reported. Checks 1 and 3 and every audit
reading are unchanged. The failed session's check record is set aside (`audit58_checks_failed.json`) so the new
session reruns all checks.
