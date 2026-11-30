# Study 4: a learned blur slider on SD 1.5 (plan frozen Nov 30, 2026, before any output of this round)

Branch `q2-slider54` (off `q2-steer50`, because it reuses round 51's measurement and preservation code).

**Question.** *Can a small learned intervention control background blur during generation, without a supplied
target image, while preserving the generated scene?* Target images are used **for training only**. At evaluation the
generator receives a prompt, initial noise and a control strength.

**Why this is a different mechanism.** NA-RFM learned a direction that separates examples; TFG learned a score that
optimisation exploited (rounds 48–51). A visual Concept Slider trains the generator's own denoising behaviour on
before/after pairs, with the backbone frozen. That does not guarantee preservation. It tests a mechanism we have not
tried.

**Comparisons.** Explicit-target guidance (F3/G2) is a *diagnostic* comparison with more information. Post-processing
is the *practical* comparison. Neither decides whether the slider shows controllability.

**Rules.**
- **Development data:** round 51's 21 reused select/test scenes. The F3 prompts are used. Confirmation uses a new
  prompt set, checked for overlap by `prompts51.overlap_check`.
- **Frozen before running:** configuration is committed before each GPU stage, and stage plans are frozen before
  their outputs exist.
- **Statistics and denominators:** exact tests and Wilson intervals; every eligible scene stays in the denominator
  (unmeasurable or redrawn = failure).
- **Not in this round:** further NA-RFM strength sweeps, another static blur predictor, unchanged latent anchoring,
  refocusing. Refocusing (the negative slider direction, then a separate paired reconstruction test) comes later.

## Method: Concept Sliders, image-pair slider, published recipe
- Code: `rohitgandikota/sliders` at `710c995c` (MIT), `trainscripts/imagesliders/train_lora-scale.py`, unchanged
  except configuration. Backbone `stable-diffusion-v1-5/stable-diffusion-v1-5`, frozen.
- Recipe defaults kept:
  - LoRA rank 4, alpha 1, `noxattn`, network type `c3lier`. *Corrected in amendment 1c:* this attaches the adapter to
    the self-attention projections **and** the ResNet / down- / up-sample convolutions and ResNet time-embedding
    projections (150 modules, 2.9M parameters); cross-attention and the time-embedding MLP stay untouched;
  - AdamW, lr 2e-4 constant, 1000 iterations, batch 1, bf16, DDIM;
  - training timesteps drawn from 1–48 of 50;
  - empty prompts;
  - images resized to 256 × 256 by the script;
  - folders `blur, sharp` with scales `1, -1` (slider +1 = blurred background).
- Known recipe issues, avoided rather than patched: `--stylecheck` and `verbose` crash, so neither is used. Python's
  `random` is unseeded, so training is not bit-reproducible; this is recorded.
- Environment: the pod's existing environment, which differs from the repo's pinned diffusers 0.20.2 / torch 2.0.1
  because home storage cannot hold a second torch install. Any code change this forces is a recorded deviation,
  decided before training output exists.
- **Inference:** our own sampler (DDIM 50, CFG 7.5, 512 px, fp16; the round-51 reference arithmetic). The LoRA
  wrapper's `multiplier` is set per step: s inside the schedule, 0 outside. Strength 0 must reproduce the stored
  reference bit for bit.

## Stage A. Training pairs (scene-disjoint from every evaluation scene; ≤ 0.3 GPU-h): `pairs54.py`
Two data conditions, equal size (63 pairs each):
1. **render:**
   - Source: round 51's 63 eligible *train-split* SD 1.5 scenes (t01a–t36b; prompts disjoint from select/test/F3 by
     construction).
   - Pair: sharp = the stored unsteered image; blurred = `target_of(y, al)`, the 3 px disk on the background composited
     with the feathered subject mask.
   - Known radius by construction.
2. **camedit:**
   - Source: 63 of round 48's 221 eligible CamEdit *train* pairs (`camedit/pairs/<id>_s.png`, `_b.png`), the first 63
     by id with measured background radius r ∈ [2, 6] px.
   - Preparation: centre-cropped to square and resized to 512 (the recipe would otherwise squash the aspect ratio).
   - The focal-plane parameter is **not** a pixel-radius label. The measured r is kept as a description, not used for
     supervision.
- **Audit**, reported before training:
  - per pair, the measured added background blur (round 40 disk fit) and the share of pairs measurable;
  - the near-region blur ratio (CamEdit, from round 48);
  - for render, subject interior identical by construction.
- **Pair exclusions:** a pair is excluded only if unmeasurable or if r falls outside [1, 6]. Counts are reported.
- If fewer than 50 pairs survive in either condition, both conditions are cut to the smaller count.

## Stage B. Training (≤ 1.0 GPU-h in total; two sliders, equal budgets): `train54.sh`
- One slider per data condition: identical recipe, 1000 iterations each.
- **Smoke first** (same pod), all must pass before any scored generation:
  1. a 20-iteration training run completes;
  2. loading the LoRA into our sampler at s = 0 reproduces the stored reference exactly (mean and max |Δ| = 0) on
     train scene t01a;
  3. s = 1 changes the image;
  4. timing.
- Training cost (GPU time) and inference cost (s / image) are logged separately.

## Stage C. Development control test (21 reused dev scenes; ≤ 1.2 GPU-h): `eval54.py`
- **Grid**, per slider:
  - strengths s ∈ {0.5, 1, 2, 4};
  - schedules: all 50 steps, last 25 (steps 25–49), last 16 (steps 34–49);
  - 12 configurations × 21 scenes, plus the s = 0 reference (the stored image).
- **Measured on every output** against its own s = 0 reference (same prompt and seed):
  - added background blur r (independent disk fit) and on target (|r − 3| ≤ 1.33);
  - subject: G1 criterion (interior DINO, HF both sides, SSIM), plus interior and band |Δ|;
  - background layout: G1's blur-matched background structure;
  - coverage: unmeasurable outputs and background-structure failures (redraws) are counted, never dropped.
- **Monotonicity:** per scene and schedule, Spearman ρ of r against s over {0, 0.5, 1, 2, 4}. Unmeasurable outputs
  rank as missing; a scene with fewer than 3 measurable strengths counts as non-monotone.
- **Curves:** preservation (subject OK, background OK) against |r − 3| for each schedule.
- **Calibration and selection (development only), frozen before Stage E:**
  - for each slider and schedule, a strength-to-blur map from linear interpolation of the median r over the grid
    (made monotone by a running maximum);
  - s* = the interpolated strength for median r = 3; if never reached, s* = 4 and the slider is marked "does not reach
    3 px";
  - 21 scenes are generated at each (slider, schedule, s*), 126 more outputs;
  - selection per slider: the schedule with the most successes at s*. Ties go to the smaller |median r − 3|, then to
    the shorter schedule.
  - **Not allowed:** choosing a strength per test image from its own measured result. That would be
    reference-assisted, and is reported only as a labelled diagnostic.
- **Pre-stated reading** (per slider):
  - **controllable:** for the selected schedule, ρ ≥ 0.8 in ≥ 70% of scenes, and the median r at s* is within 1.33 px
    of 3;
  - **preserving:** success (on target and subject OK and background OK) ≥ 50% of the 21 at s*;
  - **does not respond:** median r < 1 px at s = 4 on every schedule.
- **Development comparisons** on the same scenes (already computed): explicit guidance g3 (A0), guidance + restoration
  (A2), post-processing (A3).

## Stage D. Preservation variant (only if a slider is controllable but not preserving; plan frozen separately)
One variant only, chosen from the Stage C failure: either spatially restricted (background-masked application of
the LoRA output) or source-conditioned. Not specified before Stage C reports.

## Stage E. Confirmation (once; frozen after Stage C or D): fresh prompts and seeds
- The selected slider, schedule and s* stay frozen.
- Data: about 36 new prompts with new seeds, overlap-checked against every earlier set.
- Primary: success rate with a Wilson interval, against post-processing on the same scenes, each method compared with
  its own unmodified reference.
- Every outcome category and the strength-to-blur calibration error are reported.

## Budget
**≤ 3.5 GPU-h** in this round's ledger (stage caps: A 0.3, B 1.0, C 1.2, D 0.5, E 0.5). Queue time is excluded.
Incomplete configurations are recorded.

## Amendment 1 (Nov 30, after Stage A and a failed first smoke; before any slider was trained)
**What happened.** Stage A ran: render 60/63 kept (3 unmeasurable), CamEdit cut to 60 for equal size. The first smoke
stopped at import: the pod's diffusers 0.30.3 moved `randn_tensor`. No training step ran. A mentor review then asked
for stronger checks before full training. Changes:

- **Environment substitutions, recorded exactly in `train.json`:**
  - the `randn_tensor` import path (same function);
  - a `wandb` stub (logging off);
  - xformers memory-efficient attention replaced by PyTorch's default kernel if xformers is absent. This can change
    numerics and memory; it is reported, not assumed harmless;
  - the diffusers and torch versions against the pinned 0.20.2 and 2.0.1.

  Adapter attachment is checked against the pinned recipe's expectation: 64 LoRA modules, all on `attn1`
  q/k/v/out, 399,360 parameters at rank 4.
- **Smoke (`smoke54.py`):** the recipe's own loop, in-process, 20 iterations. All of these must pass:
  - every backbone tensor is bit-identical before and after training, and the optimizer holds only LoRA parameters;
  - LoRA gradients are finite every step and nonzero, and parameter updates are finite and nonzero;
  - after training, strength 1 changes the denoiser output;
  - zeroing the LoRA restores the strength-0 output, and reloading the saved file restores the strength-1 output
    exactly;
  - the +1 sign maps to the `blur` folder (from the code);
  - in our sampler, s = 0 reproduces the reference exactly and s = 1 changes it.
- **Empirical sign, after full training** (reported): each slider at s = ±2 on train scenes t01a/t02a/t03a, with
  added blur measured.
- **Pairs after the exact training transform (`check54.py`):** both images of a pair go through the same
  `.resize((256, 256))` call. Measured at 256 px:
  - added background blur (render via stored masks; CamEdit via round 48's disparity rule);
  - subject retention: render interior |Δ|, CamEdit near-region sharpness ratio (round 48's threshold 0.75).

  This is reported, not a gate. The nominal 3 px → 1.5 px is checked, not assumed.
- **Wording:**
  - CamEdit pairs are "pairs derived from real photographs"; the edited targets are not real lens captures;
  - a difference between the two sliders compares **these two training datasets** (domain, blur strength and
    rendering source all differ), not "synthetic vs real";
  - a monotone strength-to-radius relation is an outcome to test; the recipe trains a sharp/blur contrast.
- **Stage C reading adds "no stable mapping":** if the selected schedule fails the monotonicity criterion, or median
  r does not increase across the grid, no calibration curve is fitted and Stage E is not run for that slider. The
  selection rule for strength and window stays as frozen above. Stage E's 0.5 GPU-h stays reserved: Stage C cannot
  draw on it.
- **G2b note (round 51):** p = 0.34 for anchoring vs no anchoring does not establish equivalence; the numeric and
  visual findings stay separate.
- **Amendment 1b (same day, before any training step):** two more setup failures.
  - `pydantic` was missing; the recipe's pinned 2.6.3 is now installed (not a deviation).
  - The recipe hard-codes the SD 1.4 tokenizer, which is not in the offline cache. It is replaced by SD 1.5's
    tokenizer (the same CLIP ViT-L/14 tokenizer; prompts are empty) and recorded in `train.json`.
- **Pair audit at the training resolution (`audit256.json`, before any training):**
  - render: added blur 1.40 px (p10–p90 1.35–1.44) at 256, not the nominal 1.5; the resize softens both images.
    Measurable 53/60 (fewer texture tiles at 256). Subject interior |Δ| 0.
  - CamEdit: 2.30 px (1.44–2.84); measurable 37/60; near-region sharpness ratio median 0.99, 0/60 below round 48's
    0.75. The pairs add background blur while keeping the near region.
- **Amendment 1c (smoke result, before full training):** every functional check passed:
  - backbone bit-identical, optimizer LoRA-only;
  - gradients finite (12,000 hook calls) and nonzero; updates finite and nonzero;
  - strength 1 changes the denoiser output (mean |Δε| 0.008 after 20 steps); zeroing restores strength 0; reload is
    exact;
  - +1 maps to `blur`; in our sampler s = 0 is exact.

  The attachment check failed against **my** expected 64 modules / 399,360 parameters. The adapter has 150 modules /
  2,906,880 parameters: 64 `attn1`, no `attn2`, 86 ResNet / resampler layers. The cause is in the pinned recipe, not
  the environment: `train_lora-scale.py` lines 59–61 do `modules = DEFAULT_TARGET_REPLACE; modules +=
  UNET_TARGET_REPLACE_MODULE_CONV` when the config's network type is `c3lier` (the default), which extends the shared
  list in place. The pinned diffusers 0.20.2 would attach the same 150 modules, because the class names
  ResnetBlock2D / Downsample2D / Upsample2D are unchanged. The expected count is corrected to the recipe's real
  behaviour; the recipe itself is unchanged. The earlier "self-attention only" description was wrong. The smoke is
  rerun with the corrected expectation.

## Stage B result and amendment 2 (Nov 30; before any Stage C output)
- **Training:** both sliders trained, 1000 iterations each (render 497 s, camedit 474 s; stage B 0.29 GPU-h).
  Instrumented smoke passed every check (amendment 1c).
- **Post-training sign check (all steps, s = ±2, train scenes t01a/t02a/t03a): unmeasurable in all 12 cases.**
  - The diagnostic (`diag54.py`, render slider, t01a) found no non-finite values at any step, and computing the
    LoRA branch in fp32 gives the same results, so this is not a numerical failure.
  - All-step application redraws the scene: mean |Δ| to the reference is 14 at s = 0.5 (r = 1.17 px), 36 at 1, 39 at
    2 and 46 at −2. At s ≥ 1 the fox moves or disappears, so background tiles no longer correspond and the disk fit
    is undefined.
  - The ±2 all-step check was too strong to be informative about the sign. The sign is checked in Stage C, where
    r rises with s.
- **Loader fix:** our inference loader now applies the recipe's c3lier target extension explicitly (150 modules,
  asserted). The smoke had passed only because the training module was loaded in the same process.
- **Stage C implementation details fixed now (`eval54.py`, `report54.py`, committed before any output):**
  - Coverage rule for the calibration curve: the median r at a strength is taken over measurable outputs, and a
    strength with fewer than 11/21 measurable ends the curve ("no curve" if that happens at the first strength).
  - Ties in schedule selection go to the shorter schedule (last16 < last25 < all).
  - Outputs saved as JPEG q90 (home storage).
  - Everything else is as frozen in Stage C.

## Stage C. Results (A30, Nov 30, 10:27–11:03; 0.62 GPU-h; written after the run): `outputs/slider54/eval/`

**Primary: no configuration of either slider gives controlled 3 px background blur with the scene preserved.**
Success (on target, subject OK, background OK; 21 development scenes) is 0/21 in 22 of 24 grid configurations and
1/21 in the other two. Round 51 on the same scenes: explicit guidance 10/21, guidance + restoration 15/21,
post-processing 21/21.

| slider / schedule | s = 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|
| render, last 16: median r (measurable / 21); interior \|Δ\| | 0.13 (21); 2.3 | 0.25 (18); 6.0 | 0.53 (7); 13.4 | 0.89 (2); 23.0 |
| render, last 25 | 0.25 (20); 5.2 | 0.90 (9); 10.0 | 0.67 (4); 22.5 | — (0); 36.1 |
| render, all steps | 0.88 (7); 27.0 | 1.96 (2); 51.9 | — (0); 69.3 | — (0); 77.5 |
| camedit, last 16 | 0.13 (21); 2.6 | 0.25 (19); 5.8 | 1.04 (7); 13.6 | 2.37 (1); 27.0 |
| camedit, last 25 | 0.13 (20); 4.5 | 0.48 (12); 9.0 | 1.22 (5); 20.3 | — (0); 38.9 |
| camedit, all steps | 0.96 (9); 19.0 | 1.98 (2); 39.4 | — (0); 64.4 | — (0); 67.6 |

- **Pattern:** as strength rises, the change to the subject interior grows much faster than the measured background
  blur. Measurability collapses (the disk fit fails when the background no longer corresponds) before median r
  reaches 1 px on the late schedules.
  - All-step application redraws the scene at s ≥ 1 (interior |Δ| 39–78).
  - Visually (`camedit/last16`, s01 and x09): s ≤ 2 changes almost nothing; s = 4 turns the whole frame, subject
    included, into a broken, painterly texture. No defocus is visible.
- **Calibration:** on every schedule the curve ends at s ≤ 1 because of the coverage rule, at 0.25–0.48 px. Status
  "does not reach 3 px" (last16, last25) or "no curve" (all steps). s* = 4 for the selected schedule, last16, for
  both sliders. There were no extra s* runs (s* is a grid strength).
- **Frozen readings:**
  - render: not controllable, **no stable mapping**.
  - camedit: the rule returns "controllable", **but only degenerately**. Its |median r at s* − 3| ≤ 1.33 is a median
    over **1 of 21** measurable outputs (2.37 px), and its monotonicity share (81% of scenes with ρ ≥ 0.8) drops
    unmeasurable strengths, so it mostly reflects r rising from 0.13 to 0.25 px at s ≤ 1. It is not preserving
    (0/21).
  - Neither slider meets "does not respond". Reference-assisted (per-scene best grid strength): 0/21 for both.
- **What this shows (scoped: published image-slider recipe, SD 1.5, rank 4, 1000 iterations, 256 px training, 60
  pairs, empty prompts):**
  - Direct paired denoising training learned a global appearance change, not a spatially selective defocus.
  - The adapter receives no information about where the subject or background is, and the training pairs differ
    only in the background, so a background-only edit has to be inferred from content. At these settings it is not.
  - The two data conditions behave alike; this compares these two datasets only, not synthetic vs real.
  - This does not rule out a slider with spatial conditioning, more pairs, training at 512, or a text-anchored
    (prompted) slider.
- **Cost:** training 0.29 GPU-h (about 8 min per slider); evaluation about 3.3 s per image, the same as the unsteered
  sampler. Ledger: A 0.14, B 0.30, C 0.62 GPU-h.

## Conclusion of study 4 (decision Nov 30, after Stage C; Stages D and E not run)
**Both tested sliders failed to produce reliable background blur while preserving the scene. Increasing strength
mainly increased image changes and reduced measurability.**

- **Frozen readings stay in the record:**
  - render: not controllable, no stable mapping;
  - camedit: "controllable" by the frozen rule, not preserving.
- **Why the camedit reading does not justify continuing:**
  - The rule judged controllability **after excluding failures**. Its target condition used a median over 1/21
    measurable outputs, and its monotonicity share ignored unmeasurable strengths.
  - A blur reading from 1/21 scenes, with essentially no joint successes (0/21 at s*), does not establish useful
    control.
  - Stage D (background-restricted variant) and Stage E (confirmation) are therefore **not run**. The label is not
    used to validate the camedit slider.
- **Flaw in the stopping criterion, and the rule for future experiments:** controllability must be judged over **all
  eligible scenes**, with
  - a minimum measurement coverage frozen in advance;
  - joint success (on target **and** subject preserved **and** background preserved) as the criterion.

  Unmeasurable outputs count as failures in every quantity used to decide continuation, not only in the success rate.
  These requirements are frozen before any future run.
- **Cause not isolated.** "The adapter lacks spatial information" is a **hypothesis**, not an established cause. A
  globally applied slider could in principle learn a selective effect. These results do not show why this one did
  not; recipe settings (256 px training, rank, 1000 iterations, 60 pairs, empty prompts) are equally untested
  explanations.
- **Most informative next experiment (new, separately frozen; not a continuation of this round):** a controlled
  comparison of an **unconditioned adapter vs a mask-conditioned adapter**, with training pairs, resolution, training
  budget and evaluation held fixed, so that the only difference is the spatial information. This would test directly
  whether spatial conditioning helps. It needs its own plan, coverage and joint-success criteria frozen before any
  output, and fresh confirmation scenes.

