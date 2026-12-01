# DSC180 Capstone: scene-preserving blur control with diffusion

**Goal.** Generate an image with Stable Diffusion 1.5, then get *the same image*, with the same subject, objects and
layout, but with a requested amount of extra background blur (our running target: **3 px** of added lens-disk blur).
Success means the blur reaches the target **and** the subject and background are preserved. A blurrier-looking image
on its own is not success. Every method is compared with simply blurring the background of the finished image
("post-processing").

Research proposal: [proposal.md](proposal.md).

## The problem in one paragraph

Blur and scene preservation keep pulling against each other. Interventions inside the model (learned activation
directions, learned sliders) change texture or content before they produce enough defocus. Learned blur predictors
recognise blur accurately, but their gradients can be satisfied by texture changes instead of real defocus. Guiding
toward an explicit blurred target works sometimes, but still changes the subject. Nothing tested so far beats
post-processing.

### The dilemma in pictures

Round 48 (10 development scenes, `q2-pareto48`) shows it most clearly. Every steering setting failed in one of two
ways:
- **Scene kept, too little blur.** Steering only in the last third of the steps kept the scene (10/10 for the best
  NA-RFM setting) but added about 1 px of background blur instead of 3 (0/10 on target).
- **Blur only by redrawing the scene.** Steering on every step removed background detail by generating a different
  picture: the dog is reframed, the cat changes pose, the old man becomes a different person (0/10 preserved).

![Round 48 steering examples](figures/round48_steering_grid.jpg)

*Each row is one prompt and seed. Columns, left to right: the unsteered image; NA-RFM and TFG guidance in the last
third of the steps; NA-RFM and TFG on all steps; SD + BokehDiff, which edits the finished image. Under each image,
`r` is the added background blur in px (target 3, `n/a` = could not be measured against the reference), `sc` is scene
change against the reference, and `P` marks an image that passed the preservation check.*

![Blur accuracy and background detail vs scene change](figures/round48_tradeoff.png)

*Each point is one configuration; lower-left is better. Late-step steering stays low on scene change (about
0.05–0.12) but misses the target by about 2 px. Early and all-step steering removes background detail only with scene
change of 0.4–0.57. No steering setting approaches BokehDiff (green). Post-hoc blur (black) scores zero scene change by
construction, because the measure compares against the same reference it was made from, so it is an upper anchor
rather than a competitor.*

## What we have tested

All on SD 1.5, 512 px, DDIM 50, fixed prompts and seeds. These are separate experiments with different scenes and
criteria, not one ranking.

| Approach | Result | Branch |
|---|---|---|
| NA-RFM activation steering (directions from CamEdit sharp/blurred pairs; layers, strengths, timing) | No preserved, controlled blur: late steering keeps the scene but adds about 1 px; early steering redraws the scene | `q2-pareto48`, `q2-night49` |
| Learned vs random direction, matched on output change | No blur-specific advantage; 0/27 useful edits | `q2-steer50` |
| Guidance from a learned blur predictor (TFG, retrained reference-conditioned predictors) | Accurate predictions, unusable gradients: 4/55 successful ascents | `q2-pareto48`, `q2-steer50` |
| Explicit-target guidance (guide toward the post-processed image) | Feasible: 15/32 fresh scenes under the repaired criterion (20/32 under the old one); post-processing 32/32 | `q2-steer50` |
| Keeping the subject during sampling vs restoring it afterwards (21 dev scenes) | Guidance alone 10/21, latent anchoring 3/21, restoring the subject afterwards 15/21, post-processing 21/21 | `q2-steer50` |
| Learned blur sliders (Concept Sliders LoRA, two training sets) | Almost no joint successes; stronger sliders change the whole image | `q2-slider54` |
| NA-RFM + grounded self-attention (untrained adaptation of Bokeh Diffusion's grounding on frozen SD 1.5; development experiment, 21 scenes) | Grounding keeps the background layout (background preserved 19–20/21 vs 0/21 without it), but blur stays at about 1.1–1.3 px and the subject softens: 0/21 meet all three requirements in every setting. No statistically significant blur-specific advantage over matched random directions | `q2-ground55` |
| Explicit-target guidance + grounding (same untrained grounding adaptation; development experiment, 21 scenes, A5000) | Grounding makes guidance worse in the tested configurations: guidance alone 9–11/21, with grounding 0/21 at every strength (all steps, or guidance steps only). At matched blur the subject is preserved less often (0 vs 10 discordant scenes, p = 0.002) and its fine detail drops. Restoring the subject afterwards stays best among guided methods (16/21) | `q2-ground56`, `q2-steer57` |
| Training the activation direction directly on image targets (4 train scenes, frozen generator) | Gate not passed: training loss fell while delivered blur also fell (1.4 → 0.4–1.0 px); the direction learned to change the scene less | `q2-steer57` |
| Existing direction with a background mask in the hook, matched random controls (21 scenes) | At most 1/21 joint success; masking did not keep the change out of the subject; no strength had any validation success, so the selected strengths are not validated operating points | `q2-steer57` |
| Final feasibility test: whole-image blur learned through the same activation parameterisation (4 training scenes; whole-image target matching, checked small steps, two initialisations, three timestep schedules; ≤ 3 GPU-h) | No arm met the frozen criterion (median delivered blur ≥ 2 px with ≥ 3/4 scenes measurable and preserved). Training loss fell below doing nothing, but delivered blur reached at most 1.08 px with ≥ 3/4 scenes measurable (1.66 px on 2/4, with 0/4 preserved, when steering from step 0). Stopping rule applied | `q2-blur59` |
| Output-constrained RFM steering, step 1: validated preservation measure, then a free per-scene edit at the same hook as a feasibility upper bound (selective background blur, 4 training scenes) | Preservation measure validated (reference 12/12 preserved; background-only blur 1–5 px 60/60; whole-image blur and different-seed images 0/12). No per-scene edit succeeded (0/4; at most 1.20 px delivered while the loss fell below doing nothing), so the RFM-constrained parts (Jacobian protection, RFM subspace) were not run under the frozen gate; a finite local search, not an exhaustive bound | `q2-rfm510` |
| Subject-protected projection of the existing RFM direction (remove the directions that most change the subject; steps 17–49; gated pilot on 4 scenes) | Stopped at the pilot: the latent-region projection (rank 32) kept 99.9% of the direction but removed only 13–27% of its immediate effect on decoded subject pixels (needed ≥ 50%). The decoded-pixel version was too costly (≈ 3.9 GPU-h). Blur under protection was not evaluated | `q2-proj511` |

Supporting work on *editing existing images* with BokehDiff, not generation-time steering:
- **Blur calibration:** hitting a requested blur rose from 33% to 73% on 21 fresh scenes. Code in
  [bokeh/controller/](bokeh/controller/).
- **Transparent-layer separation:** works on familiar synthetic glass only. Code in
  [bokeh/transparency/](bokeh/transparency/).

## The open issue

**NA-RFM is not the only bottleneck.** Studies 5–11 (development experiments; bounded to the tested configurations):

| Finding | What it establishes |
|---|---|
| Grounding also worsens explicit guidance | The tested grounding adaptation harms preservation even with a working blur intervention |
| Training loss falls while delivered blur falls | The training objective is not a reliable indicator of successful blur control |
| Background-masked steering still changes subjects | Masking at this hook does not provide effective spatial isolation (the coarse 8×8 hook and downstream mixing may explain this; not isolated) |
| Strength selection has no successful candidates | The selected strength is not a validated operating point |
| Study 10: a separate edit per scene, on the selective task, also lowers the loss without delivering blur | The failure is not specific to sharing one edit across scenes; local search at this hook with this objective stays at ≤ 1.2 px |
| Study 11: low-rank subject protection at this hook does not hold even locally | The RFM direction's effect on the decoded subject is not concentrated in a few latent subject-sensitive directions (tested: latent region, rank ≤ 32) |
| Study 9: checked descent on whole-image target matching still does not deliver blur | Lowering this training loss through this hook mostly reduces unwanted scene change rather than adding blur (tested parameterisation and schedules only) |

None of this tests Bokeh Diffusion's trained model: grounding here is an untrained adaptation on frozen SD 1.5.

## Next step

**Next milestone (deliberately small): on a few training scenes, produce actual whole-image blur through a learned
intervention, without redrawing the scene.** Until that works, adding masks, grounding or more training data combines
unresolved problems. Larger training runs and learning-rate sweeps are paused.

| Stage | Goal | Work | Starts when |
|---|---|---|---|
| 1. Effective blur control | Whole-image blur from a learned activation intervention on a few training scenes, scene not redrawn | Objective and sampling audit (study 8, `q2-audit58`) and the one bounded follow-up (study 9, `q2-blur59`): **not achieved; stopping rule applied** | done |
| 2. Selective control | Background-only blur with the subject preserved | Add spatial restriction and test subject preservation; only then revisit grounding or a finer-resolution intervention | stage 1 works |
| 3. Useful generalisation | Control on fresh scenes and at several requested blur levels | Confirmation against NA-RFM, matched random directions, explicit guidance, final subject restoration and post-processing | stage 2 works |

**Stopping rule for stage 1.** The audit is bounded: study 8, then **one** follow-up study on the training scenes
(revised objective, checkpoints and timestep schedules tested separately), with its plan, grid and GPU cap (≤ 3 GPU-h)
frozen before it runs. If that still cannot produce whole-image blur on the training scenes, **stop scaling this
activation intervention.** The project then contributes by explaining the failure (what the objective, the sampling
path and the hook do and do not allow) and by improving the BokehDiff applications (blur calibration, transparent-layer
separation).

**Study 8 (`q2-audit58`, done; 4 training scenes for the objective, 21 development scenes for grounding):**
- **No training–inference mismatch here:** for these four scenes and this continuation, training and full sampling
  give identical images (this does not address the separate LoRA slider failure).
- **The objective rewards retreating from a damaging start:** the subject term dominates the update (gradient
  2.6–6.3× the background term's in 4/4 scenes), and the starting direction adds more unwanted change than useful
  blur, so every steered output scores worse than doing nothing. This may also reflect the limits of the direction
  being optimised, not only the objective. Steps of 0.1–0.3·‖v‖ against the gradient raised the loss; smaller steps
  and the directional derivative were not tested.
- **Repeated grounding accumulates damage in the tested setup:** a single grounded step changes the prediction but
  the sampler recovers; grounding every later step softens the subject. Grounding stays out of stage 1.

**Study 9 (`q2-blur59`, done; 4 training scenes, A5000, 3.0 GPU-h): the final feasibility test of this activation
parameterisation.** Whole-image target matching (no separate subject term), the existing direction vs a
zero-initialised intervention, backtracked updates accepted only if the training loss falls, success judged under full
sampling.
- **No arm met the frozen criterion** (median delivered blur ≥ 2 px, ≥ 3/4 scenes measurable and preserved).
- **Descent worked; blur did not follow.** Directional-derivative checks agreed with the gradient for the existing
  direction, and the training loss fell below doing nothing, yet delivered blur reached at most 1.08 px (steps 34–49)
  and *fell* from 1.43 to 0.61 px in the 17–49 arm. Steering from step 0 reached 1.66 px on the 2 measurable scenes
  with 0/4 preserved, and was cut off by the GPU cap after 18 updates.
- **The zero-initialised arm barely moved:** at v = 0 the measured slope disagreed in sign with the gradient, so only
  tiny steps were accepted (final size 1.5% of the existing direction). It shows step-size limits, not the ceiling of
  a zero start.
- Transfer to separate scenes was not run (GPU cap reached).

**Outcome: the stopping rule applies.** We stop scaling this activation intervention (mid_block hook, this
parameterisation and objective, the tested schedules and budgets). This does not rule out activation steering at other
hooks or resolutions, other objectives, or larger budgets. The project now contributes by explaining the failure
(studies 5–9: what the objective, the sampling path and the hook do and do not allow) and by improving the BokehDiff
applications (blur calibration, transparent-layer separation).

**Study 10 (`q2-rfm510`, done; 1.5 GPU-h): output-constrained RFM steering, gated.** Proposed after study 9:
RFM may hold blur information that has to be separated from scene-changing directions (subject-protected directions
via the model's Jacobian; scene-specific combinations of RFM eigenvectors).
- **Part A passed:** a preservation measure scored against the reference now separates selective background blur
  (preserved 60/60 at 1–5 px, blur estimated within 0.2 px) from subject blur and from a different image (0/12 each).
- **Part B (the gate) failed:** a free edit chosen separately for each training scene, at the same `mid_block` hook,
  succeeded on 0/4 scenes. Training loss fell to 0.5–0.8× doing nothing, but delivered blur stayed ≤ 1.2 px; late
  steps (34–49) kept the scene with about 1 px, earlier steps (17–49) softened the subject.
- **Part C was not run** (frozen gate). Part B was a finite local search (edits moved ≤ 2 units from the starting
  direction), not an exhaustive upper bound, so it does not show that a fixed subject-protected RFM direction would
  fail; other objectives, hooks and larger budgets were also not tested.

**Study 11 (`q2-proj511`, done; 0.3 GPU-h): subject-protected projection of the existing RFM direction.** Question:
does removing subject-sensitive components improve the blur–preservation trade-off beyond simply weakening the edit?
Paired controls (norm-matched original, projected random) were frozen per rank, with comparable blur defined in
advance and fresh evaluation scenes.
- **Stopped at the pilot (frozen prerequisite failed):** the latent-region projection kept 99.8–99.9% of the
  direction's norm but removed only 13–27% of its immediate effect on decoded subject pixels at rank 32 (7–15% at
  rank 8); ≥ 50% was required in 3/4 scenes (0/4). A decoded-pixel basis would have cost ≈ 3.9 GPU-h (cap 2.0).
- **Reading:** in this configuration the protection itself did not hold, so blur retention and RFM specificity were
  not evaluated. Not tested: a decoded-pixel basis, higher ranks, other hooks.

Restoring the subject after explicit guidance (16/21) and post-processing (21/21) remain the best development results.

## Branches

Each branch has its own README with the frozen plan, any amendments, full results and the commands to run it.

| Branch | What it is | Status |
|---|---|---|
| `main` | This overview, the proposal, earlier SD steering code (`steering/sd_dof*`), BokehDiff tools (`bokeh/`), docs | — |
| `q2-pareto48` | Round 48: NA-RFM vs TFG vs BokehDiff, blur vs scene change on SD 1.5 | Done: no steering advantage |
| `q2-night49` | Round 49: does the learned direction cause blur? Component ablation, layer sweep | Done: no learned response beyond random |
| `q2-glass49` | Inventory of real glass scenes in RealBokeh for a transparency test | Paused |
| `q2-steer50` | Round 50 (intervention components) and study 3 (predictor audit, explicit-target guidance, preservation criterion, subject anchoring) | Done |
| `q2-slider54` | Study 4: learned blur sliders (Concept Sliders) | Done: fails |
| `q2-ground55` | Study 5: NA-RFM + grounded self-attention (untrained adaptation; development experiment) | Done: layout kept, no selective background blur |
| `q2-ground56` | Study 6: explicit-target guidance + grounding (development experiment) | Done: grounding worsens guidance in the tested configurations |
| `q2-steer57` | Study 7: overnight queue: guidance-window grounding, tiny training gate, masked steering, random controls | Done: training gate failed; masking did not isolate; training paused |
| `q2-audit58` | Study 8: objective audit and grounding audit (no training) | Done: objective dominated by subject term and scene change; no sampling mismatch; grounding softening accumulates |
| `q2-blur59` | Study 9: final stage-1 feasibility test (whole-image target matching, checked descent, schedules) | Done: no arm met the criterion; stopping rule applied |
| `q2-rfm510` | Study 10: output-constrained RFM steering (preservation validation, per-scene feasibility gate, RFM-constrained edits) | Done: measure validated; gate failed (0/4); RFM-constrained parts not run |
| `q2-proj511` | Study 11: subject-protected projection of the RFM direction (gated pilot, paired controls) | Done: stopped at the pilot; latent-region protection did not hold for the decoded subject |

Earlier rounds, before round 48, live in the previous repository, `dsc180-diffusion-steering`, one branch per round.
A summary is in [docs/findings.md](docs/findings.md).

## Getting started

- **Read first:** [docs/working.md](docs/working.md), which covers pitfalls (read these before writing new code), how
  to run things, conventions, and which data is still untouched.
- **Cluster setup:** [docs/dsmlp.md](docs/dsmlp.md). **BokehDiff setup:** [docs/bokehdiff.md](docs/bokehdiff.md).
- **NA-RFM checkpoints:** round 48's directions and noise-alignment filters are a public release,
  [`narfm-r48`](https://github.com/evelynzhang5/DSC180-Capstone/releases/tag/narfm-r48), under CC BY-NC 4.0 because
  they are derived from CamEdit50K. Put both files in `outputs/pareto48L/narfm/`.
- **What isn't in git:** `outputs/` is gitignored. Images, latents and other checkpoints stay on DSMLP; small result
  files are force-added into each round's folder.
