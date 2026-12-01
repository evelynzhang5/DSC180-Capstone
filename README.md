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

Supporting work on *editing existing images* with BokehDiff, not generation-time steering:
- **Blur calibration:** hitting a requested blur rose from 33% to 73% on 21 fresh scenes. Code in
  [bokeh/controller/](bokeh/controller/).
- **Transparent-layer separation:** works on familiar synthetic glass only. Code in
  [bokeh/transparency/](bokeh/transparency/).

## The open issue

We don't know whether steering fails because **the intervention changes scene structure along with blur**, which
would mean a preservation mechanism could help, or because **the learned direction is simply a weak blur
intervention**, which would mean nothing downstream can fix it. The random-direction controls point toward the second.

## Next step

**Study 5 (`q2-ground55`, plan frozen, waiting for a GPU):** add Bokeh Diffusion's grounded self-attention to NA-RFM on
frozen SD 1.5. This is an untrained adaptation of their mechanism.
- **Arms:** unsteered, grounding only, NA-RFM only, NA-RFM + grounding, random direction + grounding.
- **Judged on:** target blur plus preservation over all 21 development scenes.

After that, the open question is how much Bokeh Diffusion's capability depends on fine-tuning. Details are in
[proposal.md](proposal.md).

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
| `q2-ground55` | Study 5: NA-RFM + grounded self-attention | Plan frozen; not yet run |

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
