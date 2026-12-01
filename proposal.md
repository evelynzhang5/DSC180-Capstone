# Proposed project: Scene-Preserving Blur Control through Diffusion Steering

## Research question

> **Can reference-based attention preserve scene structure while activation steering controls background blur, and
> how much does this capability depend on fine-tuning?**

The desired output keeps the same subject, objects and layout, with a controllable change in background defocus. We
will evaluate both **requested blur attainment** and **preservation**, rather than treating a blurrier-looking image as
success.

## Motivation

Our experiments suggest that blur control and scene preservation are difficult to achieve together:
- Learned directions and sliders often change texture or content before producing sufficient defocus.
- A learned blur predictor can recognise blur accurately, yet provide gradients that raise its score without creating
  the intended change.
- Explicit-image guidance showed that blur can be introduced during sampling, but preservation remained imperfect.
- Restoring subject latents during sampling did not outperform restoring the subject's pixels afterwards.

Qingsong's suggestion gives a specific hypothesis: **reference-based attention may constrain scene structure while a
separate intervention changes blur.** Bokeh Diffusion motivates this separation, but it uses its grounded attention
during paired training. Two questions remain open:
- Does the mechanism transfer to a frozen model?
- Can activation steering replace Bokeh Diffusion's learned blur conditioning?

## What we have done

Most generation experiments used SD 1.5, 512 × 512 images, 50 DDIM steps, fixed prompts and initial noise, and a
target of **3 px added background blur**.

| Experiment | What we tested | Main finding |
|---|---|---|
| **NA-RFM activation steering** | Directions learned from same-scene sharp/blurred CamEdit pairs (321 usable pairs; 221 used for training); several layers, strengths, timing windows and component controls | No reliable preserved blur control in the tested configurations |
| **Matched-output random controls** | Learned encoder direction vs random directions calibrated to a similar immediate output change | No blur-specific advantage established; **0/27 useful edits** |
| **Predictor-based guidance** | Blur prediction, gradient guidance, and retrained reference-conditioned predictors | Accurate static prediction did not give effective gradients; the selected predictor achieved **4/55 successful latent ascents** |
| **Explicit-target guidance** | Guidance toward a constructed, background-blurred version of the unsteered image | Feasible on fresh scenes: **20/32** under the original criterion, **15/32** under the repaired criterion |
| **Subject preservation** | Guidance alone, latent anchoring, final subject restoration, and post-processing | On 21 development scenes: **10/21, 3/21, 15/21 and 21/21** respectively |
| **Two learned blur sliders** | Sliders trained on rendered pairs and on CamEdit pairs, across strengths and schedules | Almost no joint successes; stronger edits increasingly changed subject texture and scene content |

These are separate experiments with different inputs and evaluation stages, **not a single numerical ranking**.

### The trade-off we keep hitting

Round 48 (10 development scenes, branch `q2-pareto48`) shows the problem most directly. Every steering configuration
we tried fell into one of two failures:
- **Scene kept, too little blur.** Steering only in the last third of the steps preserved the scene (10/10 at
  NA-RFM m 0.5) but added about 1 px of background blur instead of 3 (0/10 on target).
- **Blur by redrawing the scene.** Steering on every step reduced background detail, but by generating a different
  picture: the dog is reframed, the cat changes pose, the old man becomes a different person. 0/10 were preserved,
  and the blur could not even be measured against the reference.

![Round 48 steering examples](figures/round48_steering_grid.jpg)

*Each row is one prompt and seed. Columns: the unsteered image; NA-RFM and TFG guidance in the last third of the
steps; NA-RFM and TFG on all steps; SD + BokehDiff, which edits the finished image. Under each image, `r` is the
added background blur in px (target 3), `sc` is scene change against the reference, and `P` marks an image that
passed the preservation check.*

![Blur accuracy and background detail vs scene change](figures/round48_tradeoff.png)

*Each point is one configuration; lower-left is better. Late-step configurations stay low (scene change about
0.05–0.12) but miss the target by about 2 px. Early and all-step configurations remove background detail only with
scene change of 0.4–0.57. No steering configuration approaches BokehDiff (green). Post-hoc blur (black) has zero scene
change by construction, because it is built from the same reference the measure compares against, so it is an upper
anchor rather than a competitor.*

At the all-steps setting, a random direction of the same size responded as often as the learned one (8/10 vs 7/10)
with less scene change. That random arm kept the learned noise-alignment term, so it shows only that the learned
direction added nothing given that term.

We also improved BokehDiff's blur calibration and investigated transparent-layer separation. That is supporting work
on editing existing images, not evidence about generation-time steering.

## Our current hypothesis

> **Some steering failures arise because the intervention changes scene structure along with appearance.
> Reference-based attention may reduce those unwanted changes without eliminating the blur response.**

This is not yet established. Our random-control results also suggest the tested direction may itself be a weak blur
intervention. Grounding could therefore preserve the image simply by suppressing all change.

## What we will test next

First, implement Bokeh Diffusion's grounded-attention rule on the existing frozen SD setup. The rule takes queries
from the reference, concatenates the reference and edited keys, and uses the edited values. This is an **untrained
adaptation**, not a reproduction of their trained model.

Then run a small, predefined development comparison (study 5, branch `q2-ground55`):

| Arm | Purpose |
|---|---|
| Unsteered reference | Baseline |
| Grounded attention only | Detect changes caused by grounding itself |
| NA-RFM only | Existing steering baseline |
| **NA-RFM + grounded attention** | Test preservation without losing blur |
| Random-direction steering + grounding | Test whether any improvement is specific to the learned intervention |

Keep the backbone, sampler update, prompts, seeds and learned direction fixed. Verify self-grounding and zero-edit
controls before scoring.

Two follow-ups, added only if needed rather than expanding the first experiment into a large sweep:
- A small **explicit-target guidance plus grounding** comparison, to tell a preservation failure apart from a weak
  NA-RFM blur signal.
- PnP-style attention preservation.

## Evaluation and decisions

The primary outcome is **target blur reached and subject and background preserved**, over all eligible scenes, with
unmeasurable outputs counted as failures. We will also report blur error, scene change, subject texture, boundary
artifacts, measurability, a visual review, and the cost of generating the reference.

| Outcome | Reading |
|---|---|
| Preservation improves while useful blur remains | Freeze the configuration and confirm on fresh scenes |
| Both scene change and blur decrease | Grounding suppresses the intervention; this is not successful control |
| Explicit guidance benefits but NA-RFM does not | Investigate the blur intervention before adding more preservation mechanisms |
| Learned and random directions remain comparable | No blur-specific steering benefit is established |

After this test, investigate the role of fine-tuning through matched ablations where compatible weights are available.
Using a trained model successfully would not, on its own, show that training can be replaced.

## Potential contribution

The contribution would be evidence about **which reference information preserves structure without preventing
defocus, and when training is necessary**. A successful method could combine lightweight steering with attention-based
preservation; a negative result could identify precisely where that combination stops working.

We should not yet claim novelty or an advantage over post-processing:
- Our current masked-blur target is itself constructed by post-processing.
- Claims about realistic bokeh, glass or refocusing would need a separate evaluation with independent optical
  targets.
