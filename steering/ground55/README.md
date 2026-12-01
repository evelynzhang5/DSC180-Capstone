# Study 5: can attention grounding rescue NA-RFM steering? (plan frozen Nov 30, 2026, before any output)

Branch `q2-ground55` (off `q2-slider54`). Slider training is paused until this comparison reports.

**Question.** Can attention grounding rescue the tested steering intervention? Specifically, does separating
scene preservation (grounded self-attention) from blur control (NA-RFM) keep the scene while allowing blur?

**Origin.** The idea is Qingsong Wang's, after study 4: borrow Bokeh Diffusion's grounded self-attention (Fortes et
al., arXiv 2503.08434v4, Sec. 3.4.1, Eq. 11) and pair it with NA-RFM. Their second question, what Bokeh Diffusion's
fine-tuning does and whether something simpler could replace it, comes after this experiment.

**This is an untrained adaptation of their attention mechanism.**
- Bokeh Diffusion fine-tunes its backbone with grounding in the training loop. They released only a FLUX adapter: no
  SD 1.5 weights or code. Their SD 1.5 results also used community SD 1.5 checkpoints.
- Here the mechanism is applied at inference on frozen SD 1.5 with no training.
- A failure here does **not** disprove their trained method.

## Fixed (unchanged from round 48's NA-RFM)
- **Backbone and sampler:** SD 1.5, DDIM 50, CFG 7.5, 512 px; `common48.SD.sample`'s arithmetic. The NA-RFM update
  is upstream's recompute form and stays unchanged (study 3's TFG form is **not** used: one change at a time).
- **NA-RFM components:**
  - mid_block direction (`pareto48L/narfm/directions.pt`), hook w = 0.7, x0-level s = 4m;
  - noise alignment γ = γ0·m with round 48's γ0 and filters;
  - steering on all 50 steps. This is round 48's responsive configuration: it produced blur in 7/10 scenes but
    redrew all of them.
- **Random control:** round 48's seeded random direction (seed 777, same norm), with everything else identical,
  **including the learned noise-alignment term**. So random vs learned tests the activation direction given that
  term (round 48 caveat).
- **Scenes:** the 21 reused development scenes (round 51 select + test: s01–s10, x01–x05, x07–x12), with their
  prompts and seeds. Fresh scenes are reserved for confirmation.

## Grounded self-attention (adaptation of Eq. 11)
- In every UNet self-attention (`attn1`, 16 layers), for grounded calls:
  out = Attention(Q_ref, [K_edit, K_ref], [V_edit, V_edit]). Standard scaled-dot-product attention, no mask.
  Q_ref and K_ref are the reference run's projections at the **same layer and step**.
- **Reference:** the unsteered generation (same prompt and seed). Its conditional-branch Q and K are recorded at every
  attn1 layer and step, then reused; the paper instead runs the pivot in the same batch from the same noise, which is
  equivalent because the reference is deterministic.
- **Which calls are grounded:** the conditional (prompt) branches only: the CFG conditional call and NA-RFM's hooked
  and unhooked conditional calls. The unconditional branch stays ungrounded, as in the released FLUX code (grounding
  in the positive branch only). Cross-attention is untouched.
- **Layers:** all `attn1`. The paper does not state its SD 1.5 layers; this choice is ours.

## Implementation checks (train scenes t01a, t01b, t02a; must pass before any scored generation)
1. With the processors installed and grounding off, the reference reproduces the stored image exactly.
2. Recording Q and K does not change the output (exact).
3. **Self-grounding:** the unsteered run grounded to its own recorded Q/K for all 50 steps reproduces the reference
   within tolerance: mean |Δ| ≤ 0.5 grey levels; max reported. Attention(Q, [K, K], [V, V]) = Attention(Q, K, V)
   mathematically, so any difference is numerical.
4. NA-RFM with the processors installed and grounding off equals round 48's `SD.sample` exactly.

## Arms (21 scenes each)
| arm | configurations | purpose |
|---|---|---|
| reference | — | unsteered, regenerated in recording mode (must equal the stored image) |
| G only | grounding window W60 (steps 0–29, the paper's 60% default) and Wall (0–49) | does grounding itself change the image (= self-grounding) |
| N | NA-RFM, m ∈ {1, 2} | existing steering baseline |
| **N + G** | m ∈ {1, 2} × {W60, Wall} | does grounding preserve the scene while allowing blur |
| R + G | random direction, m ∈ {1, 2} × {W60, Wall} | is any benefit specific to the learned direction |

That is 12 scored outputs per scene. The grid is fixed; no tuning.

## Measurement (round 51 G1 criterion, unchanged thresholds)
- Every output is scored against its scene's reference:
  - added background blur r (disk fit);
  - on target, |r − 3| ≤ 1.33;
  - subject preserved (interior DINO / HF / SSIM);
  - background preserved (blur-matched structure);
  - interior and band |Δ|.
- **Joint success** = on target and subject preserved and background preserved.
- Every scene is in every denominator: an unmeasurable output counts as a failure, and as "not on target" in every
  count used for a decision.

## Decision rule (frozen; judged over all 21 eligible scenes)
For each N + G configuration:
- **coverage** = measurable outputs / 21;
- **joint success** with a Wilson 95% interval.

Readings:
- **R1 (preservation improves and useful blur remains → freeze and confirm on fresh scenes):** some N + G
  configuration with coverage ≥ 15/21, joint success ≥ 11/21, and more joint successes than N at the same m (exact
  McNemar p < 0.05).
  - If several qualify: most joint successes; ties → smaller |median r − 3|, then smaller m, then W60.
  - Confirmation is a separate frozen round on fresh prompts and seeds.
- **R2 (grounding suppresses the edit):** an N + G configuration with subject and background preserved in ≥ 15/21,
  but on target ≤ 3/21 and median r < 1 px over measurable outputs.
- **R3 (no blur-specific benefit):** at each (m, window), N + G vs R + G joint success and on-target counts, exact
  McNemar. p ≥ 0.05 on both means no blur-specific benefit is established.
  - R1 can hold without R3 failing. The conclusion would then say that grounding helps the intervention but the
    learned direction is not shown to matter.
- **Otherwise:** grounding does not rescue NA-RFM in this untrained adaptation.

Also reported:
- G only: mean |Δ| to the reference, and success. It should be ≈ reference.
- Median r and preservation counts per arm.

## Budget and cost
- ≤ 1.0 GPU-h (ledger `outputs/ground55/ledger.json`), covering checks, recording, generation and scoring
  (estimate ≈ 0.65). Incomplete configurations are recorded.
- Inference cost per image is reported: grounding adds Q/K storage, about 2.3 GB of GPU memory per scene, and the
  extra attention.

## Amendment 1 (Nov 30, 2026, ~20:10, before any output): GTX 1080 Ti

**Why.** The A30 pod (`-v a30 -l gpu-class=medium`) sat Pending for about 7.5 h: "0/39 nodes are available" on every
scheduling attempt. The user chose to run on a GTX 1080 Ti (11 GB) instead. Nothing had run, so no output informs any
change below.

**Changes.**
1. **GPU and storage:** GTX 1080 Ti, course workspace (`-W DSC180A_FA26_001 -v 1080ti`). Code, `outputs/steer51/d`
   and `outputs/pareto48L` are copied from home storage to the workspace; the workspace model cache already holds SD
   1.5, DINOv2, CLIPSeg and Depth Anything. The GPU name is recorded per scene.
2. **Reference Q/K storage:** kept in pinned CPU memory and copied to the GPU at each grounded call (`G55_STORE=cpu`),
   because ~2.3 GB per scene on top of NA-RFM may not fit in 11 GB. A device copy is exact, so the arithmetic is
   unchanged. Cost: ~140 MB per step of host-to-device transfer, about a second per image.
3. **Scoring reference:** every output is scored against the reference regenerated **on the same GPU in the same run**
   (the recording run), not the stored A30 image. On the planned A30 the two were required to be identical, so this
   keeps the plan's intent (scene change caused by the intervention, not by the GPU). Scene regions and alignment still
   come from the stored scene data.
4. **Check 1 becomes cross-GPU:** the reference regenerated on the 1080 Ti must match the stored A30 image within
   mean |Δ| ≤ 2.0 grey levels (max reported); exact equality is not expected across GPU architectures. Above 2.0 the
   run stops before any scored generation (the stored regions may no longer fit). Every dev scene's mean and max
   |Δ| to its stored image is reported. Checks 2–4 are unchanged (all same-GPU and exact, self-grounding ≤ 0.5).
5. **Budget:** 1.0 → 2.0 GPU-h (the 1080 Ti is slower; the transfer adds a little). Incomplete configurations are
   still recorded.

Arms, grid, thresholds and the decision rule are unchanged.

## Amendment 1 outcome and amendment 2 (Nov 30, 2026, 20:40; no scored output exists)

**1080 Ti session (19:58–20:25, 0.44 GPU-h, workspace `outputs/ground55/`):** stopped at the implementation checks,
before any scored generation, as the rule requires.

| check | t01a | t01b | t02a | rule | result |
|---|---|---|---|---|---|
| 1. 1080 Ti reference vs stored A30 image, mean (max) \|Δ\| | **2.63** (202) | 1.71 (149) | 0.60 (54) | mean ≤ 2.0 | **fail** |
| 2. recording changes nothing (max) | 0 | 0 | 0 | exact | pass |
| 3. self-grounding, mean (max) | 0.07 (4) | 0.08 (2) | 0.08 (4) | mean ≤ 0.5 | pass |
| 4. NA-RFM with processors vs plain (max) | 0 | 0 | 0 | exact | pass |

- The grounding implementation behaves as intended (checks 2–4). The 1080 Ti redraws parts of some scenes relative
  to the A30 (max |Δ| up to 202), so the stored regions cannot be assumed to fit its images.
- The 1080 Ti was also far slower than estimated: about 80 s per generation including model loading, so the full
  grid would need about 5 GPU-h.

**Amendment 2 (user decision: wait for an A30).** The run goes back to the frozen plan on an A30 with home storage:
budget 1.0 GPU-h, reference Q/K on the GPU, check 1 exact. These are now the driver's defaults; amendment 1's
settings remain available as environment variables (`G55_CAP`, `G55_STORE`, `G55_CHECK1_MEAN`) and are not used.
Kept from amendment 1: scoring against the same-run reference (identical to the stored image whenever check 1
passes exactly), the per-scene reference-vs-stored difference, the GPU name, and the saved reference image. The
1080 Ti session's 0.44 GPU-h is reported separately and does not count against the A30 budget (separate ledger on
home storage).

## Amendment 3 (Nov 30, 2026, ~20:31; no scored output exists): RTX A5000 with regenerated references and regions

**A5000 check session (n30, 20:28–20:29, 0.016 GPU-h; set aside as `outputs/ground55_a5000_checks/`):** checks 2–4
pass (recording max 0; self-grounding mean 0.07 / 0.17 / 0.14, max 3 / 13 / 7; NA-RFM with processors max 0). Check 1
fails: mean |Δ| to the stored A30 images 2.72 / 3.02 / 0.57, max 212 / 174 / 87. Together with the 1080 Ti session
this shows the stored scene data reproduces exactly only on an A30; the grounding implementation is correct on both
other GPUs.

**User decision: run on the A5000 instead of waiting for the cordoned A30s.** Changes (launcher
`ground55_a5000.sh`):
1. **GPU:** RTX A5000 (24 GB), medium class, home storage. Reference Q/K stay on the GPU; budget 1.0 GPU-h.
2. **References:** every scene's reference is the unsteered generation regenerated in the recording run on the
   A5000 (already the scoring reference since amendment 1).
3. **Regions:** subject, interior, background and texture tiles are **recomputed on that reference** with the same
   pipeline study 3 used to make them (`metrics48.regions`, CLIPSeg with the scene's noun + Depth Anything, same
   thresholds). Saved per scene as `img/<scene>/regions.npz`. Reported per scene: subject IoU against the stored A30
   regions, subject and background areas, threshold and tile count.
4. **Check 1** (reference vs stored A30 image) is reported, not a stop rule. Same-GPU exactness is still required by
   check 2 (two independent unsteered runs, one recording, identical to max 0) and check 4.
5. **Scenes:** the same 21 eligible scenes as frozen (eligibility was decided on the stored A30 data and is not
   re-decided). A scene whose regenerated regions fall below the eligibility areas (subject < 0.005 or background <
   0.02) stays in every denominator and is reported.

**Unchanged:** arms, grid, preservation thresholds (calibrated in study 3 G1 and applied as fixed numbers), the
3 px target and tolerance, and the decision rule. The preservation thresholds were calibrated on A30 images; applying
them to A5000 images is an assumption, noted here.

## Results (RTX A5000, n30, Nov 30, 20:32–20:55; 0.38 GPU-h; written after the run): `results/`

**Checks:** 2–4 pass (recording max 0; self-grounding mean 0.07–0.17; NA-RFM with processors max 0). Check 1
(report-only): mean |Δ| to the stored A30 images 2.72 / 3.02 / 0.57, identical to the earlier A5000 session, so the
A5000 is deterministic run to run. All 21 scenes complete.

**Regenerated regions:** subject IoU with the stored A30 regions ≥ 0.85 in 20/21 scenes (median 0.99); **x03: 0.29**
(subject area 0.015, the A5000 redraws part of a small subject). Reference vs stored A30 image: mean |Δ| 0.11–6.20.
All 21 stay above the eligibility areas.

**Report bug fixed after the run (rule unchanged):** the driver names the NA-RFM-only arms `N|m1|None`, `N|m2|None`;
`report55.py` looked up `N|m1`, so on its first run every N + G comparison was skipped (R3 printed `None`). The
lookup now strips `|None`. No threshold or rule changed.

| arm | joint success | coverage (measurable) | on target | subject ok | background ok | median r (px, measurable) | median mean \|Δ\| to reference |
|---|---|---|---|---|---|---|---|
| G only, W60 | 0 | 21 | 0 | 21 | 21 | 0.25 | 0.2 |
| G only, Wall | 0 | 21 | 0 | 21 | 21 | 0.13 | 0.1 |
| N, m 1 | 0 | 3 | 2 | 0 | 0 | 4.28 (3) | 29.7 |
| N, m 2 | 0 | 0 | 0 | 0 | 0 | — | 39.2 |
| N + G, m 1, W60 | 0 | 10 | 2 | 5 | 6 | 1.36 | 10.2 |
| N + G, m 1, Wall | 0 | 18 | 2 | 3 | 20 | 1.11 | 7.3 |
| N + G, m 2, W60 | 0 | 8 | 3 | 2 | 1 | 1.51 | 14.0 |
| N + G, m 2, Wall | 0 | 17 | 5 | 1 | 19 | 1.32 | 9.1 |
| R + G, m 1, W60 | 0 | 12 | 1 | 5 | 13 | 1.11 | 8.9 |
| R + G, m 1, Wall | 0 | 19 | 2 | 4 | 20 | 1.08 | 7.2 |
| R + G, m 2, W60 | 0 | 10 | 1 | 3 | 10 | 1.16 | 10.6 |
| R + G, m 2, Wall | 0 | 17 | 2 | 4 | 19 | 1.20 | 8.1 |

(All counts and per-scene scores: `results/report55.json`, `results/ground55.json`. Wilson 95% upper bound for
0/21: 0.16.)

**Decision rule (frozen, all 21 scenes):**
- **R1 (rescue): no.** Every N + G configuration has 0/21 joint successes (needed ≥ 11/21 with coverage ≥ 15/21).
- **R2 (grounding suppresses the edit): no, as defined.** Preservation of subject and background together is
  0–3/21, far from the ≥ 15/21 the reading requires, and median r is above 1 px.
- **R3 (no blur-specific benefit): yes, at every (m, window).** N + G vs R + G: joint success 0 vs 0 (p = 1);
  on target 2 vs 1, 2 vs 2, 3 vs 1, 5 vs 2 (exact McNemar p ≥ 0.25, unadjusted). **We found no statistically
  significant blur-specific advantage over matched random directions.** With 21 scenes this does not establish that
  the two are equivalent.
- **Reading:** grounding substantially preserves background layout, but it does not turn the tested NA-RFM
  intervention into selective background blur. Subject texture still changes, and no setting meets all three
  requirements (on target, subject preserved, background preserved). This answers the frozen-model version of the
  question; it does not establish what Bokeh Diffusion's fine-tuning contributes.

**What the outputs show** (`results/grid55.jpg`, 5 scenes):
- **Grounding alone is nearly a no-op** (mean |Δ| 0.1–0.2; 21/21 preserved), as the self-grounding check predicted.
- **Grounding removes most of NA-RFM's scene redraw.** Mean |Δ| to the reference falls from 30–39 (N alone, which
  redraws layout, pose and objects) to 7–14 with grounding; with Wall, the background passes its structure check in
  19–20/21 and coverage rises from 0–3 to 17–18/21.
- **What remains is not background blur.** Median added background blur is 1.1–1.3 px (target 3; on target ≤ 5/21).
  The subject check fails mainly on **subject high-frequency detail** (median int_hf −0.14 to −0.24, threshold
  −0.065) while subject DINO (0.97–0.98) and SSIM (0.86–0.91) pass: the subject is softened along with the
  background rather than kept sharp.
- **The random direction gives similar counts** under grounding (R + G Wall: background ok 20/21, subject ok 4/21,
  r 1.08). We found no statistically significant blur-specific advantage for the learned direction over the matched
  random direction (which keeps the learned noise-alignment term, round 48 caveat).

**Interpretation (not tested here):** grounding constrains layout, as intended, but what NA-RFM contributes under it
looks like a mild whole-image softening, and the random direction produces similar counts. That fits the earlier
random-control results: the open problem is the blur intervention, not only preservation.

**Scope:**
- An untrained, inference-time adaptation on frozen SD 1.5, with our choices of layers (all attn1), windows
  (W60, Wall), branches (conditional only) and NA-RFM strengths (m 1, 2). It does not test Bokeh Diffusion's
  trained model, which learns blur conditioning together with grounding.
- References and regions are A5000 regenerations (amendment 3); preservation thresholds were calibrated on A30
  images.
- 21 development scenes; no confirmation round is warranted (R1 not met).

**Status:** development experiment, 21 scenes, untrained adaptation of grounding. No confirmation round (R1 not met).

**Next:** study 6 (`q2-ground56`), explicit-target guidance + grounding, as a diagnostic: does grounding improve a
blur intervention that already works (explicit guidance passed 10/21 alone on these scenes in study 3)?

**Cost:** 0.38 GPU-h on the A5000 (median 5.4–5.6 s per grounded image vs 4.9 s for N alone, i.e. ~12% for
grounding). Earlier sessions: 1080 Ti checks 0.44 GPU-h, A5000 checks 0.016 GPU-h.
