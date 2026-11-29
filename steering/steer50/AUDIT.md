# Steering study 2, Stage A: implementation audit (Nov 28, 2026; CPU only)

**Why.** Round 48 and night 49 found real failures, but they tested a narrow slice of each method's design. This audit
checks the existing NA-RFM implementation against its upstream code and paper before any new GPU sweep. Each item is
marked:
- **OK**: verified;
- **GAP**: a design choice the pilot fixed that the method allows varying;
- **DIFF**: differs from the paper;
- **OPEN**: not yet checked.

**Sources:**
- our code: `steering/pareto48/common48.py`, `narfm48.py`, `data48.py`, `steering/night49/night49.py`;
- the upstream `na-rfm` checkout used by the pilot (`downloads/narfm/na-rfm`);
- the NA-RFM paper (arXiv 2602.11395v1).

**Paper scope caveat.** The paper's experiments are **unconditional pixel U-Nets** (CIFAR-10, ImageNet, CelebA):
- no Stable Diffusion;
- no classifier-free guidance branches.

So "what the paper does" is guidance for our SD 1.5 port, not a specification. Some appendix numbers below were read
through a summary of the page, not verbatim, and are marked †.

## NA-RFM

| # | item | finding | status |
|---|---|---|---|
| 1 | **Units of "0.7" vs "0.04"** | They are different quantities of the same configuration. `w = 0.7` is the hook's edit in feature space: ‖Δh‖ = 0.7‖h‖ at the hooked layer (`SteerHook.fn`). 0.04 is the resulting **x0-level** term at the collection noise level, ‖s(x0h − x0c)‖ / ‖x0c‖ with s = 4 (night 49 Stage 2, m = 1). The same hook gives 0.19 at σ 1.5 and 0.013 at σ 0.14 (Stage 3). Reports must name the space every time. | OK (units) |
| 2 | **Feature strength vs output amplification** | `w` was fixed at 0.7 in every run. The strength knob m scaled only s = 4m (output amplification) and γ = γ0·m (noise alignment). Feature strength and amplification were never varied separately. The paper tunes w per class or attribute (0.1–1.0†) and s per task (2–12†). | GAP |
| 3 | **Schedules** | Noise alignment and the activation edit share one step list (`common48.SD.sample`: noise alignment is applied only `if on`). The paper's Algorithm 1 uses **separate windows**: noise alignment while σ ≥ σ_end (early), and the activation edit inside [σ_lo, σ_hi] (later)†. | DIFF |
| 4 | **Layer** | Pilot layers: `mid_block`, `up_blocks.1.attentions.1`, `up_blocks.2.resnets.2`. The paper: "We use the last encoder block before the bottleneck in U-Net, which appears most effective because modifications propagate to decoder blocks via skip connections". Its appendix reports the **middle block "performs poorly (47.4%)"** against 97.9% for the encoder block†. Night 49 Stage 2 used `mid` by rule (Stage 1 never reached the other layers). | DIFF |
| 5 | **Encoder hook and skip connections** | In diffusers SD 1.5, `down_blocks[3]` (8×8, no attention) returns `(hidden, res_samples)`. `SteerHook` edits only `out[0]`, so a hook on the block output would **not** edit the skip tensors the paper relies on. Hooking `down_blocks[3].resnets[-1]` instead would put the edited tensor on both the main path and the last skip: diffusers appends that resnet's output to `output_states`. This must be confirmed with a forward-hook test that the skip tensor carries the edit, not assumed. | **OK: tested** (below) |
| 6 | **Normalised vs raw features** | DualRFM fits with `normalize=True`: per-feature z-scoring, `std = X.std(dim=0)` (`dual_rfm_gpu.py:210`). The direction is therefore defined in z-scored space. The hook adds it to **raw** activations without converting it, exactly as upstream's CelebA reproduction scripts do, and the paper's Eq. 9 writes h + w‖h‖v on raw h. The raw-space projection still separates blur (AUC 0.996–0.999 at σ ≤ 1.5, night 49 Stage 3). Whether the raw-space displacement (σ ⊙ d, renormalised) steers differently is untested. Proposed audit variant: the cosine between d and σ ⊙ d, then a one-config check. | OK vs upstream; variant OPEN |
| 7 | **Sign** | `get_direction` applies `result.sign`. Raw projections score blurred > sharp (AUC 0.999), so + means toward blur. | OK |
| 8 | **CFG branch** | The edit goes into a separate batch-1 **conditional** call. The amplified term s(x0h − x0c) uses the unhooked conditional x0 and is added to the CFG-combined x0 (`common48.SD.sample`). The paper has no CFG, so this placement is our port's choice. Alternatives to freeze among: conditional only (current), both branches, or the combined output. | GAP (document choice) |
| 9 | **Steps and window length** | The pilot used 50 DDIM steps and thirds (about 17 steps) or all steps. The paper used 100 steps†, and its window ablation reports that guidance "must accumulate over multiple timesteps": 10 steps gave 35.2%, 50 gave 90.2%†. Night 49 Stage 2 was a **single-step** diagnostic and must not be used as a stop rule for repeated guidance. | GAP |
| 10 | **Noise-level-specific directions** | The paper learns one direction at a low-noise level and reuses it across the window†. Night 49 Stage 3 found no mismatch under the frozen rule. Do **not** train per-noise-level directions by default. | OK |

## CamEdit data

| # | item | finding | status |
|---|---|---|---|
| 11 | **Pair selection** (`data48.py`) | focal ≥ 0.7 (near focus, far background defocused, a convention found by inspection); far 40% by depth shows 1–12 px of measured added blur; near 30% keeps DoG energy ≥ 0.75; one pair per scene (highest focal). Rejected: 577 with the near region also blurred, 193 unmeasurable. This matches the review's "subject sharp, background blurrier, aligned" criterion. | OK |
| 12 | **Scene splits** | Scene = input image id; split by sha1(id) mod 20, so all variants of a scene share a split. Only **shard 001** is used. Before adding shards: group by input id **across shards**. The parquets list 26,620 pairs but only 15,479 unique inputs, so duplicates exist. | OK now; GAP for expansion |
| 13 | **Label meaning** | The focal value in [0, 1] is a focus position, not pixels of blur. The blur amount is **measured** per pair (median 4.6 px), never read from the label. | OK |

## TFG (from the round 48 audit; no new code checks today)

| # | item | finding | status |
|---|---|---|---|
| 14 | **Target** | `BlurGuider` maximises −(P̄(x̂0) − 3)², an **absolute** reading. The task is 3 px **added**. Diagnosed in night 49 Stage 5. | DIFF (to repair) |
| 15 | **Fixed coupling** | ρ = 0.25m, μ = 2m, σ_smooth 0.1, recur 1, iter 2. The two gradient routes (through the denoiser, and directly on x̂0) were tied to one strength. The TFG paper treats them as separate searched hyperparameters. | GAP |
| 16 | **Predictor on intermediates** | Calibration slope 0.92 on clean images, 0.58 on in-trajectory x̂0 (round 48 audit). | known; stage-2 repair |

## What Stage A still needs before any GPU sweep (proposed)

1. ~~Encoder hook test (item 5).~~ Done; see below.
2. **Raw-vs-z-scored direction (item 6).** Compute cosine(d, σ ⊙ d) per layer on CPU from stored activations. Run a
   GPU check only if it is far from 1.
3. **Freeze the task and evaluator.**
   - Primary task: 3 px **added** background blur, with the operation defined by the disk fit against the same-seed
     unsteered image.
   - Masks and regions come from unsteered inputs only.
   - Subject preservation and background structure are scored separately.
   - Scene redraws count as failures, not "unmeasurable".
   - Coverage is reported with every rate.
   - The Pareto axes are absolute target error against scene change, on the same scene set, with uncertainty and
     unmeasurable cases listed.
4. **Freeze design choices left open above:**
   - CFG placement (item 8);
   - separate noise-alignment and activation windows (item 3);
   - w and s as separate knobs (item 2);
   - last-k windows {5, 10, 20, 30, 50} at 50 steps (item 9).
5. **Shuffled-label noise-alignment control.** Specify swapping sharp and blurred labels **within** training pairs,
   with the same counts and fitting, and record its native correction magnitude next to the real one.
6. **Matched information and cost.** Any mask or reference render is given to both methods, and its cost is
   counted.

Stage B (CamEdit paired-image diagnostics) and Stage C (encoder NA-RFM and repaired TFG generation pilot) come after
these are frozen. The 12 held-out prompts stay ungenerated.

## Result: encoder hook wiring test (`enchook50.py`, Nov 28; `results/enchook.json`)

**Setup.**
- GTX 1080 Ti, about 30 s of compute.
- An A30 attempt on n56 failed with the same course-workspace mount error as n57 (`mount.nfs: No route to host`).
- One prompt, seed 1234, conditional batch-1 call.
- Pilot `SteerHook`, w = 0.7, a seeded random unit direction (81,920 dims = 1280 × 8 × 8).
- Two noise levels: σ 1.52 (k = 25) and 0.346 (k = 44).

| placement | change entering `mid_block` (‖Δ‖/‖h‖, cos with d) | change in the 3 skips entering `up_blocks[0]` | ε change ‖Δε‖/‖ε‖ (σ 1.52 / 0.346) |
|---|---|---|---|
| block output `down_blocks.3` | 0.700, 1.000 | 0, 0, 0 | 0.16% / 0.36% |
| last resnet `down_blocks.3.resnets.1` | 0.700, 1.000 | 0, 0, **0.700** | 0.17% / 0.40% |

- **Bit-identity:** a zero edit through the edit path and a disarmed hook are both bit-identical to no hook, at every
  placement and level.
- **Placement:** the block-output hook does **not** reach the skip connections. The last-resnet hook reaches the main
  path and the last skip, leaving the other two skips untouched. **Use `down_blocks.3.resnets.1` as the encoder
  location** (the paper's skip-propagation rationale).
- **Observation for Stage C** (one prompt, random direction; not a learned-direction result):
  - an edit of 70% of the feature norm at this layer moves ε by only 0.16–0.40%;
  - reaching the skip adds about 5–10% to that.
  
  The UNet strongly attenuates feature edits here. This is consistent with the pilot's need for output amplification
  (s) and with the small x0-level edits measured in night 49.
  
  It supports varying w and s separately (item 2), and reporting ‖Δε‖ or ‖Δx0‖ alongside the nominal w.
