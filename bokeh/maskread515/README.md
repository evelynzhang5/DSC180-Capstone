# Study 15: can frozen diffusion features predict a better subject-preservation mask? (plan frozen Dec 2, 2026, before any Study 15 output)

Branch `q2-maskread515` (off `q2-preserve514`). A5000, medium class, course workspace mounted. **≤ 4.0 GPU-h total**:

| Queue | Ceiling (GPU-h) |
|---|---|
| Q1 | 0.5 |
| Q2 | 1.5 |
| Q3 | 1.0 |
| Q4 | 0.75 (unrun, see below) |
| Reserve | 0.25 (verification reruns only) |

**Question.** This follows Qingsong's suggestion to separate *identifying the subject* from *producing blur*: can frozen diffusion features predict a subject-preservation mask that improves selective blur editing over an external segmenter (BiRefNet) or an RGB-only predictor trained on the same data?

**Scope.** A mask-readout experiment.
- No new blur direction, no change to BokehDiff's blur mechanism, no steering sweeps.
- The renderer (calibrated BokehDiff, round 45 controller) and the restoration rule (Study 14's confirmed B1, feather σ = 2 px) are fixed, so any change is attributable to the mask.

## Queue 0: audit (done before this plan was frozen)

**Earlier work.**
- **Round 36:** a linear probe at `up_blocks.0` read the *blur request*, not depth (r 0.11).
- **Round 38:** edge-token depth order was only modestly readable (partial r 0.34).
  - Both concerned depth, not subject identity. Subject readability from BokehDiff features is untested.
- **Round 37:** **PISA applies dropout and occlusion jitter at inference.** Extra passes draw new random numbers unless the RNG state is replayed.
- **Round 45:** the controller is frozen.
- **Study 13:** real-photo evaluation; BiRefNet masks disagree with the photographer's focus in 15 / 24 scenes.
- **Study 14:**
  - B1 (pixel restoration) was confirmed on joint success with privileged masks.
  - Boundary safety is not confirmed.
  - The checkpoint inspection showed a fine-tuned encoder (30 tensors) plus UNet LoRA, a base decoder, and the clean latent fed as x_t at t = 499 for one DDPM step.

**BokehDiff interface for features.**
- Processing: short side ≥ 1024 (multiple of 64). The UNet runs in **overlapping 64-latent tiles** (12 tiles for a 1344 × 1024 input; offsets from `linspace`), merged with a Gaussian tile kernel.
- The UNet is SDXL's: `mid_block` is 1/32 of image resolution (1280 ch), `up_blocks.0` output 1/16 (1280 ch), `up_blocks.1` output 1/8 (640 ch), `up_blocks.2` output 1/8 (320 ch).

**Independent ground truth (no BiRefNet pseudo-labels anywhere).**

| Set | Source | Truth | Exposure |
|---|---|---|---|
| Training | **DIS5K DIS-TR** (`nobg/DIS5K`, 3,000 human-annotated masks, incl. thin structures) | human masks | BiRefNet (`ZhengPeng7/BiRefNet`, used by BokehDiff) was **trained on DIS-TR** |
| Development | **DIS-VD** (470) | human masks | BiRefNet **validated on DIS-VD/TEs**, so it has a mild in-domain advantage on development |
| **Untouched test** | **AM-2k** (`nobg/am2k-rgba`, 1,800 animal photos with alpha mattes) | alpha ≥ 0.5 = subject; fur gives thin boundaries | not in BiRefNet's DIS training or validation; unused by any earlier study |
| Synthetic boundary reference | Experiment A opaque-object scenes d0–d3, t01–t12 | exact object footprint; aperture-sampled physical references | already seen (Studies 12, 14), so development status |

- **Licences:** DIS5K terms of use are non-commercial research (this is academic research). The AM-2k mirror is MIT, original research-only.
- **Generated images with independent masks:** none exist. **Q4 is prepared as a plan and left unrun** (see Q4); BiRefNet agreement is not substituted.

**Target definition.**
- The designated subject is the dataset's annotated salient object: DIS5K's single object, AM-2k's single animal. It is not the nearest object, the sharpest region or the focal plane.
- No point, box or prompt is given to any method.
- **Ambiguous scenes:** the largest connected component of the reference mask is < 90% of its area, or the mask covers < 2% or > 70% of the image. These are recorded and reported separately, not in the primary results.

**Manifests** (`prep515.py`, frozen rule; realised lists committed before any training or test evaluation).
- Images are centre-cropped to 4:3 or 3:4 and Lanczos-resized to 1024 × 768 or 768 × 1024 (`realbokeh40` rule). Masks get the same crop, bilinear resize, and threshold 0.5. AM-2k keeps its soft alpha for synthetic-style reporting.
- **Train:** 400 DIS-TR images, seeded permutation (`default_rng(515)`) of the row index, first 400 non-ambiguous.
- **Development:** 100 DIS-VD images, same rule.
- **Test:** 300 AM-2k images, same rule (untouched until the gate). **Downstream test:** the first 60 test images (manifest order) with ≥ 4 behind tiles under `regions40` rules, using Depth Anything V2 Base depth and the *reference* mask (input plus reference only, before any prediction).
- **Disjointness:** DIS-TR, DIS-VD and AM-2k are distinct images. DIS has object-category overlap between TR and VD, so it is disjoint by image, not by category. AM-2k is a different source (animals) from DIS (objects).

## Queue 1: feature and evaluation smoke checks (≤ 0.5 GPU-h)
- **Feature locations (fixed from the architecture before any result).**
  - **coarse** = `mid_block` output (1/32, 1280 ch): the bottleneck;
  - **intermediate** = `up_blocks.0` output (1/16, 1280 ch): the first decoder stage, where round 36 probed;
  - **fine** = `up_blocks.2` output (1/8, 320 ch): the last UNet stage before the output conv.
- **Feature pass.**
  - BokehDiff **zero-request pass**: K = 0, so coc = 0 everywhere; Depth Anything V2 Base disparity; seed 0, with `torch.manual_seed(0)` and generator seed 0 before every image, as every render.
  - Features are captured per tile by forward hooks. The tile offset is recovered from the sample view's storage offset, and tiles are stitched with the pipeline's own Gaussian tile kernel resampled to each feature resolution.
  - Stored as fp16 `.npy` per image and location.
- **Checks** (4 development images; all must pass before Q2):
  - H1: output with hooks equals output without hooks (max diff 0).
  - H2: repeated extraction under the same seed is identical (max diff 0, features and output).
  - H3: stitched feature maps have the expected size (latent size / 4, / 2, / 1), and the image and mask, resized to each grid, align. Reported as the IoU of the reference mask downsampled and upsampled against itself, a floor.
  - H4: BokehDiff parameters are unchanged after a training step (hash), and gradients exist only on readout parameters.
  - H5: manifests are disjoint by image id (asserted).
- **Mask-metric validation** (CPU, development reference masks).
  - **Metrics:**
    - foreground IoU;
    - boundary precision and recall within τ = max(2 px, 0.5% of the image diagonal) = 6 px at 1024 × 768;
    - false-negative protected pixels (fraction of reference subject predicted background);
    - false-positive background pixels (fraction of reference background predicted subject);
    - thin-structure recall: fraction of the reference's thin part (reference minus its opening with a 3 px-radius disk) that is predicted foreground, on images with ≥ 500 thin pixels.
  - **Perturbations:** erosion and dilation by 2 / 4 / 8 px; removing the thin part; a 3 px boundary shift; identity.
  - **Pass if:**
    - identity gives IoU 1, boundary F 1, thin recall 1;
    - IoU falls monotonically with erosion and dilation size;
    - erosion raises false negatives and dilation raises false positives;
    - thin removal lowers thin recall to ≤ 0.1 while IoU stays ≥ 0.9;
    - the shift lowers boundary F.
  - All in ≥ 95% of images. A metric failing its check is reported descriptively only.
  - These measure segmentation, not optical boundary correctness. `thin_loss` is not used.

## Queue 2: controlled mask readouts (≤ 1.5 GPU-h; includes feature extraction for train and development)

| Arm | Design (fixed; no architecture or layer search) | Approx. trainable params |
|---|---|---|
| **LIN** | 1×1 conv on `up_blocks.0` features (1280 → 1), logits bilinear to full resolution | 1.3 k |
| **DEC** | 1×1 projections of the three locations to 64 ch each, upsampled to 1/8 → concat (192) → 3×3 conv 192→64 + GroupNorm + SiLU → 3×3 conv 64→64 + GN + SiLU → 1×1 → 1; logits bilinear to full resolution | ≈ 0.33 M |
| **RGB** | RGB at full resolution → 3×3 stride-2 convs 3→32→64→128 (1/8) + GN + SiLU → 2 × (3×3 conv 128→128 + GN + SiLU) → 1×1 → 1; logits bilinear | ≈ 0.39 M |
| **BRN** | frozen BiRefNet as BokehDiff's `prepare_data.py` runs it (1024² input, sigmoid, resized back) | 0 (≈ 220 M frozen) |

- **Training** (identical for LIN, DEC and RGB): BCE + soft Dice; AdamW (lr 1e-3, weight decay 1e-4); batch 8; 30 epochs; seed 0.
- **Augmentation:** horizontal flip only, applied to cached feature maps, images and masks alike.
  - This is an approximation for features (a flipped feature map is not the feature map of a flipped image), recorded as such.
- **Checkpoint:** the epoch with the best development IoU at threshold 0.5.
- **Threshold:** the IoU-maximising value on the development set (grid 0.20–0.80, step 0.05), per arm, including BiRefNet.
- **Restoration feather:** fixed at Study 14's σ = 2 px (not tuned).
- **Reported:** trainable parameters, feature-extraction time per image (zero pass), readout time, cached-feature training time, peak GPU memory, and BiRefNet time. A diffusion arm's end-to-end mask cost **includes** the zero-request pass.
- **Development gate** (development set; variability from a paired scene bootstrap, 10,000 resamples, seed 0):
  - **Meaningful advantage over RGB:** for the better diffusion arm, D* (higher development IoU), IoU(D*) − IoU(RGB) ≥ max(0.03, 2 × bootstrap SE of the paired difference).
  - **Plausible advantage over BiRefNet** (either):
    - quality: IoU(D*) − IoU(BRN) ≥ −max(0.01, SE), or boundary F(D*) ≥ boundary F(BRN) (point estimates);
    - cost: D*'s measured end-to-end mask time below BiRefNet's.
  - BiRefNet has a mild in-domain advantage on DIS-VD, so this gate leans against D*.
  - **Fail → stop:** report and run no Q3.

## Queue 3: evaluation through the fixed blur pipeline (≤ 1.0 GPU-h; runs once, only after the gate)
- **Mask-level test** on the 300 AM-2k images: all arms, at their development thresholds, scored against the AM-2k reference. Every Q1 metric, plus ambiguous scenes separately.
- **Downstream** on the 60 eligible AM-2k scenes and the 16 synthetic scenes.
  - **One calibrated BokehDiff output per scene and request** (4 / 8 / 12 px): BD-monotone with Depth Anything Base depth and the focus from BiRefNet, the deployed pipeline, identical for every arm. A changed mask never changes K, focus, depth or seed.

| Arm | Restoration |
|---|---|
| R0 | none (BokehDiff output) |
| R1 | B1 with the BiRefNet mask |
| R2 | B1 with the RGB-only mask |
| R3 | B1 with D*'s mask |
| R4 | B1 with the reference mask (diagnostic upper reference) |

- **Scored against the independent reference region, never a method's own mask:**
  - requested-blur attainment on behind tiles outside the dilated reference;
  - preservation inside the reference subject interior (Study 13 rule);
  - **copied-back background:** fraction of reference-background pixels (> 3 px from the reference) with restoration weight > 0.5, i.e. under-blurred;
  - **missed subject:** fraction of reference-interior pixels with weight < 0.5;
  - **joint success** (on target and preserved);
  - synthetic band error against the physical reference;
  - full-pipeline runtime.
- **Decisions (frozen; per scene, then scene bootstrap).**
  - **Editing usefulness:** joint(R3) − joint(R2) ≥ +0.10 with CI lower bound > 0. "Diffusion features beat RGB-only in editing."
  - **Practical advantage:** joint(R3) ≥ joint(R1) − 0.05, **and** R3 lower than R1 on copied-back background or on missed subject (paired CI excluding 0). "Usable alternative to BiRefNet."
  - Better segmentation without better editing is reported as *not yet a useful blur-control result*.
  - No boundary-safety claim on real photographs: no validated real boundary measure exists.

## Queue 4: generation-time feasibility (≤ 0.75 GPU-h): **prepared, not run**
- It needs SD 1.5 generations with **independently annotated** final-image masks, split by prompt family and seed. None exist, and BiRefNet agreement is not a substitute.
- **Prepared design for when annotations exist:**
  - 4 prompt families × 6 seeds;
  - readout at sampling steps {10, 20, 30, 40} of DDIM 50, using features at `mid_block`, `up_blocks.1` and `up_blocks.2`, with a separately fitted small readout (BokehDiff's does not transfer);
  - evaluated against the annotated final masks, per step, including alignment drift.
- A positive result would show *early availability of a usable mask*, not that blurring during sampling helps.

## Stopping rules
- Stop if independent evaluation cannot be established, feature capture changes the baseline (H1), the readout shows no development advantage (gate), better mask scores do not improve editing, or the next stage would exceed its ceiling.
- Gates are not changed after test results. Unused budget is not permission for more models.

## Deliverables
- Frozen plan and manifests.
- Hook and reproducibility checks.
- Mask comparisons.
- Downstream blur and preservation results.
- Fixed-order grids, failures included.
- Runtime accounting.
- A conclusion that separates **mask readability**, **editing usefulness** and **practical advantage**.

## Implementation notes (recorded before launch; no Study 15 output existed)
1. **Two launches.**
   - **A:** a full smoke chain (4 images per set, 2 epochs, every stage through Q3) into `outputs/maskread515_smoke`, then the real Q1 (manifests, Depth Anything and BiRefNet preparation, downstream eligibility, metric validation, hook checks H1–H3, BiRefNet timing) into `outputs/maskread515`. Then stop.
   - Manifests and checks are committed before **B**, which runs Q2 and, only if the gate passes, Q3.
2. **Parquet rows are read selectively:** the first 1.6 N + 10 candidates of the frozen permutation, extended if needed. The permutation is over all rows, from parquet metadata.
3. **Feature stitching** is done at latent resolution: each tile's output is upsampled (nearest) to the tile's latent size, weighted by the pipeline's Gaussian tile kernel, then average-pooled to the location's resolution. Tile offsets may not be multiples of 2 or 4, so stitching at a coarser grid would misalign.
4. **H4** (backbone frozen, gradients only on the readout) holds by construction. Readouts train on cached fp16 features, and BokehDiff is not in the training graph. The trainer optimises only readout parameters.
5. **Downstream BokehDiff output** per scene and request: Depth Anything V2 Base depth, BiRefNet focus and the round 45 controller gap from BiRefNet-based `regions40` tiles (the deployed pipeline).
   - If BiRefNet leaves no behind tile, the gap uses the reference-based eligibility tiles, and this is flagged per job.
   - Synthetic scenes reuse their existing PBD renders (true single depth, benchmark K), identical for every arm.

## Q1 results (Stage A, Dec 2; committed before Stage B, i.e. before any training or test evaluation)
- **Session:** 1,244 s (smoke chain 331 s, Q1 ≈ 912 s; ≈ 0.35 GPU-h).
- **Files:** `results/Q1/` (`manifests515.json`, `downstream515.json`, `metric_validation.json`, `feat_checks.json`, `brn_timing.json`).
- **Manifests:**
  - train 400 (48 ambiguous skipped), development 100 (21 skipped), test 300 (24 skipped);
  - downstream: 60 of the 300 test images eligible.
  - DIS train and development are disjoint by image (asserted); AM-2k is a separate source.
- **Hook checks** (4 development images):
  - **H1** output with hooks = output without hooks (max diff 0);
  - **H2** repeated extraction identical (output and all three feature maps, max diff 0);
  - **H3** 12 tiles; shapes mid 32 × 42, up0 64 × 84, up2 128 × 168 for a 1024 × 768 input (1344 × 1024 processed);
  - zero pass 2.95 s per image; peak GPU memory 10.8 GB.
  - **H4** holds by construction. **H5** asserted in `prep515`.
- **BiRefNet time:** 0.31 s per image (1024² input, models loaded).
- **Metric validation** (100 development masks):
  - **validated:** identity, IoU (monotone under erosion and dilation), false negatives (rise under erosion), false positives (rise under dilation).
  - **Not validated, so descriptive only:**
    - **boundary F.** The 3 px shift check passed in only 8%, because a 3 px shift lies inside the 6 px tolerance. This is a flaw in the check's design, but the frozen rule applies.
    - **thin-structure recall.** Recall of the removed thin part was ≤ 0.1 in 100%, but IoU stayed ≥ 0.9 in only 70%; on many DIS objects the thin part is a large share of the mask.
- **Consequence for the gate (applying the frozen rule, recorded before Stage B):** the quality alternative "boundary F(D*) ≥ boundary F(BRN)" is disabled, because boundary F is descriptive. The quality clause uses IoU only. `train515.py` reads `metric_validation.json` and applies this.
- **Smoke chain (4 images per set, 2 epochs; pipeline test only, not results):** every stage, Q3 included, ran end to end.

## Q2 results and stop (Stage B, Dec 2)
- **Session:** 1,964 s. **Study total ≈ 3,208 s ≈ 0.89 of 4.0 GPU-h.**
- **Files:** `results/Q2/gate.json` (per-image development metrics for every arm), `results/log_maskread515.txt`.
- **Feature extraction** (500 training and development images): median 2.96 s per image; peak GPU memory 10.7 GB.

| Development (DIS-VD, 100) | IoU | Missed subject (FN) | False background (FP) | Boundary F (descriptive) | Thin recall (descriptive) | Trainable params | Training (cached) | Readout per image | Mask end-to-end per image |
|---|---|---|---|---|---|---|---|---|---|
| LIN (`up_blocks.0`, linear) | 0.558 | 0.218 | 0.073 | 0.559 | 0.41 | 1.3 k | 50 s | 0.003 s | 2.96 s (incl. zero pass) |
| **DEC** (3 locations) | **0.613** | 0.170 | 0.066 | 0.682 | 0.51 | 332 k | 78 s | 0.003 s | **2.97 s** |
| RGB-only | 0.328 | 0.276 | 0.252 | 0.307 | 0.57 | 390 k | 109 s | 0.005 s | 0.005 s |
| BiRefNet (frozen) | **0.877** | 0.060 | 0.015 | 0.929 | 0.73 | 0 (≈ 220 M frozen) | — | — | **0.31 s** |

- **Gate (frozen): FAILED, so the study stops. No Q3; Q4 stays unrun.**
  - **Meaningful advantage over RGB: yes.** IoU(DEC) − IoU(RGB) = +0.285 (bootstrap SE 0.019; margin 0.039).
  - **Plausible quality advantage over BiRefNet: no.** IoU(DEC) − IoU(BRN) = −0.264 (SE 0.020; needed ≥ −0.02). DEC beat BiRefNet on 3 / 100 images. The boundary-F alternative was disabled by Q1's validation, and DEC was also lower there (0.68 vs 0.93, descriptive).
  - **Plausible cost advantage: no.** 2.97 s per image (the zero-request pass dominates) against BiRefNet's 0.31 s.
- **Caveats.**
  - BiRefNet was trained on DIS-TR and model-selected on DIS-VD/TEs, so the development comparison leans towards it. It also has ~220 M parameters trained on the full 3,000-image DIS-TR; the readouts had 400 images and ≤ 0.4 M parameters.
  - The untouched AM-2k test set was **not evaluated**, as the gate requires. Generalisation to it is unknown for every arm.

**Conclusion (separating the three questions, bounded to these features, readouts and data).**
- **Mask readability: yes, partly.** Frozen BokehDiff zero-request features carry substantial subject information: a 1.3 k-parameter linear readout of one layer reaches IoU 0.56, and a 0.33 M decoder 0.61. An RGB-only decoder of the same size, trained on the same 400 images, reaches 0.33.
- **Editing usefulness: not tested.** The gate stopped the study before the downstream restoration comparison.
- **Practical advantage: none shown.** The best diffusion readout is far below the external segmenter BokehDiff already uses (0.61 vs 0.88 IoU) and about 10× slower per image, because it needs the extra zero-request pass.
- On this evidence, replacing BiRefNet's mask with a diffusion-feature readout is not justified. The open question from Study 14 stands: an internal method needs a validated boundary measure and a demonstrated, repeatable boundary failure of simple restoration before it has a target.
