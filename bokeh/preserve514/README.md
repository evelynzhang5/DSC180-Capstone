# Study 14: isolate and correct BokehDiff's subject-detail loss (plan frozen Dec 1, 2026, before any Study 14 output)

Branch `q2-preserve514` (off `q2-general513`). RTX A5000, medium class, course workspace mounted. **≤ 1.5 GPU-h** total, ledger per stage. No training; no new blur controller.

**Why.**
- Study 13 found that on 24 real RealBokeh scenes, calibrated BokehDiff delivers the requested blur in 0.78 of cells.
- But the subject is preserved in only 0.42, and at **zero** request only 9/24 subjects pass.
- That identifies the *full pipeline*, not which component loses the detail.

**Question.** Can the reconstruction damage of a diffusion-based renderer be separated from its intended blur transformation, and corrected without losing the blur, adding boundary artefacts, or doing worse than simply pasting the original pixels back?

**Not claimed.**
- Optical correctness at real boundaries: the real captures failed their reference gate in Study 13.
- Automatic focus estimation: focus regions here are privileged.

## Fixed
- **Editor.** BokehDiff `38ff937` (small weights) through Study 13's driver (`bd512.py`, fp32 PISA, seed 0).
  Requests use Study 13's frozen BD-monotone settings (round 45 controller): the same K, maps and focus.
- **Colour space.** Corrections are computed in linear light and written as 8-bit sRGB, like every output.
- **Preservation.** Study 13's validated rule (`hf_ratio` ≥ 0.656 and ≤ 2.08, `detail` ≤ 25.5, `colour_shift` ≤ 9.7).
  Reported **graded** as well:
  - |log hf_ratio| (0 = input detail);
  - over-sharpening = hf_ratio > 1.30, the top of the real re-capture range in Study 13 Q1.
- **Blur.** `blur40` on evaluation tiles, tolerance max(2, 0.2 r), additional blur relative to the input.
- **Interior reference.** The input itself: the subject is content the request asks to keep unchanged.
  Boundary claims use only independent rendered references (synthetic set below).

## Focus regions (privileged; fixed before any Study 14 output)
- **Candidate region** per real scene: the real capture's sharpness map.
  - Local high-frequency retention of the scene's widest available aperture against the f/22 input (Gaussian σ = 1 high-pass energy, both smoothed with σ = 15 px).
  - Threshold ≥ 0.6, largest connected component, holes filled.
  - This uses the real capture only to locate the focused object, never to set a request. Study 13 found the captures too poorly registered for pixel references, but a 15 px-smoothed sharpness map tolerates a few pixels of shift.
- **Manual verification.**
  - One reviewer (Claude) inspects input, real capture and the region overlay, and records accept or reject in `focus514.json`.
  - Accept: the region covers the visibly in-focus object and excludes clearly defocused background.
  - On reject, the BiRefNet mask is used if it matches the visibly in-focus object; otherwise the scene is excluded and listed.
- **Disclosure.** Study 13's thumbnails of these scenes' outputs were already seen. Regions are judged only against the input and real capture.
- **Measurement regions.**
  - Region interior (≥ 8 px inside) for preservation.
  - A boundary band (±16 px) for boundary measures.
  - Evaluation tiles: Study 13's evaluation tiles minus any within 24 px of the region. Fewer than 2 means blur is unmeasurable, and this is reported.
- **Composite mask.** M = the region feathered with a Gaussian (σ = 2 px).
- **Synthetic set.** Experiment A's opaque versions (P): an in-focus opaque object over a layered background with an aperture-sampled linear-light reference. The focus region is the true object footprint (exact).

## Scenes
| Set | Scenes | Role |
|---|---|---|
| Audit | Study 13's 6 diagnostic scenes (v79, v22, v42, v211, v70, v11) | Stage A component audit |
| Development | Study 13's 24 test scenes; synthetic: Experiment A test sets t01–t12, P version | Stage B: compare arms, select one correction |
| **Confirmation** | Study 13's **11 confirmation scenes** (v149, v212, v140, v33, v13, v156, v120, v24, v162, v195, v6), untouched by any method so far; synthetic: Experiment A development sets d0–d3, P version (calibration-only use in Experiment A) | Stage C: one frozen correction, run once |

Requests are 4, 8 and 12 px. Synthetic scenes use Experiment A's benchmark-calibrated K (7.74 / 11.20 / 14.33) with the true single depth (BD-true).

## Stage 0: measurement checks (CPU)
- **Identity.** Input vs itself passes preservation, with hf_ratio = 1.
- **Seam measure** (new; exploratory until it passes).
  - Defined as the median, over the region contour ±3 px, of |∇L(y)| − |∇L(x_ref)| for luminance L. On real scenes x_ref = the input; on synthetic scenes x_ref = the physical reference.
  - Validated on synthetic P scenes: an unfeathered paste of reference interior pixels onto a 2 px-shifted blurred background must raise it by ≥ 2× its largest value on the physical reference itself.
  - If it fails, seams are reported descriptively and not used in decisions.
- **Boundary error.** Linear MAE × 255 against the physical reference in the ±16 px band (synthetic only). halo_sharp and thin_loss are already validated (round 40).

## Stage A: component audit (≤ 0.25 GPU-h; diagnostic; 6 audit scenes, plus 4 synthetic P scenes)
Each path is applied to the input and scored on the region interior (graded preservation) and the background evaluation tiles (blur):

| Path | What it isolates |
|---|---|
| P1 | Exact preprocessing round trip: Lanczos to the processing size (short side ≥ 1024, multiple of 64), 8-bit, Lanczos back |
| P2 | BokehDiff's VAE encode (`latent_dist.mode()`, × scaling factor) then decode, **bypassing the UNet**, under the pipeline's fp16 autocast, then resized back |
| P2-fp32 | Same in fp32 (is precision part of it?) |
| P3 | Full zero-request pass (K = 0): Study 13's `BDzero` renders, reused |
| P4 | Requested pass: Study 13's `BDmono` renders, reused |

- **Attribution** is incremental on median |log hf_ratio|: preprocessing = P1; VAE = P2 − P1; denoiser at zero request = P3 − P2; blur request = P4 − P3.
- It is reported per scene and pooled, with the share of each increment.
- No gate. The audit names the component a later adaptation would target.

## Stage B: preservation arms (≤ 0.5 GPU-h; development: 24 real + 12 synthetic scenes)
All arms start from the same calibrated BokehDiff output I_blur and are computed in linear light. M is the feathered focus mask.

| Arm | Output | Role |
|---|---|---|
| B0 | I_blur | baseline |
| B1 | M ⊙ I_input + (1 − M) ⊙ I_blur | simple pixel restoration (strong baseline) |
| B2 | I_blur + M ⊙ (HP(I_input) − HP(I_blur)), HP = x − G_σ(x), σ = 2 px | restore only fine detail; keep BokehDiff's low frequencies |
| B3 | I_blur + M ⊙ (I_input − I_zero) | zero-request residual correction (candidate, not assumed) |

- **B3 needs a zero-request render** of every scene: reused for the real development scenes, newly rendered for the synthetic and confirmation scenes.
- **B3's assumption is tested:** the zero-request reconstruction error must resemble the reconstruction error inside the region under a blur request.
  - Measured as the correlation between (I_input − I_zero) and (I_input − I_blur) on the region interior, per cell.
  - Also measured: the background detail B3 re-injects in the band (halo_sharp, and on synthetic scenes the band error).

**Measures per cell.**
- Delivered blur and on target; joint success (on target and preserved).
- Graded preservation: |log hf_ratio|, detail, colour shift, over-sharpening rate.
- Real boundary: halo_sharp (depth-gated), thin_loss, seam.
- Synthetic boundary: band error against the physical reference, plus interior and background errors.
- Per scene, then a scene bootstrap (10,000, seed 0).

**Selection rule (frozen).** A correction (B2 or B3) qualifies if, against B0 on the development set:
1. **Blur kept:** on-target rate not lower than B0 by more than 0.05, and median |r̂ − r̂_B0| ≤ 0.5 px.
2. **Subject improved:** preservation pass rate ≥ B0 + 0.30, and median |log hf_ratio| reduced by ≥ 50%.
3. **No over-sharpening:** hf_ratio > 1.30 in ≤ 10% of cells.
4. **No boundary harm:** on the synthetic set, band error not worse than B0 by more than 10% (paired median); on the real set, halo_sharp and thin_loss not worse than B0 by more than 0.05 (paired median), and seam likewise if validated.
5. **Better than simple restoration:** better than B1 on synthetic band error (paired, scene bootstrap CI excluding 0), or on the validated seam measure; and not worse than B1 by more than 0.05 on pass rate and on-target rate.

If both qualify, the one with the lower synthetic band error is selected. **If neither qualifies but B1 meets conditions 1–4**, the finding is that simple restoration suffices on these tests and no editor-side correction has shown an advantage. Stage C then confirms B1 instead.

## Stage C: confirmation (≤ 0.5 GPU-h; 11 real + 4 synthetic untouched scenes; runs once)
- **Renders:** BD-monotone (3 requests) and zero request on every confirmation scene.
- **Comparison:** the frozen selected arm against B0 and B1.
- **Decision.**
  - Joint success improves on B0 by ≥ +0.25 (CI lower bound > 0).
  - Conditions 1, 3 and 4 hold.
  - If it was selected for beating B1: it beats B1 again on the same measure, with the CI excluding 0.
  - Otherwise it is reported as not confirmed.

## Stage D: report and stop (≤ 0.25 GPU-h reserve for check failures)
- **Report contents:**
  - the component audit table;
  - arm tables (real and synthetic);
  - blur error against graded preservation plots;
  - fixed-order grids with crops of region interiors and boundaries, including failures;
  - the B3 assumption test;
  - coverage and exclusions;
  - one recommended next step.
- **Reading by outcome:**
  - If the audit names the VAE and no post-hoc correction confirms, a small preservation-focused adaptation of that component is the justified next target.
  - If a simple correction confirms, that is the result.
- **Stop:** pod deleted.

## Not tested
- Automatic focus estimation (regions are privileged).
- Optical correctness at real boundaries.
- Foreground defocus.
- Other editors.
- Any training.

## Implementation notes (recorded before launch; no Study 14 output existed)
1. **Focus regions** (`focus514.json`, reviewed before any Study 14 output).
   - The frozen sharpness candidate (f/2 vs f/22 high-pass energy ratio ≥ 0.6) was **accepted in 0 / 35 scenes**.
     Defocused bright highlights in the f/2 capture have sharp disc edges and score as "sharp", and flat in-focus surfaces score low.
   - Per the frozen fallback, the **BiRefNet mask** is used in 31 scenes where it matches the visibly in-focus object.
     Four of those are marked *caution*: v22, v33, v15, v24 receding subjects or thin parts defocused in f/2.
   - 4 scenes are **excluded**: v70, v211, v131, v192.
   - That leaves 4 real audit scenes (v79, v22, v42, v11), 20 real development scenes and 11 real confirmation scenes.
   - The privileged regions therefore equal the masks BokehDiff itself was given.
2. **P2 runs inside BokehDiff's own pipeline object** (`vae514.py`, via `inference_hf.main` like every render), so it
   uses the same VAE weights and dtype. It copies the pipeline's encode, force_upcast handling, decode, postprocess and
   uint8 truncation. P1 is computed on CPU in the scorer.
3. **Confirmation renders** (real BD-monotone, zero request, synthetic d0–d3) run only after Stage B has selected an arm,
   so the confirmation scenes stay untouched until then.
4. **Seam measure in the dry run.** It did not respond to the injected seam (its median over the contour band stays 0).
   Unless the real Stage 0 differs, seams are descriptive only, as the plan specifies.
5. **Real halo_sharp** uses Study 13's stored Base depth and the median depth in the focus region.
6. **Smoke chain:** 1 real + 1 synthetic scene, r = 4, before the full run in the same pod.

## Results (Dec 1, 2026; A5000, medium class, workspace mounted)

**Run.**
- Smoke plus full study in one session: **505 s (≈ 0.14 of 1.5 GPU-h)**; no ledger cap reached.
- Files: `results/` (`stage0.json`, `stageA.json`, `stageB.json` with every cell, `vae514.json`, `log_preserve514.txt`).
- **Stage C was not run:** no arm met the frozen selection rule.

**Stage 0.**
- Identity passes.
- The **seam measure did not validate**: a median of 0.000 on injected seams against at most 0.0007 on correct outputs. It is descriptive only.

**Stage A: component audit. P2 is not interpretable as planned.**

| Median subject hf_ratio | P1 resize | P2 VAE round trip (fp16 / fp32) | P3 zero request | P4 requested |
|---|---|---|---|---|
| real (4 scenes) | 0.88 | **0.02 / 0.02** | 0.53 | 0.47 |
| synthetic (4) | 0.95 | **0.04 / 0.04** | 0.69 | 0.66 |

- **P2 comes out far below the full pass P3**, and visually it is blurred and washed out, while P3 is sharp. A component cannot lose more detail than the pipeline it belongs to, so P2 is not the reconstruction floor the plan intended.
- **The likely reason (unverified):** BokehDiff loads a fine-tuned VAE (`zcx65535/bokehdiff/<variant>/vae.ckpt`, loaded with `strict=False`) alongside the UNet LoRA. Its encoder and decoder are trained jointly with the one-step denoiser, so encode then decode without the UNet is not a path of the deployed system.
- **What stands:**
  - **preprocessing** costs 5–12% of subject detail (P1);
  - **fp16 vs fp32 VAE precision** makes no difference (Δ |log hf| ≈ 0.0015);
  - **the blur request adds only a little** beyond zero request (P4 − P3: +0.06 to +0.09 in |log hf|);
  - most of the loss is already present in the **zero-request pass of the jointly trained encoder–UNet–decoder**. Splitting it further needs a different P2, such as the base SDXL VAE round trip as a compression floor, under a recorded amendment.

**Stage B: preservation arms (development: 20 real + 12 synthetic scenes; scene means).**

| Arm | Joint, real | Joint, synthetic | Preserved, all | Median hf | Synthetic band error vs physical ref (×255) | Synthetic interior error | Real halo | Real thin_loss |
|---|---|---|---|---|---|---|---|---|
| B0 calibrated BokehDiff | 0.33 | 0.33 | 0.39 | 0.60 | 5.66 | 5.07 | 0.117 | −0.014 |
| **B1 pixel restore** | **0.85** | **1.00** | 1.00 | 1.00 | **2.99** | 0.00 | 0.115 | 0.178 |
| B2 fine-detail restore | 0.85 | 1.00 | 1.00 | 1.06 | 4.14 | 1.92 | 0.112 | 0.216 |
| B3 zero-request residual | 0.85 | 1.00 | 1.00 | 1.09 | 4.47 | 1.91 | 0.116 | 0.175 |

- **Blur kept:** on target 0.85 real and 1.00 synthetic for every arm. The corrections change only the focus region.
- **B3's assumption holds well:** the zero-request residual correlates with the requested-pass residual inside the region (median r = 0.91). Over-sharpening is 3% of cells, against 0% for B1 and B2.
- **Frozen rule outcome: no arm selected, Stage C not run.**
  - Every arm, B1 included, fails condition 4. The failing component is only the real `thin_loss`: +0.14 to +0.23 against B0, with a limit of 0.05.
  - Synthetic band error against the physical reference **improved** for all three, by −1.6 to −2.8. halo_sharp was unchanged.
  - B2 and B3 also fail condition 5: they are **worse than B1** on the synthetic band error (B2 +1.13 [0.95, 1.34], B3 +1.55 [1.26, 1.86]).
- **Post hoc, not part of the frozen rule.**
  - `thin_loss` is edge detail *relative to* interior detail (1 − edge HF retention / interior HF retention), so restoring the interior raises it by itself.
  - Absolute HF retention in the inner 0–6 px edge band rises from 0.61 (B0) to 0.82 (B1), 0.84 (B2) and 0.90 (B3).
  - The condition 4 failure therefore reflects how the measure is normalised, not edge damage. Edges stay below interior retention because the mask feathering (σ = 2 px) mixes in BokehDiff pixels.
  - Under a boundary rule using absolute edge retention, B1 would meet conditions 1–4, and B2 and B3 would still lose to B1. The plan's fallback would then confirm B1, simple pixel restoration. That was **not run**: changing the rule after seeing results would need the user's decision and an untouched confirmation.

**Reading (bounded to BokehDiff 38ff937 small, these 20 + 12 development scenes, privileged focus masks equal to BiRefNet's).**
- Simply pasting the original in-focus pixels back over calibrated BokehDiff raised joint success from 0.33 to 0.85 (real) and 1.00 (synthetic), with no blur loss. It also cut boundary error against independent physical references by about half.
- The editor-side corrections (fine-detail restore, zero-request residual) **did not beat simple restoration** on boundaries, the measure on which they could have.
- The audit locates the loss in the jointly trained zero-request pass, not in the blur request or VAE precision. It could not separate encoder–decoder from denoiser, because BokehDiff's VAE is fine-tuned with its UNet.
- **Not established:** confirmation on fresh scenes, real boundary optics, automatic focus regions.

## Amendment 1: confirmation protocol for simple restoration (recorded Dec 1, 2026, after the Stage B results and before any confirmation output)
**Status of the original plan.**
- The frozen outcome stands and is not rewritten: **no correction selected; Stage C not run.**
- What follows is a *new* confirmation protocol, motivated by the development results and approved by the user after they were seen. It is reported as such.

**Why amend.**
- Condition 4's real-boundary part used `thin_loss` = 1 − (edge HF retention / interior HF retention).
- Because it is relative, it worsens whenever interior detail improves, even if the edge improves too.
- Post hoc, absolute edge retention rose from 0.61 (B0) to 0.82 (B1).

**Replacement measure: `edge_abs`.**
- Absolute HF retention (Gaussian σ = 1 high-pass energy, output / input) in the inner 0–6 px band of the focus region.
- Pass band [lo, hi], two-sided: softening lowers it and sharpening raises it.
- halo_sharp (depth-gated; validated in round 40) stays the outer-band measure. `thin_loss` is kept as a **secondary** result.

**Validation before use** (CPU, development and control images only: Study 14's 20 real development scenes and 12 synthetic development scenes; no method output enters).

| Case type | Cases |
|---|---|
| Correct (should pass) | identity; background-only disk blur r = 4 / 8 / 12 outside the unfeathered focus region, so the edge band is untouched |
| Edge softening (should fail low) | Gaussian σ = 0.7 and 1.0 inside the 0–6 px edge band only |
| Edge sharpening (should fail high) | unsharp mask, amount 1, σ = 1, inside the edge band only |
| Halo (must move halo_sharp, not `edge_abs`) | background blurred except a 2–12 px outer ring left sharp |

- **Thresholds:** lo = midpoint between the smallest correct value and the largest softened value; hi = midpoint between the largest correct value and the smallest sharpened value. Fixed on the 20 real development scenes.
- **Gate** (on the same set plus the synthetic controls): `edge_abs` must pass ≥ 95% of correct cases and fail ≥ 95% of softened and sharpened cases. halo_sharp must rise on halo cases by ≥ 2× its largest |value| on correct cases.
- If `edge_abs` fails the gate, confirmation still runs but reports boundaries descriptively, and no "no boundary harm" claim is made.

**Confirmation** (≤ 0.25 GPU-h).
- **Scenes:** the 11 untouched real confirmation scenes, plus synthetic d0–d3 (P version).
- **Arms:** **B1 against B0 only.**
  - B1's mask and feathering are exactly the development ones (BiRefNet focus region, σ = 2 px), with no tuning.
  - Renders: BD-monotone at 4 / 8 / 12 px (real) and PBD at 4 / 8 / 12 px (synthetic); zero-request renders are not needed.
- **B1 is confirmed if all hold:**
  1. joint success (on target and preserved) improves on B0 by ≥ +0.25, with the scene-bootstrap CI lower bound > 0;
  2. blur is kept (condition 1);
  3. over-sharpening is ≤ 10% of cells (condition 3);
  4. no boundary harm (amended): real `edge_abs` pass rate ≥ B0's − 0.05; median paired halo_sharp change ≤ +0.05; synthetic band error against the physical reference not worse than B0 by more than 10% (paired median).
- **Secondary:** `thin_loss`, seam (unvalidated) and interior errors.
- **Stated limit.** Focus regions are privileged and manually checked BiRefNet masks; the sharpness rule failed in 0 / 35. B1's quality depends on them. A positive result supports simple restoration with a correct focus region, not a benefit from an internal diffusion correction. Any later internal preservation method must beat B1.

**Deferred** (option 2): inspect `vae.ckpt` and the latent scaling to verify what the UNet bypass does. A base SDXL VAE round trip would then be a reference only, not a compression floor or a localisation of BokehDiff's loss.

**Amendment 1: `edge_abs` validation result** (CPU, before any confirmation output; `results/amend/validate.json`).
- **Thresholds** from the 20 real development scenes: lo 0.609, hi 2.07.
- **Gate failed:**
  - correct cases pass **0.89** (needed ≥ 0.95);
  - softened and sharpened cases fail 1.00;
  - halo_sharp **validated** (injected halo ≥ 1.10 against a correct maximum of 0.18).
- **All 14 failures** are synthetic background-only-blur controls (edge_abs 0.52–0.59). The σ = 1 high-pass in the inner 0–6 px band also sees the contrast step to the background just outside. Blurring that background correctly lowers the score, so `edge_abs` confounds boundary contrast with subject detail.
- **Per the amendment:** confirmation runs, boundaries are reported descriptively, and **no "no boundary harm" claim is made**. B1 is judged on conditions 1–3 only. The measure is not changed after seeing this.
- **Code aligned to the amendment text before launch:** `amend514.confirm` sets condition 4 to "not assessed" when `edge_abs` is invalid; it previously would still have counted the halo and band parts.

**Amendment 1: confirmation result** (Dec 1; A5000; 260 s ≈ 0.07 GPU-h; 45 renders; `results/amend/confirm.json`).
- **Scenes:** 11 untouched real + 4 synthetic. **B1 against B0**, with no tuning.

| | Joint | On target | Preserved | Synthetic band error vs physical ref | Real halo_sharp | edge_abs (descriptive) | thin_loss (secondary) |
|---|---|---|---|---|---|---|---|
| B0, real / synthetic | 0.39 / 0.25 | 0.79 / 1.00 | 0.39 / 0.25 | 6.16 | 0.175 | 0.53 | −0.02 |
| **B1**, real / synthetic | **0.79 / 1.00** | 0.79 / 1.00 | 1.00 / 1.00 | **2.70** | 0.188 | 0.76 | 0.18 |

- **Joint success, B1 − B0:** **+0.49 [+0.27, +0.71]** (15 scenes). Blur kept; no over-sharpening.
- **B1 is CONFIRMED on conditions 1–3.** Condition 4 is *not assessed*, because `edge_abs` failed its validation.
- **Boundaries, descriptive only:**
  - synthetic band error against the physical reference falls by a paired median of −3.19;
  - real halo_sharp changes by +0.009 (paired median), against a validated injected halo of ≥ 1.10;
  - `thin_loss` rises, as on development, because it is relative.
- **Caveats.**
  - B1's subject preservation is near 1.0 **by construction**: it pastes the input into the same region that preservation is measured on.
  - The substantive results are therefore that the blur is kept and that the synthetic boundaries improve against an independent physical reference.
  - The method depends on privileged, manually checked focus regions (BiRefNet masks); the automatic sharpness rule failed in 0 / 35.
  - These results support **simple pixel restoration with a correct focus region**, not a benefit from an internal diffusion correction (B2 and B3 lost to B1 on development).
  - Any later internal preservation method must beat B1.

**Amendment 1: reporting corrections and supported conclusion** (after review; no new runs).
- **What +0.49 is.** The **pooled** scene-level mean over all 15 confirmation scenes (11 real + 4 synthetic) of B1 − B0
  joint success, which is what the frozen decision used. It is **not** the real-only effect. Separately:
  - **real (11 scenes): +0.39 [+0.15, +0.64];**
  - **synthetic (4 scenes): +0.75 [+0.25, +1.00]**, with only 4 scenes.
- **What "no over-sharpening" means.** No subject hf_ratio above 1.30 relative to the input under the tested measure. It does
  not establish that the restored region is the photograph's correct focal region.
- **Supported conclusion.** With manually verified focus regions, pixel restoration preserves delivered blur and improves
  joint success on fresh scenes. Synthetic boundary error also improves descriptively, but **boundary safety is not
  confirmed** (no boundary measure passed validation for that claim).
- **Implication.**
  - Subject *interiors* can be restored exactly by copying pixels, so preserving interiors is no reason to steer BokehDiff internally.
  - An internal method would need a demonstrated, repeatable boundary failure of B1 (mixed or uncertain focus boundaries where copying creates a trade-off). That needs a validated boundary measure first; neither exists yet.
- **Focus regions.** Where the image is currently sharp differs from what the user wants kept in focus. For an editing tool, a user-selected subject is a legitimate input, so automatic focus recovery is a separate practical limitation, not this study's target.

## Checkpoint and interface inspection (deferred option 2, part 1; CPU only, no GPU run, Dec 1)
**What BokehDiff loads** (`inference_hf.py`, default `--variant small`, no `--resume_from_checkpoint`):
- `zcx65535/bokehdiff/small/pytorch_lora_weights.safetensors` (98.6 MB) via `load_lora_weights`, applied to the UNet;
- `small/vae.ckpt` (42.1 MB) via `vae.load_state_dict(..., strict=False)` on top of RealVisXL V5.0's VAE.

**Which VAE parameters changed** (`vae.ckpt` against the base RealVisXL VAE, 248 tensors).
- `vae.ckpt` holds **30 tensors, 10.5 M parameters, all in `encoder.*`**: conv_in, the encoder mid block (2 ResNets + attention) and conv_out.
- All 30 differ from the base; median relative change is 0.9%. The largest are `encoder.mid_block.resnets.0.conv2.weight` (60%), `resnets.1.conv2.weight` (38%) and the mid-block attention value projection (9%).
- **No unexpected keys**, so `strict=False` drops nothing.
- **The decoder, quant and post-quant convs and the rest of the encoder are the unchanged base RealVisXL VAE.**

**Latent scaling and the encoder–UNet–decoder interface.**
- **Encode:** `log_validation` encodes the input with the fine-tuned encoder, z = E'(x).mode() × 0.13025 (base `scaling_factor`).
- **Inference:** `TiledStableDiffusionXLPipeline` receives z as `latents` with custom `timesteps=[train_T]` (default 499). The scheduler is `DDPMScheduler.from_pretrained` on RealVisXL's scheduler config (scaled_linear 0.00085–0.012, epsilon prediction, no clipping or thresholding).
- **One step:** the UNet (with LoRA and PISA attention) predicts ε for z treated as **x_t at t = 499**. With a single custom timestep the DDPM step returns its x0 estimate, (z − √(1 − ᾱ)·ε̂)/√ᾱ with ᾱ₄₉₉ = 0.278 (√ᾱ = 0.527, √(1 − ᾱ) = 0.850), adding no noise at the final step.
- **Decode:** the result is divided by 0.13025 and decoded by the base decoder (fp32 upcast, since `force_upcast` = true).

**What this means for the failed bypass (P2).**
- P2 decoded z directly. In this interface z is a *noisy-sample-scale* latent: the pipeline always divides by √ᾱ ≈ 0.53 after subtracting the predicted noise.
- Decoding z directly should therefore lose contrast. Measured linear-light contrast (std ratio to the input): P2 0.58–0.67, against 0.98–1.00 for the full zero-request pass, on the 4 audit scenes. That is consistent with the scale mismatch.
- The fine-tuned encoder and the denoiser jointly produce the decodable latent. There is no UNet-free path in the deployed system, so P2 cannot locate the detail loss.

**Defensible references for a future audit (not run).**
- **Base-VAE round trip:** base encoder + base decoder, a reference for what this decoder can reproduce. It is not a compression floor of BokehDiff and does not localise its error.
- **"ε = 0" pass:** decode z / √ᾱ₄₉₉. It isolates the scale, not a component, because the encoder may be trained to put content in the part the UNet removes.
- Neither separates encoder from denoiser in a trained one-step system. A component claim would need ablations such as base encoder + BokehDiff UNet, with their own validation.

**Consequence for internal preservation methods.**
- Subject interiors are restored exactly by B1, so interior preservation is not a target for steering.
- A justified internal method needs a demonstrated, repeatable boundary failure of B1, at mixed or uncertain focus boundaries where copying creates a trade-off, measured with a boundary metric that has passed validation.
- Neither exists yet. Until both do, there is no clear target for a new internal intervention.
