# Experiment A (study 12): overlapping-surface defocus benchmark and audit of existing methods (plan frozen Dec 1, 2026, before any code or output)

Branch `q2-overlap512` (off `main`). RTX A5000 with the course workspace mounted. **≤ 2.0 GPU-h** total, tracked in a
ledger: A0 ≤ 0.6 GPU-h and A1 ≤ 1.4 GPU-h. No training in this experiment.

This is the first stage of the project direction set on Dec 1. The project asks whether a small conditioning module can
help a pretrained diffusion editor (BokehDiff) change background defocus while keeping surface detail at the same pixels.
**Experiment A comes before any training.** It decides whether that question is worth a training experiment (B) on this
benchmark. It does not test a new method.

**Main question.**
- Does a meaningful error remain after good calibration and simple compositing?
- Is that error concentrated in overlapping content?
- Would knowing the true layers remove it?

## What is new compared with rounds 46–47
- **The reference no longer comes from BokehDiff.**
  - Rounds 46–47 scored against α·F + (1 − α)·BokehDiff(background). That reference shares BokehDiff's own rendering of
    the background, so it rewards any method that composites around BokehDiff.
  - Here the reference is an **aperture-sampled, linear-light render of a layered scene** (below).
- **Backgrounds have depth structure.**
  - Behind every pane there are at least two background planes and a depth edge. The pane boundary crosses that edge.
  - So the reference differs from per-pixel compositing exactly where layered geometry matters.
  - With a single flat background, an aperture-sampled render reduces to α·F + (1 − α)·disk(B), which is just the
    compositing model.
- **Paired controls on the same background.**
  - No pane (N): the region a single depth describes correctly.
  - An opaque in-focus object in the pane's footprint (P): ordinary subject-in-focus use.
- **Scope of the reference.**
  - The reference is physically motivated, not ground truth from a camera. BokehDiff's own training data comes from a
    multi-plane aperture renderer of the same kind (`classical_renderer/mpi_multi_reverse.py` in its repo), so this is
    the model BokehDiff was trained to imitate.
  - Ours is a separate implementation (torch, written for this study).
  - Real aperture pairs are deferred to Experiment C.

## Fixed
- **Editor.**
  - BokehDiff at commit `38ff937…` with the small weights (`zcx65535/bokehdiff`).
  - Round 47's driver conventions: fp32 PISA with the in-call assertion; processing at a 1024 short side; output resized
    back.
  - Prompt "an excellent photo with a large aperture"; seed 0, except where A0 varies the seed.
- **Scale.**
  - Scenes are 768 × 768 px, the scale of round 46's composites, rule 45's targets and round 47's separator inference.
  - Layers are built at 768 + 2 × 32 px and cropped after rendering, so aperture shifts never reach a border.
- **Depth, in BokehDiff's processing convention (larger = nearer).** Fixed for every scene:
  - far plane d = 0.10;
  - mid plane d = 0.50;
  - pane / opaque object at the focus f = 0.95.
- **Requested blur.** The far-plane disk radius r ∈ {4, 8, 12} px at 768.
  - These are rule 45's targets. Tolerance: on target if |r̂ − r| ≤ max(2, 0.2 r), as `common40.TOL`.
  - The mid plane's radius follows the thin-lens ratio: r·(0.95 − 0.50)/(0.95 − 0.10) = 0.529 r. This matches
    BokehDiff's own conditioning, where coc = |d − f|·K/10 is linear in |d − f|.
- **Error unit.** Mean absolute error in linear light × 255, averaged over channels, as in rounds 46–47.

## Scenes (no selection on test scenes)
- **Source photos.**
  - RealBokeh_3MP **validation** split, f/22 inputs (`validation/in/*_f22.JPG`, 220 images, all-in-focus real photos).
  - Round 47's separator never saw this split: it trained on round 40/45 inputs and the RealBokeh **test** split.
  - Not ruled out: validation and test scenes may share locations.
- **Selection order.**
  - Images are taken in a seeded permutation (seed 512) of the sorted file list.
  - An image is eligible if at least 50% of its 64-px tiles (768 centre crop, linear light) have std ≥ 0.02. That keeps
    the background blur measurable.
  - Eligible images are assigned in order: far, mid, opaque texture for set 1, then set 2, and so on.
  - Ineligible images are skipped and listed.
- **Background sets.** 16 sets = 4 development (A0) + 12 test (A1). A set is the independent unit; each set uses three
  different photos.
- **Layers of a set.**
  - **Far plane:** a full-frame photo, α = 1.
  - **Mid plane:** a second photo inside a smooth random blob (a closed spline over 6–10 random radii, 1-px
    anti-aliased edge) covering 25–45% of the frame.
  - **Pane:** `synth47.random_pane` at 768.
  - Geometry is redrawn (rng seeded per set, up to 200 tries) until the blob covers 20–80% of the pane's area. The first
    valid draw is used.
- **Three variants of each set**, with identical far and mid layers:
  - **G (glass):** the pane carries one surface family from `synth47._layer` (α, F), in focus.
  - **N (no glass):** the pane is removed.
  - **P (opaque):** the pane footprint is an opaque in-focus object (α = 1) textured with the third photo.
- **Surface families.**
  - Test sets: 2 each of text (printed acrylic), strokes (window markings), dust (scratches), tint (tinted pane), grid
    and specular (light surface pattern), assigned in that order to test sets 1–12.
  - Development sets: text, strokes, tint, specular.
  - Families are drawn with fresh seeds; none of these scenes is a round 46/47 scene.
- **Inputs a method receives.**
  - The sharp image: a pinhole composite (r = 0), quantised to 8-bit sRGB.
  - The **pane mask**, a privileged region as in rounds 46–47.
  - Known-map methods also receive the true depth maps and, where stated, the true α.
  - No method receives the clean surface or background RGB, except the true-layer oracle.
- **Status after this experiment.** All 16 sets count as seen. They are not used as test scenes in B or C. B's held-out
  surface families are set in B's own plan.

## Reference renderer (`ref512.py`)
- **Aperture samples.** 1,024 points on the unit disk (sunflower pattern, random rotation, seed 0).
- **Per sample.**
  - Each layer k is shifted by r_k·u with bilinear sampling. In-focus layers do not move.
  - Layers are over-composited back to front in linear light: far, then mid, then pane or opaque object.
- **Output.** The mean over samples. R(G, r), R(N, r) and R(P, r) are rendered for every set and level.

## Methods (all at r ∈ {4, 8, 12}; seed 0)
| Id | Method | Information used |
|---|---|---|
| **CAL** | Calibrated BokehDiff as deployed: Depth Anything V2 depth with BokehDiff's preprocessing, focus = median estimated disparity in the pane mask, K from rule 45 using the estimated gap | sharp image + pane mask |
| **A** | BokehDiff, true single depth with the pane footprint at the focus (surface kept sharp) | known depth |
| **S** | BokehDiff, true single depth seen through the pane (background depth inside the pane) | known depth |
| **BLEND** | α·A + (1 − α)·S in linear light (round 46 "O") | known depth + true α |
| **SEP-full** | Round 47 separator `full.pt` → α̂, F̂, B̂; BokehDiff(B̂, S map); α̂·F̂ + (1 − α̂)·render | known depth + pane mask (practical layers) |
| **SEP-oracle** | Round 47 `oracle.pt` given the true α → F̂, B̂; BokehDiff(B̂, S map); α·F̂ + (1 − α)·render | known depth + true α |
| **OR-BD** | **True-layer oracle through BokehDiff:** α·F + (1 − α)·BokehDiff(true background, S map) | true layers (diagnostic) |
| **OR-PHYS** | Our renderer on the true background layers, composited as α·F + (1 − α)·render | true layers (code check: equals R by construction) |

- **K for the known-depth methods** (A, S, BLEND, SEP-*, OR-BD) comes from the A0 benchmark calibration. The maps are
  identical in every scene, so this is one K per requested radius.
- **CAL** uses rule 45 unchanged. It is the practical pipeline, and its K comes from its own estimated gap.
- **Separator inference** follows round 47: the input is the 768 composite plus the pane mask, outputs are at 768, and
  B̂ goes into BokehDiff as 8-bit sRGB.
- **Variants N and P.** All known-depth methods reduce to BokehDiff with the true single depth: S on N, A on P. This
  single render, **BD-true**, is the paired control. CAL is also rendered on N and P.
- **Runtime** is reported per method, including depth estimation and separator inference.

## Measures (`score512.py`, on saved outputs)
- **Regions**, inside the pane footprint, using the true α:
  - surface-dominant: α ≥ 0.8;
  - **overlap (mixed pixels):** 0.2 < α < 0.8;
  - transmission-dominant: α ≤ 0.2;
  - the whole footprint ("pane").
  - Outside the footprint: a band of ±16 px around the pane boundary, and everything else ("outside").
  - A region with fewer than 2,000 px is unavailable.
  - N and P use the same footprint geometry.
- **Error vs reference.** err_region(y) = MAE(y, R) × 255 in linear light.
- **Delivered blur** uses the `blur40` estimator (disk fit with gain and offset, R² ≥ 0.9, at least 2 good tiles).
  - **Outside the pane:** 64-px far-plane tiles at least 40 px from the mid blob and the pane. Fit input: the sharp
    image.
  - **Transmission patches inside the pane:** 64-px tiles with α ≤ 0.05 at every pixel, on the far plane and at least
    40 px from the blob. Fit input: the true sharp background. Coverage is reported.
  - No single radius is fitted to mixed pixels.
- **Surface detail.**
  - The correlation of high-pass (σ = 2) output and reference over pixels with α ≥ 0.2 (dilated 2 px) inside the pane.
  - The surface-region error above.
- **Separator quality.** |α̂ − α|, |F̂ − F| (α > 0.2) and |B̂ − B| in the pane, as in round 47.
- **Aggregation.**
  - Per set, the mean over the three levels (per level also reported).
  - Paired bootstrap over the 12 test sets (10,000 resamples, seed 0, 95% percentile CI).

## Pipeline checks (run first; a failure makes A0 or A1 not interpretable and stops that run)
- **C1, compositing.** OR-PHYS vs R: mean abs ≤ 0.1 (×255) in every region, on every development set and level.
- **C2, sampling noise.** R with 1,024 samples vs 2,048 samples (different rotation): mean abs ≤ 0.25 in every region.
- **C3, reference vs estimator.**
  - A single far plane rendered at r ∈ {4, 8, 12} matches the FFT convolution with `measure18.disk(r)` within mean
    abs ≤ 0.5.
  - The `blur40` estimator recovers r within 0.25 px (median over tiles).
- **C4, editor determinism.** Two renders with the same seed are identical (max diff 0), and the fp32 PISA assertion
  holds.
- **C5, separator checkpoints.** `full.pt` and `oracle.pt` load. On the N variants, mean α̂ in the pane is ≤ 0.05.
  Otherwise SEP-full is flagged; it is never dropped.

## A0: development stage (4 development sets; its outputs are frozen and committed before A1 launches)
1. **Checks C1–C5.**
2. **Benchmark calibration.**
   - BokehDiff with the true single depth on the N variants at K ∈ {4, 6, 8, 12, 16, 24, 32, 48, 64}.
   - Measure the delivered far-plane r̂ outside the pane.
   - Fit an isotonic curve of r̂ on K (`fit45.fit`, pooled over sets) and invert it for r ∈ {4, 8, 12}
     (`fit45.inverse`). The three K values go into `calib512.json`.
   - A level whose target exceeds the curve's maximum is **replaced** by the largest reachable whole-pixel radius ≥ 2 px
     below it. The replacement is recorded in `calib512.json` and applied to every method. No level is silently
     dropped.
3. **Measurement variability.**
   - Every BokehDiff render on the G variants at seeds {0, 1, 2}, all three levels: CAL, A, S and the backgrounds of
     SEP-full, SEP-oracle and OR-BD. BLEND reuses A and S; the separator is deterministic.
   - σ_seed(method) = the mean over development sets of the SD across seeds of the set-level pane error.
   - σ_ref = the C2 difference.
   - Both are written to `thresholds512.json`.
4. **Runtime and budget.**
   - Seconds per render are measured. If the projected A1 cost exceeds 1.4 GPU-h, A1 is **not** launched. The plan comes
     back with the projection; nothing is reduced automatically.

A0's outputs come only from development sets, so fixing the thresholds there satisfies "freeze thresholds after
measuring variability, before test outputs". Calibration curves, σ values and check results are committed before A1's
launch.

## A1: test stage (12 test sets, decision)
- **Strongest known-map baseline S\*.**
  - Among {A, S, BLEND, SEP-oracle}: the method with the lowest mean pane error on the G variants (test sets, all
    levels).
  - Choosing the best competitor after seeing test results can only make both criteria below harder to pass.
- **A1-1, overlap error exists** (relative to cases a single depth describes). All three must hold:
  - mean err_pane(S\*, G) ≥ 1.25 × max(mean err_pane(BD-true, N), mean err_pane(BD-true, P));
  - the paired CIs of G − N and G − P both exclude 0;
  - G is worse than both N and P in ≥ 8/12 sets.
- **A1-2, headroom with true layers.** OR-BD lowers err_pane on G compared with S\* when all hold:
  - by ≥ 25% (relative);
  - the paired CI excludes 0;
  - OR-BD is better in ≥ 8/12 sets;
  - the absolute mean reduction is ≥ 2 × σ_seed(S\*) from A0.

**Readings (frozen).**
- **A1-1 and A1-2 pass:** a meaningful overlap-specific error remains after good calibration and compositing, and the
  true layers would remove it through the frozen editor. Experiment B is justified on this benchmark, and its plan is
  drafted next (smoke test first). This is not evidence that a conditioning module can capture that headroom; B tests
  that.
- **A1-1 fails:** no meaningful overlap-concentrated error is established for the strongest known-map baseline under
  this reference. Do not train a new method for this benchmark.
- **A1-1 passes, A1-2 fails:** the overlap error is not removed even with true layers. It is attributed to BokehDiff's
  own rendering under this reference, not to the missing layer information. A conditioning module on the frozen editor
  receives less information than OR-BD, so B as planned is not justified. Stop and discuss whether the backbone itself
  is the target.
- **Any check fails:** not interpretable. Fix, record the fix here, relaunch.

**Reported, not decided.**
- Every method's error by region and level.
- The decomposition err(S\*) = [err(S\*) − err(OR-BD)] (layer information) + err(OR-BD) (editor's own rendering).
- Delivered blur outside and inside the pane, on target per level, coverage and failures.
- Surface-detail correlation.
- How far the practical methods (CAL, SEP-full) fall short of S\*.
- Separator quality.
- Per-family results. Each family has 2 sets, so these are descriptive only.
- Runtime.

## Budget
- Renders at about 3.1 s each (round 47's mean; A0 measures the A5000 time). BokehDiff renders per G variant: 6 (CAL,
  A, S and the SEP-full, SEP-oracle and OR-BD backgrounds; BLEND reuses A and S).
  - A0: 36 calibration renders + 4 sets × 3 levels × 3 seeds × 6 = 252;
  - A1: 12 sets × 3 levels × (6 on G + 2 on N + 2 on P) = 360.
- Estimate ≈ 0.55 GPU-h of rendering, plus model loads, reference rendering and scoring.
- Ledger cap: 2.0 GPU-h. A stage that reaches its cap stops and reports partial results as such.

## Not tested here
- Curved glass and refraction, strong reflections, deblurring, refocusing, and foreground (nearer than focus) blur.
- Estimated depth for the known-map methods. CAL is the only fully practical BokehDiff arm; SEP-full uses true depth
  for its background render.
- Real photographs and real aperture pairs (Experiment C). Other editors.
- Any trained conditioning (Experiment B, gated on this plan's readings).

## Planned implementation (written after this plan; any deviation is recorded here before launch)
- `scene512.py` (CPU): photo selection, layers, the G/N/P variants, maps, regions, `scenes512.json`.
- `ref512.py` (GPU, torch): the aperture renderer, references, OR-PHYS, checks C1–C3.
- `bd512.py` (BokehDiff repo as cwd): a round 47-style driver for every BokehDiff render; check C4.
- `sep512.py`: round 47 separator inference; check C5.
- `cal512.py`: the A0 calibration and thresholds.
- `score512.py`: measures, decision and report.
- `overlap512.sh`: the launcher. `STAGE=A0|A1`, `SMOKE=1` (one set, one level).
- The ledger follows the studies' `Ledger`.

## Implementation notes (recorded before launch; no output from the real scenes existed)
1. **CAL is not rendered on N.** Its focus rule needs an in-focus object (the median estimated disparity inside the
   pane mask), and N has none. CAL is rendered on G and P only. N's paired control is BD-true, as planned.
2. **One render serves two arms.** OR-BD's background render, BokehDiff(true background, S map), is the same input,
   map, K and seed as BD-true on N, so it is rendered once and used for both. A1 = 12 × 3 × (6 on G + 2 on P) = 288
   renders.
3. **CAL's gap.**
   - Rule 45's gap is the median |d − f| over behind tiles. Here the tiles are 64-px tiles (stride 64) entirely outside
     the pane mask dilated by 24 px, behind the focus (tile median d > f), with ≥ 90% of pixels at |d − f| ≥ 0.15.
     These are round 40's criteria without the texture ranking and the 8-tile cap.
   - If no tile qualifies, the gap is the median over all pixels outside the dilated mask, and this is flagged.
   - Depth model: Depth Anything V2 **Base**, the `prepare_data.py` default used in rounds 40–45.
4. **Ledger split revised.** A0 ≤ 0.75 GPU-h including its smoke chain, counted from pod session start. A1 ≤ 1.25
   GPU-h. The total stays 2.0. A0's budget projection compares against 1.25.
5. **Order and smoke chain.**
   - Test families cycle text, strokes, dust, tint, grid, specular over t01–t12.
   - The smoke chain (d0, r = 4, K ∈ {8, 32}, seed 0) runs first in the same pod; the full A0 runs only if every smoke
     step finishes.
   - References are rendered after the calibration fit, so a replaced level is rendered at its replacement radius.
6. **Tiles.**
   - Outside-pane blur tiles: a non-overlapping stride-64 grid at least 32 px from the border.
   - Inside-pane transmission tiles: a stride-32 scan, taken greedily without overlap.
   - The mid-plane blob is drawn as a 4× supersampled spline polygon.
7. **Seeds.** Each render's seed is passed both to `torch.manual_seed` and to the pipeline generator.
8. **CPU dry run on synthetic noise photos (test only, not results).** The scene builder, reference renderer and A0
   scoring ran end to end with a stand-in for BokehDiff. Renderer checks on that run: C1 3e-5, C2 0.004, C3 r̂ = 4.02 for
   r = 4.

## A0 results (Dec 1, 2026; A5000 medium class with the workspace mounted; development sets d0–d3 only)
- **Run.**
  - The smoke chain and then the full A0 ran in one pod. The session took about 0.29 GPU-h against the 0.75 cap. The
    full chain took 868 s.
  - Renders took 2.0 s on average (2.9 s at most), with every PISA call in fp32.
  - Files: `results/A0/` (`thresholds512.json`, `calib512.json`, `cal_plan.json`, `ref512.json`, `sep512.json`,
    `scenes512.json`, `log_a0.txt`).
  - The 220-file validation split gave 48 eligible photos; the skipped ones are listed in `scenes512.json`.
  - Launch note: no small-class A5000 exists (the first pod stayed Pending). The run used `-l gpu-class=medium` with
    `-W`, and the workspace mounted.
- **Checks.**
  - C1 max 3e-5 (≤ 0.1).
  - C2 max 0.021 (≤ 0.25).
  - C3: the single-plane render matches the disk within 0.017–0.056, and the estimator recovers 4.04, 8.02 and 12.01
    px. Passed.
  - C4: identical repeat render (max diff 0), and every PISA call was fp32.
  - **C5: flagged.** The mean α̂ in the pane on the no-glass versions was 0.006, **0.052**, 0.010 and 0.006 against
    ≤ 0.05; d1 is over by 0.002.
- **Benchmark calibration.**
  - Delivered far-plane blur against K is consistent across sets. For example, K = 12 gives 8.3–9.4 px.
  - K ≥ 48, and K = 32 on d3, are beyond the estimator's 24 px range (unmeasurable) and were dropped as the fit
    specifies.
  - Frozen K for r = 4 / 8 / 12 px: **7.74 / 11.20 / 14.33**. No level was replaced.
- **Seed variability.** σ_seed for the set-level pane error was 0.014–0.058 (×255) across the seven methods, and σ_ref
  was 0.006. So the "≥ 2 σ_seed" part of A1-2 is about 0.1, far below the 25% relative part.
- **CAL's deployed plan on development sets (descriptive).** The estimated gap fell back on d0 G, where no behind tile
  qualified, giving K 21–39. That is far above the benchmark calibration. On the other sets K was 8–28.
- **Budget.** A1 is projected at 0.52 GPU-h against its 1.25 cap.
- **Development errors (descriptive only; no decision is made on development sets).** Seed-0 pane error (×255) for
  d0–d3:

  | Method | d0 | d1 | d2 | d3 |
  |---|---|---|---|---|
  | CAL | 18.4 | 9.8 | 4.8 | 8.6 |
  | A | 17.3 | 11.1 | 5.0 | 12.3 |
  | S | 15.9 | 8.1 | 3.2 | 7.9 |
  | BLEND | 14.6 | 7.9 | 3.7 | 7.9 |
  | SEP-full | 13.3 | 11.4 | 5.4 | 8.7 |
  | SEP-oracle | 11.6 | 8.4 | 4.4 | 8.1 |
  | OR-BD | 11.0 | 6.8 | 2.1 | 7.5 |

- **C5 against the code (needs a decision before A1).**
  - The plan's C5 text says that if the condition fails, "SEP-full is flagged; it is never dropped".
  - `score512.py` instead counted C5 in `all_checks_pass`, which would make A1's reading "not interpretable".
  - SEP-full is not a candidate for S\* and enters neither A1-1 nor A1-2.
  - Proposed correction, to record before A1 if approved: C5 flags SEP-full and is excluded from `all_checks_pass`.
    Every SEP-full result is reported with the flag.

## Correction before A1 (approved Dec 1, before any test-set output)
- **C5 now follows the plan's own C5 text.** A C5 failure flags SEP-full (never dropped) and no longer counts toward
  `all_checks_pass`. Only C1–C4 decide whether a stage is interpretable (`score512.interpretable`).
- **SEP-full is flagged** in A1 (`sep_full_flagged_C5`) because of d1's 0.052. SEP-full enters neither A1-1 nor A1-2.
- **Launcher.** The A1 chain was added: separator, CAL depth, 288 test renders, references, decision. The ledger runs
  from session start with a 4,500 s cap (1.25 GPU-h).
- **Dry run.** The test-job and decision code was dry-run on synthetic photos with a stand-in for BokehDiff (test only).

## A1 results (Dec 1, 2026; 12 test sets t01–t12; A5000 medium class with the workspace mounted)
- **Run.**
  - 288 renders, partial = False, every PISA call fp32.
  - Total 1,031 s (about 0.29 GPU-h, cap 1.25), so the whole of Experiment A used about 0.58 GPU-h.
  - Files: `results/A1/` (`score512.json` holds every per-set, per-level and per-region number; `log_a1.txt`).
  - SEP-full is flagged by A0's C5 (d1). On the test N versions its mean α̂ in the pane was 0.002–0.033.
- **Strongest known-map baseline: S\* = SEP-oracle** (round 47 separator given the true α). Mean pane error (×255):

  | Method | Pane error |
  |---|---|
  | OR-BD | 3.91 |
  | SEP-oracle | 4.83 |
  | BLEND | 6.07 |
  | S | 6.32 |
  | SEP-full | 6.53 (flagged) |
  | CAL | 9.92 |
  | A | 10.20 |

- **A1-1 (overlap error exists): FAILS.**
  - S\*'s error on G is 4.83, against BD-true's 4.28 on N and 6.34 on P. The ratio to max(N, P) is 0.76 (needed ≥ 1.25); against N alone it is 1.13.
  - G − N = +0.55 [0.11, 1.05]: the CI excludes 0, but the effect is far below the threshold.
  - G − P = −1.51 [−3.37, +0.21].
  - G was worse than both N and P in 6/12 sets (needed 8).
  - The opaque in-focus object (P) had a *higher* error than the glass in 6/12 sets.
- **A1-2 (headroom with true layers): FAILS** (reported for completeness; the reading follows A1-1).
  - OR-BD is better than S\* in 12/12 sets, with paired difference −0.93 [−1.34, −0.57].
  - That is a 19% relative reduction, against the ≥ 25% required. The 2 σ_seed part (0.06) is met.
- **Frozen reading:** "A1-1 fails: no meaningful overlap-concentrated error is established for the strongest known-map
  baseline under this reference; do not train a new method for this benchmark." Experiment B as planned is therefore
  not started.
- **Reported, not decided (bounded to this benchmark).**
  - **Mixed-pixel error** (overlap region, 0.2 < α < 0.8):
    - The simple known-map methods are high: S 18.0, BLEND 13.9, A 12.9.
    - SEP-oracle is 5.1 and OR-BD 2.6.
    - With the true transparency, external separation and compositing already removes most of the overlap error.
  - **Surface-detail correlation** (median across levels): SEP-oracle 0.94–0.96 and OR-BD 0.93–0.97, against BLEND
    0.48–0.71, S 0.22–0.64 and CAL 0.33–0.56.
  - **Delivered far-plane blur outside the pane:** within tolerance for every known-depth method at every level.
    - For example, 3.9 / 8.9 / 11.8 px for S at 4 / 8 / 12 px.
    - CAL: 2.5 / 6.8 / 11.1 px.
  - **Transmission patches inside the pane** (4 sets measurable):
    - A leaves the background sharp (about 1.2 px at every level), as expected for the pane-at-focus map.
    - S, BLEND and SEP-* deliver close to the request.
  - **The practical gap is larger than the overlap gap.**
    - CAL (estimated depth) is at 9.92 and the flagged SEP-full (estimated α) at 6.53, against SEP-oracle's 4.83 with the
      true α.
    - On this benchmark most of the remaining error comes from not knowing the transparency and depth, not from how
      known maps are used.
    - This is an observation for planning, not a tested claim.
  - **Decomposition for S\*:** 0.93 from layer information (S\* − OR-BD) and 3.91 from the editor's own rendering
    (OR-BD vs the reference).
- **Not tested:** curved glass, reflections, refraction, foreground blur, real photographs, other editors, and families
  beyond the six used. The reference is a planar multi-plane aperture model, not camera ground truth.
