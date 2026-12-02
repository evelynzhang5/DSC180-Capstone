# Study 13: where does calibrated diffusion blur editing still fail? (bounded queue; plan frozen Dec 1, 2026, before any preparation or method output on these scenes)

Branch `q2-general513` (off `q2-overlap512`). RTX A5000, medium class, course workspace mounted (`-W DSC180A_FA26_001 -v a5000 -l gpu-class=medium`). **≤ 6.0 GPU-h for the whole queue**, ledger per queue:

| Queue | Ceiling (GPU-h) |
|---|---|
| Q1 | 0.5 |
| Q2 | 2.0 |
| Q3 | 2.0 |
| Q4 | 1.0 |
| Q5 reserve | 0.5 (only for reruns caused by failed checks) |

A ceiling, not a target. No training. No rerun of completed studies.

**Objective.** Decide where calibrated diffusion-based blur editing (BokehDiff + round 45 controller) still fails on real photographs:
- **control selection**: which setting to request;
- **inputs**: depth, subject mask;
- **rendering**: what the editor does with correct inputs.

Glass and other overlapping content is one stress-test category, not the whole study. The output is one recommended next research question.

## Decisions carried forward (not revisited)
- **Experiment A** (`q2-overlap512`, commits `dbb12d3`, `f4fa307`) did not meet its gate, so **Experiment B does not launch**. Its existing results are reused, not rerun, for the synthetic-transmission question (Q3-D4).
- **C5** flags SEP-full only and does not invalidate unrelated comparisons. SEP is not an arm here.
- **No new steering work:** no NA-RFM, grounding, slider or free-activation sweeps.
- **Round 45's controller is frozen.**
  - `bokeh/controller/results/rule45.json` and `plan45.py` are used unchanged: gap from `fit42.gap` over all behind tiles, isotonic inverse, K clipped to [4, 64].
  - Round 40's fixed settings are used unchanged: `bokeh/common/results/stage3/mapping.json`, BokehDiff K 14.9 / 21.2 / 26.9 and Bokehlicious f/9.50 / 5.26 / 3.07 for 4 / 8 / 12 px.

## Inventory (Queue 0)

| Item | Status |
|---|---|
| BokehDiff repo `38ff937`, small weights, venv (workspace `bokehdiff-smoke/`) | available; renders 2.0 s on the A5000 at 768² (Experiment A) |
| fp32 PISA driver with in-call assertion (`bokeh/overlap512/bd512.py`, job lists) | available, reused unchanged |
| Bokehlicious repo, `checkpoints/small.pt`, `bkl-venv` (workspace) | available; round 40 driver `bkl40.py` (old repo, `q2-compare40`) |
| Depth Anything V2 Base, BiRefNet (hf-cache; BokehDiff `prepare_data.py`) | available. Depth Anything V2 **Large** not cached (downloaded only if Q3 runs) |
| Round 40 measures and regions (`bokeh/common/measures40.py`, `regions40.py`, `blur40.py`) | available; halo_sharp and thin_loss validated on synthetic controls (round 40 stage 2); rim and bleed exploratory |
| Round 45 controller (`rule45.json`, `plan45.py`, `fit42.gap`) | available, frozen |
| Experiment A outputs and checkpoints (`q2_separate47/run/{full,oracle}.pt`) | available; not used as arms here |
| **RealBokeh_3MP validation split**: 220 scenes, each an f/22 input plus real captures at 21 apertures (f/2.0 to f/20), with metadata | available (inputs cached; targets downloaded on the pod) |
| SD 1.5 depth-of-field reproduction (round 4), steering studies 5–11 | read; not used (no new steering) |

**Prior scene usage (checked).**
- RealBokeh **test** split: rounds 40 and 43 (selected scenes), and round 47's separator training (all f/22 inputs). It is not used here.
- RealBokeh **train** split: Bokehlicious's training data. It is not used.
- **Validation split:** 48 photos were Experiment A's flat textures, so they are excluded. The other **172 are unused** by every earlier study.
- Bokehlicious may have used the validation split for model selection, so it may have a mild in-domain advantage. This is reported, not corrected.

**Preservation measure already validated elsewhere.** `pres52` (study 10) is for SD 1.5 512 px generated scenes and is not transferable. Round 40's preservation measures (`measures40.preservation`) are reference-free but were never given pass thresholds. Q1 sets and validates them before any method is scored.

## Scenes and splits (`manifest513.json`, committed with this plan)
- **Order.** The 172 unused validation ids, permuted with `default_rng(513)`.
- **Categories.** Each was labelled from its f/22 thumbnail by an input-only visual review, before any preparation or output. Definitions are in the manifest.

  | Category | Candidates |
  |---|---|
  | opaque (compact opaque subject) | 42 |
  | thin (thin structures or depth boundaries) | 58 |
  | overlap (transparent or reflective surface at the focus: glass, bottles, mirror, windscreens) | 11 |
  | skip (no identifiable subject) | 61 |

- **Preparation**, on every labelled candidate: crop to 4:3 and Lanczos-resize to 1024 × 768 (round 40's `realbokeh40` rule), then BokehDiff's own `prepare_data.py` (Depth Anything V2 Base + BiRefNet), then `regions40.py` unchanged.
- **Eligibility (input-only).**
  - E1: mask covers 2–60% of the image and has ≥ 2,000 interior px (≥ 8 px inside the contour).
  - E2: ≥ 4 behind tiles (round 45's rule; even tiles select, odd tiles evaluate).
  - An ineligible scene is replaced by the next eligible scene of its category, in manifest order. Every ineligible scene is listed.
- **Assignment, walking manifest order per category:**

  | Set | opaque | thin | overlap |
  |---|---|---|---|
  | Development (Q1 threshold setting only) | first 2 eligible | first 2 eligible | none (too few) |
  | **Test (Q2)** | next 8 | next 8 | next 8 |
  | Confirmation (Q4, untouched until Q4) | next 4 | next 4 | next 4 |

  Overlap has 11 candidates. If fewer than 8 + 4 are eligible, test is filled first and the shortfall is reported, never replaced from another category.
- **Real-reference validity (not an exclusion from the main analysis).**
  - E3: the masked subject is the in-focus object in the real captures. The subject interior's high-frequency retention f/4.0 vs f/22 must be ≥ 0.6, and above the median behind-tile retention.
  - Scenes failing E3 stay in the input-only analysis but are left out of every comparison against a real capture. That uses the real capture only to confirm where the photographer focused, never to set a method's request.

## Q1: validate evaluation on these inputs (≤ 0.5 GPU-h)
GPU work: preparation, plus one zero-request render per method per test scene ("renderer floor", descriptive). Everything else is CPU on inputs, synthetic manipulations of the inputs, and the real captures. No method output enters a threshold.

- **V1, identity.** y = x passes preservation, and its blur is 0 or unmeasurable on every evaluation tile.
- **V2, known blur.** Masked post-processing at r = 4 / 8 / 12 px (definition in Q2) on every development and test input.
  - The estimator (`blur40`, evaluation tiles) must recover r within max(2, 0.2 r) in ≥ 90% of measurable cells.
  - Preservation must pass in ≥ 95%.
  - The same is checked for whole-image disk blur: blur recovered, preservation fails.
- **V3, discrimination.** Each must fail preservation:
  - subject softening (Gaussian σ = 0.7 and 1.0 on the whole image and on the subject only);
  - sharpening (unsharp mask, amount 1, σ = 1);
  - scene replacement (the next scene's input, resized);
  - whole-image disk blur r = 4.

  Subject-only softening must also read as background blur < 2 px or unmeasurable, so subject damage is not counted as background blur.
- **V4, real-capture sanity** (E3 scenes).
  - f/20 vs f/22: added blur ≤ 1 px or unmeasurable in ≥ 90% (the registration and exposure floor).
  - Measured real added blur is non-decreasing from f/16 to f/8 to f/4 to f/2.0 in ≥ 80% of scenes. This is reported; it gates only the real-reference comparisons.
- **V5, fixed regions.** Regions, tiles and masks are computed once from the inputs and hashed. Scoring asserts the same hash for every method.
- **V6, linear light.** Blur fits, real-reference errors and post-processing are in linear light (asserted in code).
- **Preservation rule** (subject interior ≥ 8 px inside the mask, reference = the input, `measures40.preservation`).
  - Measures: `hf_ratio`, `detail` and `colour_shift`.
  - Should-pass examples: identity, V2 masked blur, and on E3 scenes the real f/4.0 and f/8.0 captures (in-focus subject, real noise and exposure).
  - Should-fail examples: V3.
  - On the 4 development scenes, each threshold is the midpoint between the most extreme should-pass value and the least extreme should-fail value. A measure whose two groups overlap on development scenes is dropped.
  - Pass = every kept measure within its threshold (hf_ratio gets a two-sided band).
- **Q1 gate.**
  - The rule must classify ≥ 95% of should-pass and ≥ 95% of should-fail cases correctly on the **test** inputs, and V2 must hold.
  - If the preservation rule fails the gate, preservation is reported descriptively only, as continuous measures, and no joint "on target and preserved" claim is made.
  - If V2 fails, Q2 does not run.
  - Invalid measurement cells (no evaluation tiles, unmeasurable) are reported exclusions, never imputed.

## Q2: generalisation of the existing calibration (≤ 2.0 GPU-h; 24 test scenes, requests 4 / 8 / 12 px)

| Arm | Settings | Inputs |
|---|---|---|
| BD-fixed | round 40 frozen K per request | DA-V2 Base depth, BiRefNet focus |
| **BD-monotone** | round 45 frozen controller (`plan45`) | same |
| POST | masked post-processing, see below | BiRefNet mask |
| BKL | Bokehlicious small, round 40 frozen f-number per request | image only (chooses its own focus) |

- **BokehDiff driver:** `bd512.py` unchanged (fp32 PISA, training-convention disparity, focus = median prepared disparity in the mask, seed 0, processing short side ≥ 1024).
- **POST:** in linear light, y = m·x + (1 − m)·disk_r(x). m = the BiRefNet mask feathered with a Gaussian (σ = 1.5 px); disk = `measure18.disk(r)`, reflect padding.
- **BKL setting.** No new mapping is fitted: the frozen round 40 mapping comes from generated development scenes. It is applied unchanged and its budget is zero.

**Measures** (all per scene, then summarised per category with a scene bootstrap, 10,000 resamples, seed 0):
- **Target attainment:** delivered additional blur on the evaluation tiles within max(2, 0.2 r). Also absolute error |r̂ − r| on measurable cells. Coverage = measurable cells / all cells.
- **Subject preservation:** pass rate under the Q1 rule (or continuous measures if Q1 dropped it), plus hf_ratio, detail and colour_shift.
- **Joint success:** on target and preserved.
- **Boundaries:** `halo_sharp` (depth-gated) and `thin_loss` (validated on synthetic controls); rim and bleed are exploratory.
- **Against independent real references** (E3 scenes only, reported separately from attainment).
  - For each scene and request, the matched real capture is the aperture whose measured real added blur (evaluation tiles) is within tolerance of the request and closest to it. None within tolerance means no reference for that cell, and coverage is reported.
  - Linear-light MAE × 255 against it, raw and after a per-channel gain fit, in the subject interior, the boundary band (±16 px) and the behind tiles.
  - A requested level is not assumed to equal a real aperture's blur: only matched cells are compared.
- **Runtime:** render time, plus depth and mask preparation for BokehDiff and POST, all on the A5000.
- **Already-blurred inputs.** Every input is the f/22 capture. Blur is always *additional* blur relative to it; no absolute optical radius is claimed.

**Not pooled** with any earlier round (different criteria and scenes).

## Q3: controlled diagnosis (≤ 2.0 GPU-h; exploratory)

**Selection rule (frozen now, applied mechanically to Q2's BD-monotone results).**
- A test scene *fails* if BD-monotone is off target at any measurable request, fails preservation at any request, or is unmeasurable at every request.
- Walk the manifest order taking failures round-robin over overlap, thin and opaque, up to **6 scenes** (2 per category). Unfilled slots go to the next failures in manifest order.

**Interventions**, each changing one factor relative to BD-monotone, on all three requests:

| Id | Change | Held fixed | Control |
|---|---|---|---|
| D1 depth | Depth Anything V2 **Large** instead of Base (a stronger estimator; not "ground truth") | mask, renderer, controller rule | the controller's K is recomputed from the new depth on the same tiles; also rendered at the baseline K (fixed-K comparison), to separate geometry from setting |
| D2 mask | depth-consistent mask: pixels of the BiRefNet mask dilated 16 px whose Base disparity is within 0.10 of the focus, largest connected component | depth, renderer, controller rule (focus recomputed from the new mask) | also at the baseline K |
| D3 setting | bounded K search, K ∈ {4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64} | depth, mask, renderer | K chosen on the **selection** tiles (closest to the request), scored on the **evaluation** tiles; with < 2 selection tiles the result is descriptive |
| D4 transmission | true transmission | — | **not rerun:** Experiment A already answers this on synthetic overlap scenes (SEP-oracle vs SEP-full and BLEND). There is no true transmission for real scenes, so it is **blocked** for real scenes |

- Evaluation regions, tiles and the preservation rule stay those of the baseline: a changed mask is a method input, never a measurement region.
- **Attribution (exploratory).** For each failed cell, the first intervention, in the order D3, D1, D2, that brings it within tolerance without a new preservation failure.
  - D3 is the "control can reach it" test. If D3 does not reach it, the cell is recorded as a renderer limit at these inputs.

## Q4: conditional confirmation (≤ 1.0 GPU-h)
- **Runs only if** a Q3 intervention that needs no target image, no true layers and no oracle depth fixes ≥ 50% of the diagnostic scenes' failed cells with no added preservation failure. Eligible corrections:
  - D1 (a different off-the-shelf depth model);
  - D2 (a mask rule);
  - D3's *deployable* form: render-measure-select on the image's own selection tiles, with no reference.
- If several qualify, the one fixing the most failed cells is used, D1 before D2 before D3 on ties.
- **Frozen correction rule:** applied to the 12 untouched confirmation scenes against BD-monotone.
- **Decision:** scene-mean joint success (on target and preserved) improves by ≥ +0.15 with a bootstrap CI lower bound > 0, and preservation pass rate drops by ≤ 0.05.
- Report blur accuracy and preservation jointly, plus the correction's cost (renders per image).
- If the only correction that helps needs oracle inputs or the target image, Q4 is skipped and the missing estimation capability is reported.

## Q5: report and stop (≤ 0.5 GPU-h reserve)
- **Report contents:**
  - results by category and method;
  - blur error against preservation plots;
  - fixed-order image grids, failures included;
  - a coverage and exclusion table;
  - a diagnosis separating control, input and renderer limits;
  - one recommended next research question.
- **Stop:** pod deleted at the end or on an unrecoverable failure.
- **Logs:** under `$HOME/runs/`; small result files go into `results/`.

## Not tested
- Generators other than RealVisXL (no generated scenes here).
- Foreground defocus.
- Refocusing.
- Absolute optical radius.
- Real transmission maps.
- Model training of any kind.

## Implementation notes (recorded before launch; no output from these scenes existed)
1. **Preservation thresholds, made mechanical.** Each threshold side uses the should-fail cases it targets:
   - hf_ratio low side: softening (whole and subject-only) and whole-image blur;
   - hf_ratio high side: sharpening;
   - detail and colour_shift: scene replacement.

   The rule counts as valid only if the low hf_ratio side exists, since softening is the main risk, and the test-set gate holds.
2. **Zero-request renders.** BD at K = 0 and Bokehlicious at f/20 run in Q2's job lists, so they count against Q2's
   budget. They are descriptive.
3. **Controller calls.** The monotone K is computed in `jobs513.py` with `plan45`/`fit42.gap`'s definitions and
   `fit45.plan_K` on `rule45.json`. The formulas are identical; `plan45.py` itself is not called because its output paths
   are round 45's.
4. **Smoke chain.** First 4 labelled candidates per category; test scenes truncated to 2; r = 4 only. It runs before the full queue in the same pod.
5. **Real added blur** of every aperture is measured on each dev and test scene's evaluation tiles in Q1
   (`realblur513.json`). Q4 uses no real references.
6. **Runtime.**
   - BokehDiff end to end = median render time + median Depth Anything V2 Base + median BiRefNet time, all on the A5000 with models loaded.
   - POST = BiRefNet time; its CPU blur is not timed.
   - Bokehlicious = render time.
7. **D2 mask input.** The rule takes the BiRefNet mask at ≥ 0.5 (image size) and the stored depth after BokehDiff's
   preprocessing.
8. **Dry run.** Preparation, Q1–Q4 and every Q4 branch (D1, D2, D3) ran end to end on CPU. It used the real local inputs with
   stand-in depth, masks, captures and renders (test only, not results). One bug was fixed: Q3 selection now skips
   scenes without Q2 rows.
9. **Smoke-found fix (before any full-queue output).** Validation scenes carry different aperture subsets; one has only
   f/2.0, 3.2, 4.5, 5.0 and 5.6. Q1 had assumed f/4, f/8 and f/20 exist, and crashed. Fixed:
   - E3 uses the available aperture closest to f/4 in [2.8, 5.6].
   - The real should-pass cases are that capture plus the available aperture closest to f/8 in [6.3, 11].
   - The V4 floor uses the narrowest available aperture ≥ f/16; scenes without one are skipped.
   - V4 monotonicity runs over all available apertures from narrow to wide.
   - Real-reference matching already used whatever apertures exist.
   - Smoke observations so far concern data availability only: 4 of 12 smoke scenes were ineligible, and in 3 of 4 the
     mask disagrees with the real focus (E3).

## Results (Dec 1, 2026; A5000, medium class, workspace mounted)

**Run.**
- Smoke run 1 crashed in Q1 on missing apertures (about 0.03 GPU-h; fix recorded above as note 9).
- Session 2: 2,228 s for smoke plus full queue.
- **Total ≈ 0.65 of 6.0 GPU-h.** By queue: Q1 453 s, Q2 894 s, Q3 599 s, Q4 not run.
- Every BokehDiff render ran with fp32 PISA (assertion held); no ledger cap was reached.
- Files: `results/` (`Q1/q1513.json`, `Q2/q2513.json` with every cell, `Q3/*`, `splits513.json`,
  `realblur513.json`, `log_general513.txt`, `figures/`).

**Coverage and exclusions.**
- 111 labelled candidates were prepared.
- 36 were ineligible: 30 failed E1 (mask), 22 failed E2 (< 4 behind tiles), some failed both. By category: 29 thin, 7 opaque.
- Filled: development 2 + 2; **test 8 / 8 / 8**; confirmation 4 / 4 / 3 (overlap 1 short; it would have been reported).
- Measurable Q2 cells: BD-fixed 70 / 72, BD-monotone 71 / 72, POST 72 / 72, BKL 57 / 72.

**Q1: measurement validation.**
- **V2 passed:** known masked blur was recovered within tolerance in 72 / 72 cells; whole-image blur r = 4 was recovered and
  failed preservation in every case.
- Subject-only softening never read as background blur (< 2 px or unmeasurable in 100%). Identity read ≤ 1 px everywhere.
- **Preservation rule: valid.**
  - Thresholds from the 4 development scenes: hf_ratio ≥ 0.656 and ≤ 2.08, detail ≤ 25.5, colour shift ≤ 9.7.
  - On the test inputs it passed 98% of should-pass cases (one real capture failed) and failed 100% of should-fail cases.
  - In practice only the hf_ratio low side ever fired.
- **Real-capture references: not valid under the frozen gate**, so every real-reference comparison is skipped.
  - V4 floor 0.67 (needed 0.90). In a third of E3 scenes the narrowest real aperture (≥ f/16) already differs from the f/22
    input by > 1 px of fitted blur (registration or exposure).
  - Monotonicity 0.89. Only 9 / 24 test scenes passed E3: in most scenes the BiRefNet mask is not the object the
    photographer focused on.

**Q2: generalisation of the existing calibration (24 real test scenes; scene means, 95% bootstrap CI).**

| Arm | On target | Preserved | Joint | Median abs. blur error | End-to-end time |
|---|---|---|---|---|---|
| BD-fixed (round 40) | 0.32 [0.17, 0.49] | 0.44 [0.28, 0.61] | 0.19 [0.07, 0.35] | 4.0 px | 3.4 s |
| **BD-monotone (round 45)** | **0.78 [0.62, 0.92]** | 0.42 [0.25, 0.58] | 0.31 [0.15, 0.46] | 1.4 px | 3.4 s |
| POST (masked disk blur) | 1.00 | 1.00 | 1.00 | 0.01 px | 0.33 s + CPU blur |
| BKL (round 40 f-numbers) | 0.31 [0.17, 0.44] | 0.51 [0.33, 0.68] | 0.14 [0.06, 0.24] | 3.7 px | 0.11 s |

By category (on target / preserved / joint):

| Arm | opaque | thin | overlap |
|---|---|---|---|
| BD-fixed | 0.29 / 0.50 / 0.12 | 0.50 / 0.42 / 0.33 | 0.17 / 0.42 / 0.12 |
| BD-monotone | 0.79 / 0.42 / 0.33 | 0.92 / 0.38 / 0.33 | 0.62 / 0.46 / 0.25 |
| BKL | 0.21 / 0.46 / 0.08 | 0.38 / 0.67 / 0.21 | 0.33 / 0.42 / 0.12 |

- **BD-monotone by request** (on target / preserved): 4 px 0.83 / 0.54; 8 px 0.75 / 0.42; 12 px 0.75 / 0.29.
- **POST scores perfectly by construction.**
  - The subject interior is untouched, and its blur is the same disk blur the estimator fits.
  - It is an anchor, not evidence of better optics. It ignores depth (it blurs the foreground too), and its boundary thin-structure loss is the highest of all arms (`thin_loss` median 0.39, against 0.03 for BD-monotone and 0.12 for BKL).
- **Renderer floor (zero request).**
  - BokehDiff at K = 0 preserves the subject in only **9 / 24** scenes (median hf_ratio 0.64). Bokehlicious at f/20 preserves it in 24 / 24 (1.00).
  - The processing-size resize round trip alone keeps 0.89 (CPU check, after the run; it passes).
  - So most of the subject-detail loss comes from BokehDiff's own encode, one-step denoise and decode, not from the blur request or the resize.
- **Size of the preservation failures.**
  - All 42 BD-monotone failures are on hf_ratio's low side: no colour or structure failure.
  - They are mild. Median 0.63; 22 of the 42 lie in [0.50, 0.656). Real re-captures of the same in-focus subject range 0.70–1.30; a σ = 0.7 Gaussian on the subject gives 0.28.
  - At thumbnail size the subjects look intact (`figures/q2_grid_*.png`). The loss is pixel-scale texture and noise.
  - Graded preservation would tell this better than a pass/fail line placed between 0.70 and 0.28.

**Q3: controlled diagnosis (exploratory; 6 scenes v79, v22, v42, v211, v70, v11 by the frozen rule; 16 failed cells).**
- **Attribution:**
  - 12 / 16 cells are **renderer limits at these inputs**: no intervention fixed them, all preservation (detail) failures.
  - 3 were fixed by D1 (Depth Anything V2 Large), all over-blur cells in v211 and v70.
  - 1 was fixed by D3 (setting search).
- **Q4 condition per intervention:**
  - D1 fixed 3 / 16 (0.19); D2 0 / 16, with 1 added preservation failure; D3 1 / 16, with 1 added.
  - None reached 0.5, so **Q4 was skipped** by the frozen rule.
- **D2's depth-consistent mask** covered only 25–37% of BiRefNet's mask (IoU) in 4 / 6 scenes. Yet changing the mask fixed no cell.
- **D4** (true transmission) was not rerun. Experiment A already showed on synthetic scenes that with true transmission, external compositing removes most overlap error. There is no true transmission for real scenes.

**Diagnosis (bounded to BokehDiff 38ff937 small, these 24 RealBokeh validation scenes at 1024 × 768, requests 4–12 px).**
**Headline (after review).** On these 24 scenes, calibrated BokehDiff delivers the requested blur much more often than the
fixed setting. But subject-detail loss, already present at zero request, limits joint success. The tested input
corrections resolved relatively few failures.

- **Control.**
  - The frozen round 45 controller reaches the request in 0.78 of cells, against 0.32 fixed (median error 1.4 px).
  - Some misses remain, mostly over-blur on overlap scenes (0.62).
  - This is not "control solved": 22% of requests still miss.
- **Inputs.**
  - On 6 exploratory diagnostic scenes, a stronger depth model fixed 3 of 16 failed cells and the depth-consistent mask fixed none.
  - This does **not** show that inputs are unimportant. The diagnosis covered six scenes, and the masks disagree with the
    photographer's focus in 15 / 24 scenes (E3).
- **Rendering.**
  - BokehDiff loses pixel-scale subject detail even at zero request, and none of the tested corrections removed it.
  - It is mild (median 0.63 of the input's high-frequency energy, below the 0.70–1.30 range of real re-captures).
  - These results identify the **full pipeline**, not which component causes the loss: preprocessing, the VAE encoder–decoder,
    or the one-step denoiser.

**Recommended next research question.** Can the in-focus region keep the input's pixel-scale detail while BokehDiff still
supplies the blur? For example, transfer the input's high frequencies back inside a validated focus region, or treat
BokehDiff's output only as the background layer. The success criterion is the joint one here, with graded rather than
pass/fail preservation. It must also show that boundary quality does not fall to POST's level (thin_loss). It needs:
- a reliable real reference: this study found registration and exposure too inconsistent to use the real captures;
- a focus-region estimate that agrees with real focus (E3 failed in 15 / 24 scenes).

Not supported by these results: training a new editor, or any claim about real optical boundary quality (no valid real
reference).
