# Working on this project

Practical notes moved out of the main README: pitfalls, how to run things, conventions.

## Pitfalls we hit (read before writing new code)

1. **The DDIM update form decides whether an x̂0 edit survives.** Recomputing ε from the edited x̂0 (upstream NA-RFM's
   rule) passes only 5–13% of the edit to the next latent at late steps; TFG's form
   `x_prev = DDIM(z_t, ε) + √ᾱ_prev · Δx̂0` passes 79–96%. Weak late effects in rounds 48–50 are partly this, not
   "diffusion erases late edits". `steering/steer51/target51.py:step` has both, with a propagation probe.
2. **Guided sampling is not bitwise reproducible.** The VAE decoder's memory-efficient attention backward is
   non-deterministic: the same guided sample differs by mean 0.19, max ~49 grey levels (14% of pixels) between runs;
   `torch.use_deterministic_algorithms` does not fix it. Unguided sampling is exact. Use tolerances, and measure
   run-to-run outcome flips before reading small differences (`steering/steer51/det52.py`).
3. **A predictor's static accuracy says nothing about its gradients.** Every learned blur score we tried was "hacked"
   by texture/edge changes under optimisation. Test gradient following (ascent to a target, checked by an independent
   measure) before running guided sampling.
4. **Random-direction controls must be matched on output change**, not on feature norm (round 50/51 B).
5. **Measurement:** compare lens blur in linear light; measure scene change against a *blur-matched* reference; the old
   "DINO on the subject box + background contrast" criterion fails both ways (it failed the post-processing operation
   7/32 times and passed 4/5 visible subject changes). Use G1's repaired criterion (`steering/steer51/pres52.py`,
   thresholds in `outputs/steer51/d/pres/pres.json`). "Passes the criterion" ≠ "unchanged".
6. **Post-processing is also the reference** that blur and preservation are measured against, so its scores are partly
   circular; depth variation, boundaries and optical look need an independent reference.
7. **BokehDiff's PISA attention runs in fp16**, which makes weak blur jump in steps.

## Running experiments

- **Every run, including smoke tests, goes on a DSMLP GPU pod.** Locally: syntax checks, CPU dry runs, analysis of
  pulled outputs. See [docs/dsmlp.md](dsmlp.md).
- **Setup on the pod:** `pip install --user -r steering/sd_dof/requirements.txt pyarrow`, then
  `bash scripts/setup_narfm.sh`. Environment used by the round-51 launchers: `HF_HUB_OFFLINE=1`,
  `HF_HOME=$HOME/hf-cache`, `P48_OUT=$PWD/outputs/pareto48L`.
- **Inputs a new round needs from DSMLP** (not in git): `outputs/pareto48L/` (SD references, masks, CamEdit pairs),
  `outputs/steer51/d/` (round-51 scenes, references, regions, F2/F3 outputs). Copy them from the previous user's
  DSMLP home, or regenerate with `gen51.py`.
- **Round-48 NA-RFM checkpoints are public** (GitHub release
  [`narfm-r48`](https://github.com/evelynzhang5/DSC180-Capstone/releases/tag/narfm-r48), CC BY-NC 4.0 because they
  are derived from CamEdit50K): [`directions.pt`](https://github.com/evelynzhang5/DSC180-Capstone/releases/download/narfm-r48/directions.pt)
  (mid / attn / late RFM directions) and
  [`na_filters.pt`](https://github.com/evelynzhang5/DSC180-Capstone/releases/download/narfm-r48/na_filters.pt)
  (noise-alignment filters), with SHA-256 sums. Put both in `outputs/pareto48L/narfm/`; the release notes describe
  their contents.
- **Generator settings everywhere:** SD 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`), DDIM 50 steps, CFG 7.5,
  512 px, fp16 latents, fp32 VAE decoder.
- **GPU time is budgeted.** Each round keeps a ledger (`outputs/<round>/.../ledger.json`) with per-stage caps; scripts
  check it before every unit of work and stop at the cap.
- BokehDiff scripts run inside BokehDiff's own repo and environment ([docs/bokehdiff.md](bokehdiff.md)).

## How we work (keep doing this)

- **Freeze before running.** Each stage's question, data, metric, decision rule and budget are written into the
  round README and committed *before* the GPU run. Changes after a run starts are written as dated amendments, never
  silent edits.
- **Development vs confirmation.** Choose settings on development scenes only; confirm once on fresh scenes; never
  pick a checkpoint or setting after looking at the confirmation result.
- **Scope claims to what was tested;** report every eligible scene in the denominator (unmeasurable = failure), with
  Wilson intervals and exact tests, and state multiple-comparison adjustments.
- **Look at the images.** Automated scores get a blinded visual review; disagreements are reported, not resolved by
  picking one.
- One branch per round, off `main`; `main` keeps this index.

## Data still untouched

- **Data still untouched (keep it that way until a confirmation is frozen):** the 12 held-out prompts
  (`steering/pareto48/prompts48.py`) and the CamEdit **test** split. F3's 36 prompts and the select/test scenes of
  round 51 are now *used*; make new prompts for confirmation (see `steering/steer51/prompts51.py`, which checks overlap).
