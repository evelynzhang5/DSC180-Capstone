"""Study 3 F3: confirmation of explicit-target guidance on fresh scenes (README F3; frozen before any F3 generation).

Configuration = F2 unchanged: UPDATE=tfg (x_prev = DDIM(z, eps) + sqrt(abar_prev) Delta0, base step bitwise the
unsteered sampler), strength g3 (eta 0.009 x ||x0||, 5 iterations per guided step), window 34-44 (45-49 unguided),
SD 1.5 DDIM 50 CFG 7.5 at 512, target = q8(alpha y + (1 - alpha) disk_sub(y, 3)).

Per scene (prompts51.cases("f3"), seeds 601-636):
  1. unsteered reference y = target51.sample(eta 0) (the F2 'none' arm; identical arithmetic) and its masks
  2. eligibility from y only: subject area >= 0.005 and background area >= 0.02 (the study 3 rule)
  3. eligible scenes: target, guided g3 sample, measurement (eval51 / F), and the post-processing baseline
     (the target itself, i.e. the defining operation applied to y, measured the same way)
The log prints progress only (no metrics), so the visual review can be done before any metric is read.
Ledger stage F3 (cap 0.8 GPU-h), counting reference generation, masks, targets, guidance and measurement.
usage (repo root, GPU pod):  UPDATE=tfg P48_OUT=outputs/pareto48L python steering/steer51/f3_51.py
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["UPDATE"] = "tfg"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import target51 as T  # noqa: E402
import prompts51       # noqa: E402
import numpy as np     # noqa: E402
import torch           # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_erosion  # noqa: E402

E, N = T.E, T.N
Mx = N.Mx
N.CAP, N.CAP_TOTAL = dict(N.CAP, F3=0.8), N.CAP_TOTAL + 0.8
FO = E.D / "f3"
ARM, ETA = "g3", T.ARMS["g3"]
assert T.UPDATE == "tfg" and T.WINDOW == list(range(34, 45)) and T.ITERS == 5 and ETA == 0.009


def log(msg):
    E.C.log(f"[f3] {msg}")


def subj_change(a, y, sj):
    """Subject pixel change vs the reference: mean |delta| on the subject mask, on its interior (eroded 8 px), and the
    fraction of subject pixels whose max-channel |delta| exceeds 10 grey levels."""
    d = np.abs(a.astype(np.float64) - y.astype(np.float64))
    inner = binary_erosion(sj, iterations=8)
    return dict(subj_mae=float(d[sj].mean()), subj_mae_interior=float(d[inner].mean()) if inner.any() else None,
                subj_frac_gt10=float((d.max(-1)[sj] > 10).mean()))


def main():
    FO.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    L.stage = "F3"
    rn = N.RN.Ctx()
    sd, M = rn.sd, rn.M
    A = E.Asc(sd, M)
    store = FO / "f3.json"
    res = json.loads(store.read_text()) if store.exists() else dict(config=dict(update=T.UPDATE, arm=ARM, eta=ETA,
                                                                                 window=T.WINDOW, iters=T.ITERS),
                                                                    scenes={})
    cases = prompts51.cases("f3")
    for i, (cid, prompt, noun, seed) in enumerate(cases):
        if cid in res["scenes"] and res["scenes"][cid].get("done"):
            continue
        if L.left("F3") <= 0:
            log("budget reached; remaining scenes recorded as incomplete")
            res["incomplete"] = True
            break
        od = FO / "scenes" / cid
        od.mkdir(parents=True, exist_ok=True)
        rec = dict(prompt=prompt, noun=noun, seed=seed)
        t0 = time.time()
        y, _ = T.sample(sd, A, prompt, seed, None, 0.0)                       # unsteered reference
        Image.fromarray(T.u8(y)).save(od / "final.png")
        R = Mx.regions(M, Mx.arr(y), noun)
        Mx.save_regions(od / "regions.npz", R)
        rec.update(subj_area=R["subj_area"], bg_area=R["bg_area"], n_tiles=len(R["tiles"]),
                   eligible=bool(R["subj_area"] >= 0.005 and R["bg_area"] >= 0.02), s_reference=time.time() - t0)
        if rec["eligible"]:
            t1 = time.time()
            al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
            tgt = T.target_of(np.ascontiguousarray(y), al)
            tgt_u8 = tgt.permute(1, 2, 0).cpu().numpy()
            Image.fromarray(T.u8(tgt_u8)).save(od / "target.png")
            rec["s_target"] = time.time() - t1
            t2 = time.time()
            g, xend = T.sample(sd, A, prompt, seed, (tgt / 255)[None], ETA)
            Image.fromarray(T.u8(g)).save(od / f"{ARM}_final.png")
            Image.fromarray(T.u8(xend)).save(od / f"{ARM}_xend.png")
            rec["s_guided"] = time.time() - t2
            yf = y.astype(np.float64)
            f = A.measure(yf, g.astype(np.float64), R, T.T_BLUR, float("nan"))
            x = A.measure(yf, np.asarray(xend).astype(np.float64), R, T.T_BLUR, float("nan"))
            b = A.measure(yf, tgt_u8.astype(np.float64), R, T.T_BLUR, float("nan"))
            sj, bg = R["subject"].astype(bool), R["background"].astype(bool)
            tl = tgt_u8.astype(np.float64)
            rec.update(final=f, xend=x, outcome=T.classify(f, x), baseline=b,
                       baseline_success=bool(b["measurable"] and b["on_target"] and b["preserved"] and b["structure"]),
                       guided_subject=subj_change(g, y, sj), baseline_subject=subj_change(tgt_u8, y, sj),
                       mae_to_target_bg=float(np.abs(g.astype(np.float64) - tl)[bg].mean()),
                       mae_ref_to_target_bg=float(np.abs(yf - tl)[bg].mean()))
        rec["seconds"] = time.time() - t0
        rec["done"] = True
        res["scenes"][cid] = rec
        store.write_text(json.dumps(res, indent=1, default=float))
        L.tick()
        log(f"{i + 1}/{len(cases)} {cid} {'eligible' if rec['eligible'] else 'excluded (masks)'} "
            f"({rec['seconds']:.0f} s; F3 {L.d['stage_h'].get('F3', 0):.2f} GPU-h)")
    else:
        res["incomplete"] = False
    store.write_text(json.dumps(res, indent=1, default=float))
    L.tick()
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
