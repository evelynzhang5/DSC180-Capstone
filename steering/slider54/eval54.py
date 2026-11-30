"""Study 4 Stage C: development control test (README Stage C; code frozen before any Stage C output).
Per slider (render, camedit), on the 21 reused development scenes (round 51 select + test):
  grid       s in {0.5, 1, 2, 4} x schedule {all: steps 0-49, last25: 25-49, last16: 34-49}; s = 0 = the stored reference
  measured   every output against its own reference with round-51 G1 scoring: r, on target, subject (interior DINO /
             HF / SSIM), interior and band |delta|, background structure; success = on target and subject OK and
             background OK; unmeasurable = failure
  calibrate  per (slider, schedule): median r over the 21 scenes at s = 0, 0.5, 1, 2, 4 (nan-median over measurable
             outputs; a strength where fewer than 11 of 21 are measurable is "not interpretable" and ends the curve);
             running maximum; s* = linear interpolation at median r = 3 (s* = 4 and "does not reach 3 px" if never
             reached; "no curve" if the curve ends before any strength above 0)
  s* runs    21 scenes at each (slider, schedule, s*) [126 outputs], scored the same way
Images: JPEG q90 under outputs/slider54/eval/<slider>/<id>/<schedule>_s<s>.jpg. The log prints progress only.
Ledger stage C (cap 1.2 GPU-h); incomplete configurations are recorded. Analysis: report54.py.
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/slider54/eval54.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common54 as K  # noqa: E402
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402

E, N, T = K.E, K.N, K.T
import pres52 as Pm   # noqa: E402

N.CAP, N.CAP_TOTAL = dict(A=0.3, B=1.0, C=1.2, D=0.5, E=0.5), 3.5     # pres52's import raises the total; restore

EO = K.OUT / "eval"
SLIDERS = ("render", "camedit")
SCHED = {"all": 0, "last25": 25, "last16": 34}
GRID = (0.5, 1.0, 2.0, 4.0)


def score(P, th, y, x, R, al):
    s = P.score(y, x, R, al)
    s["subject_ok"] = bool(s["int_dino"] >= th["int_dino"]["lo"] and
                           th["int_hf"]["lo"] <= s["int_hf"] <= th["int_hf"]["hi"] and s["int_ssim"] >= th["int_ssim"]["lo"])
    s["bg_ok"] = bool(s["bg_struct"] >= th["bg_struct"]["lo"])
    s["measurable"] = bool(np.isfinite(s["r"]))
    s["on_target"] = bool(s["measurable"] and abs(s["r"] - T.T_BLUR) <= T.TOL)
    s["success"] = bool(s["on_target"] and s["subject_ok"] and s["bg_ok"])
    return s


def calibrate(res, sl, sch):
    pts = [(0.0, 0.0)]
    for s in GRID:
        r = [v["scores"].get(f"{sl}/{sch}/{s:g}", {}).get("r", np.nan) for v in res["scenes"].values()]
        r = np.array(r, float)
        if np.isfinite(r).sum() < 11:
            break
        pts.append((s, max(pts[-1][1], float(np.nanmedian(r)))))
    if len(pts) == 1:
        return dict(s_star=None, status="no curve", curve=pts)
    for (s0, r0), (s1, r1) in zip(pts, pts[1:]):
        if r1 >= 3 > r0:
            return dict(s_star=float(s0 + (3 - r0) / (r1 - r0) * (s1 - s0)), status="reaches 3 px", curve=pts)
    return dict(s_star=4.0, status="does not reach 3 px", curve=pts)


def run(phase, res, store, L, P, th, cases, todo):
    """todo: list of (slider, schedule, s) to generate for every scene."""
    for sl in SLIDERS:
        need = [(sc, s) for (x, sc, s) in todo if x == sl]
        if not need:
            continue
        rn = N.RN.Ctx()
        sd = rn.sd
        net = K.load_slider(sd, json.loads((K.OUT / "train.json").read_text())[sl]["weights"])
        for i, (split, cid) in enumerate(cases):
            rec = res["scenes"].setdefault(cid, dict(split=split, scores={}))
            miss = [(sc, s) for sc, s in need if f"{sl}/{sc}/{s:g}" not in rec["scores"]]
            if not miss:
                continue
            if L.left("C") <= 0:
                K.log("eval54", f"budget reached during {phase}; remaining configurations recorded as incomplete")
                res["incomplete"] = True
                store.write_text(json.dumps(res, indent=1, default=float))
                return False
            t0 = time.time()
            man = json.loads((E.D / split / "manifest.json").read_text())["scenes"][cid]
            d, R, al, _ = E.load_scene(split, cid)
            y = np.asarray(Image.open(d / "final.png").convert("RGB")).astype(np.float64)
            od = EO / sl / cid
            od.mkdir(parents=True, exist_ok=True)
            for sc, s in miss:
                x = np.asarray(K.sample(sd, net, man["prompt"], man["seed"], s, SCHED[sc])).astype(np.float64)
                Image.fromarray(x.astype(np.uint8)).save(od / f"{sc}_s{s:g}.jpg", quality=90)
                rec["scores"][f"{sl}/{sc}/{s:g}"] = score(P, th, y, x, R, al)
            rec.setdefault("seconds", 0.0)
            rec["seconds"] += time.time() - t0
            store.write_text(json.dumps(res, indent=1, default=float))
            L.tick()
            K.log("eval54", f"{phase} {sl} {i + 1}/21 {cid} ({time.time() - t0:.0f} s; C "
                            f"{L.d['stage_h'].get('C', 0):.2f} GPU-h)")
        del net, sd, rn
        torch.cuda.empty_cache()
    return True


def main():
    EO.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    L.stage = "C"
    rn0 = N.RN.Ctx()
    P = Pm.Pres(E.Asc(None, rn0.M), rn0.M)            # scoring models (DINOv2) only; no second SD copy
    th = json.loads((E.D / "pres" / "pres.json").read_text())["thresholds"]
    store = EO / "eval.json"
    res = json.loads(store.read_text()) if store.exists() else dict(grid=GRID, schedules=SCHED, scenes={})
    cases = [(s, c) for s in ("select", "test") for c in E.scenes(s)[0]]
    assert len(cases) == 21
    grid = [(sl, sc, s) for sl in SLIDERS for sc in SCHED for s in GRID]
    if not run("grid", res, store, L, P, th, cases, grid):
        return
    if "calibration" not in res:
        res["calibration"] = {f"{sl}/{sc}": calibrate(res, sl, sc) for sl in SLIDERS for sc in SCHED}
        store.write_text(json.dumps(res, indent=1, default=float))
        K.log("eval54", "calibration done")
    star = [(sl, sc, c["s_star"]) for k, c in res["calibration"].items() for sl, sc in [k.split("/")]
            if c["s_star"] is not None and c["s_star"] not in GRID]
    if not run("s_star", res, store, L, P, th, cases, star):
        return
    res["incomplete"] = False
    store.write_text(json.dumps(res, indent=1, default=float))
    L.tick()
    K.log("eval54", "done")


if __name__ == "__main__":
    main()
