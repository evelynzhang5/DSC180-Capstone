"""Study 3, part C (README section C): candidate TFG guidance quantities on CPU. Course workspace CPU pod.

Writes outputs/steer51/guide/{scores.json, grads.json, ascent.json, summary.json} and saved stage images/latents.
Resumable per part (each part's json is reused if present).
usage (repo root):  P48_OUT=outputs/pareto48L python steering/steer51/guide51.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "steering" / "pareto48"))
import common48 as C   # noqa: E402
import metrics48 as Mx  # noqa: E402
import run48 as RN     # noqa: E402
import tfg48           # noqa: E402

P48L = C.OUT
P48 = P48L.parent / "pareto48"
OUT = P48L.parent / "steer51" / "guide"
OUT.mkdir(parents=True, exist_ok=True)
TRACE = P48 / "audit" / "trace" / "tfg_m1_late_it2"
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
RS = [0, 0.25, 0.5, 0.75, 1, 2, 3]
NUIS = {"contrast0.7": ("contrast", 0.7), "contrast0.5": ("contrast", 0.5), "median3": ("median", 3),
        "median5": ("median", 5)}
KU = [20, 30, 40]
ETA, NSTEP = 0.005, 40


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float))


def jget(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------- predictor and scores
class Pred:
    def __init__(self):
        self.P = tfg48.load_P(P48, device="cpu")
        self.pre = None
        self.P.head.register_forward_hook(lambda m, i, o: setattr(self, "pre", o))

    def scores(self, img01, m64):
        """img01 (1,3,512,512) in [0,1] -> (S1 softplus mean, S2 pre-softplus mean) on the mask, as tensors."""
        rm = tfg48.predict(self.P, img01)
        return rm[0][m64].mean(), self.pre[0, 0][m64].mean()


def mask64(bg):
    m = F.avg_pool2d(torch.from_numpy(bg.astype(np.float32))[None, None], 8)[0, 0] > 0.5
    return m if m.any() else torch.ones_like(m)


def to01(a):
    return torch.from_numpy(np.asarray(a, np.float32) / 255).permute(2, 0, 1)[None]


def variant(a, R, kind, v):
    a = np.asarray(a, np.float64)
    al = Mx.feather(R["subject"])
    if kind == "blur":
        return np.clip(Mx.posthoc(a, R["subject"], v), 0, 255).round()
    if kind == "contrast":
        bgm = R["background"].astype(bool)
        mu = a[bgm].mean(0) if bgm.any() else a.reshape(-1, 3).mean(0)
        b = mu + v * (a - mu)
    else:
        b = median_filter(a, size=(v, v, 1))
    return np.clip(al * a + (1 - al) * b, 0, 255).round()


# ---------------------------------------------------------------- stage images
def stages(sd, cid):
    """Unguided decoded x0 at k in KU (fp32 CPU, night-50 formulas) + saved latents; cached on disk."""
    d = OUT / "stages" / cid
    d.mkdir(parents=True, exist_ok=True)
    if all((d / f"u{k}.pt").exists() for k in KU):
        return {k: torch.load(d / f"u{k}.pt") for k in KU}
    _, prompt, _, seed = RN.cases("dev")[cid]
    with torch.no_grad():
        emb = torch.cat([sd.embed([""]), sd.embed([prompt])]).float()
        z = sd.init_latent(seed).float()
        out = {}
        for k, t in enumerate(sd.ts[:max(KU) + 1]):
            o = sd.unet(torch.cat([z, z]), t, encoder_hidden_states=emb).sample.float()
            eu, ec = o.chunk(2)
            e = eu + C.CFG * (ec - eu)
            a = sd.alpha_at(k)
            x0 = (z - (1 - a) ** 0.5 * e) / a ** 0.5
            if k in KU:
                out[k] = x0.clone()
                torch.save(x0, d / f"u{k}.pt")
                img = ((sd.decode32(x0).clamp(-1, 1) + 1) * 127.5).round()[0].permute(1, 2, 0).numpy().astype(np.uint8)
                Image.fromarray(img).save(d / f"u{k}.png")
            z = sd.sched.step(e, t, z).prev_sample.float()
    return out


def stage_images(cid):
    d = OUT / "stages" / cid
    ims = {"ref": np.asarray(Image.open(RN.ref_path("dev", cid)).convert("RGB"))}
    for k in KU:
        ims[f"u{k}"] = np.asarray(Image.open(d / f"u{k}.png").convert("RGB"))
    for name in ("k34_pre", "k49_pre"):
        p = TRACE / cid / f"{name}.png"
        if p.exists():
            ims["g" + name[1:3]] = np.asarray(Image.open(p).convert("RGB"))
    return ims


# ---------------------------------------------------------------- part 1: score curves and nuisance
def part_scores(pr, cids):
    res = jget("scores.json") or {}
    for cid in cids:
        if cid in res:
            continue
        R = Mx.load_regions(RN.reg_path("dev", cid))
        m64 = mask64(R["background"])
        res[cid] = {}
        for st, a in stage_images(cid).items():
            row = {}
            with torch.no_grad():
                for r in RS:
                    s1, s2 = pr.scores(to01(variant(a, R, "blur", r)), m64)
                    row[f"r{r:g}"] = [float(s1), float(s2)]
                for nk, (kind, v) in NUIS.items():
                    s1, s2 = pr.scores(to01(variant(a, R, kind, v)), m64)
                    row[nk] = [float(s1), float(s2)]
            res[cid][st] = row
        jdump("scores.json", res)
        log(f"scores {cid}: " + ", ".join(f"{st} S1 {v['r0'][0]:.3f}->{v['r3'][0]:.3f} S2 {v['r0'][1]:.2f}->"
                                          f"{v['r3'][1]:.2f}" for st, v in res[cid].items()))
    return res


# ---------------------------------------------------------------- part 2: gradients through the decoder
def part_grads(pr, sd, cids, scores):
    res = jget("grads.json") or {}
    for cid in cids:
        if cid in res:
            continue
        R = Mx.load_regions(RN.reg_path("dev", cid))
        m64 = mask64(R["background"])
        lat = stages(sd, cid)
        res[cid] = {}
        for k in KU:
            x0 = lat[k].clone().requires_grad_(True)
            img = (sd.decode32(x0).clamp(-1, 1) + 1) / 2
            s1, s2 = pr.scores(img, m64)
            g1, = torch.autograd.grad(s1, x0, retain_graph=True)
            g2, = torch.autograd.grad(s2, x0)
            sc = scores[cid][f"u{k}"]
            gap1, gap2 = sc["r3"][0] - sc["r0"][0], sc["r3"][1] - sc["r0"][1]
            xn = float(lat[k].norm())
            res[cid][f"u{k}"] = dict(S1=float(s1), S2=float(s2), g1=float(g1.norm()), g2=float(g2.norm()), x0_norm=xn,
                                     gap1=gap1, gap2=gap2,
                                     reach1=float(g1.norm()) * 0.01 * xn / gap1 if gap1 > 0 else float("nan"),
                                     reach2=float(g2.norm()) * 0.01 * xn / gap2 if gap2 > 0 else float("nan"))
            log(f"grads {cid} u{k}: S1 {float(s1):.3g} |g1| {float(g1.norm()):.2e} reach1 {res[cid][f'u{k}']['reach1']:.3g}"
                f" | S2 {float(s2):.2f} |g2| {float(g2.norm()):.2e} reach2 {res[cid][f'u{k}']['reach2']:.3g}")
        jdump("grads.json", res)
    return res


# ---------------------------------------------------------------- part 3: normalised ascent, independent measurement
def bg_contrast(a, bg):
    g = Mx.gray(np.asarray(a, np.float64))
    return float(g[bg.astype(bool)].std()) if bg.any() else float(g.std())


def part_ascent(pr, sd, cids, scores):
    res = jget("ascent.json") or {}
    for cid in cids:
        R = Mx.load_regions(RN.reg_path("dev", cid))
        m64 = mask64(R["background"])
        lat = stages(sd, cid)
        for k in KU:
            for cand, idx in (("S1", 0), ("S2", 1)):
                key = f"{cid}|u{k}|{cand}"
                if key in res:
                    continue
                a0 = np.asarray(Image.open(OUT / "stages" / cid / f"u{k}.png").convert("RGB")).astype(np.float64)
                T = scores[cid][f"u{k}"]["r3"][idx]
                ok_tiles = len(R["tiles"]) >= 2
                stack = Mx.blur40.TileStack(a0, R["tiles"]) if ok_tiles else None
                r_b3 = stack.measure(variant(a0, R, "blur", 3))["r"] if ok_tiles else float("nan")
                c0 = bg_contrast(a0, R["background"])
                x = lat[k].clone()
                step = ETA * float(x.norm())
                traj, reached = [], False
                for n in range(NSTEP + 1):
                    xg = x.clone().requires_grad_(True)
                    img = (sd.decode32(xg).clamp(-1, 1) + 1) / 2
                    s = pr.scores(img, m64)[idx]
                    sv = float(s)
                    if sv >= T or n == NSTEP:
                        reached = sv >= T
                        u8 = (img[0].detach().permute(1, 2, 0).numpy() * 255).round().clip(0, 255)
                        r = stack.measure(u8)["r"] if ok_tiles else float("nan")
                        traj.append(dict(n=n, S=sv))
                        Image.fromarray(u8.astype(np.uint8)).save(OUT / "stages" / cid / f"asc_u{k}_{cand}.png")
                        break
                    g, = torch.autograd.grad(s, xg)
                    traj.append(dict(n=n, S=sv, g=float(g.norm())))
                    x = x + step * g / (g.norm() + 1e-20)
                res[key] = dict(case=cid, stage=f"u{k}", cand=cand, target=T, reached=reached, steps=n,
                                r_measured=float(r), measurable=bool(np.isfinite(r)), r_of_B3=float(r_b3),
                                contrast_ratio=bg_contrast(u8, R["background"]) / c0 if c0 > 0 else float("nan"),
                                traj=traj)
                log(f"ascent {key}: reached {reached} in {n} steps; measured r {r:.2f} (B3 reads {r_b3:.2f}); "
                    f"contrast {res[key]['contrast_ratio']:.2f}")
                jdump("ascent.json", res)
    return res


# ---------------------------------------------------------------- summary and frozen pass rules
def summarise(cids, cal, hold, scores, grads, asc):
    S = {}
    unguided = ["ref", "u20", "u30", "u40"]

    def series(cid, st, idx):
        return np.array([scores[cid][st][f"r{r:g}"][idx] for r in RS])

    # S3 calibration on calibration scenes: f = inverse of median dS2(r)
    curve = np.median([series(c, st, 1) - series(c, st, 1)[0] for c in cal for st in unguided], 0)
    s3_ok = bool(np.all(np.diff(curve) > 0))
    f = (lambda d: np.interp(d, curve, RS)) if s3_ok else None
    out = dict(S3_curve=dict(r=RS, median_dS2=curve.tolist(), strictly_increasing=s3_ok))
    for cand, idx in (("S1", 0), ("S2", 1), ("S3", 1)):
        if cand == "S3" and not s3_ok:
            out[cand] = dict(passed=False, why="calibration curve not strictly increasing")
            continue
        tr = (lambda v: v) if cand != "S3" else (lambda v: f(v - v[0]))
        mono, low = [], []
        for c in cids:
            for st in unguided:
                v = tr(series(c, st, idx))
                rng = v[-1] - v[0]
                mono.append(bool(rng > 0 and np.all(np.diff(v) >= -0.01 * abs(rng))))
                low.append(bool(rng > 0 and (v[RS.index(1)] - v[0]) >= 0.10 * rng))
        p1 = dict(mono_frac=float(np.mean(mono)), low_frac=float(np.mean(low)),
                  passed=bool(np.mean(mono) >= 0.9 and np.mean(low) >= 0.9))
        reach = [grads[c][f"u{k}"]["reach1" if idx == 0 else "reach2"] for c in cids for k in KU]
        reach = np.array([x if np.isfinite(x) else 0.0 for x in reach])
        p2 = dict(reach_median=float(np.median(reach)), frac_ge_0p05=float(np.mean(reach >= 0.05)),
                  passed=bool(np.mean(reach >= 0.05) >= 0.9))
        p3 = {}
        for nk in NUIS:
            rat = []
            for c in cids:
                for st in unguided:
                    v = scores[c][st]
                    base, two = v["r0"][idx], v["r2"][idx]
                    nv = v[nk][idx]
                    if cand == "S3":                     # signed calibrated change, f(0) = 0
                        sf = lambda d: float(np.sign(d) * f(abs(d)))
                        base, two, nv = 0.0, sf(two - base), sf(nv - base)
                    d2 = two - base
                    rat.append(abs(nv - base) / d2 if d2 > 0 else np.inf)
            p3[nk] = float(np.median(rat))
        p3["passed"] = bool(all(v <= 0.5 for k, v in p3.items() if k in NUIS))
        m49, ratio = [], []
        for c in cids:
            if "g49" not in scores[c]:
                continue
            v = tr(series(c, "g49", idx))
            rng = v[-1] - v[0]
            m49.append(bool(rng > 0 and np.all(np.diff(v) >= -0.01 * abs(rng))))
            vr = tr(series(c, "ref", idx))
            ratio.append((v[-1] - v[0]) / (vr[-1] - vr[0]) if (vr[-1] - vr[0]) > 0 else np.nan)
        p4 = dict(mono_frac=float(np.mean(m49)), ratio_median=float(np.nanmedian(ratio)),
                  passed=bool(np.mean(m49) >= 0.8 and np.nanmedian(ratio) >= 0.5))
        ak = "S2" if cand == "S3" else cand
        rows = [v for v in asc.values() if v["cand"] == ak and v["case"] in hold]
        reached = [v for v in rows if v["reached"]]
        good = [v for v in reached if v["measurable"] and v["r_measured"] >= 1.5 and v["contrast_ratio"] >= 0.8]
        p5 = dict(n=len(rows), reached_frac=len(reached) / max(len(rows), 1),
                  good_frac_of_reached=len(good) / max(len(reached), 1),
                  r_measured_median=float(np.nanmedian([v["r_measured"] for v in reached])) if reached else None,
                  passed=bool(rows and len(reached) / len(rows) >= 0.7 and len(good) / max(len(reached), 1) >= 0.7))
        cal_err = None
        if cand in ("S1", "S3"):
            errs = {}
            for r_i, r in enumerate(RS):
                e = []
                for c in hold:
                    for st in unguided:
                        v = series(c, st, idx)
                        est = (v[r_i] - v[0]) if cand == "S1" else float(f(v[r_i] - v[0]))
                        e.append(abs(est - r))
                errs[f"{r:g}"] = float(np.median(e))
            cal_err = errs
        out[cand] = dict(P1=p1, P2=p2, P3=p3, P4=p4, P5=p5, heldout_abs_err_by_r=cal_err,
                         passed=bool(p1["passed"] and p2["passed"] and p3["passed"] and p4["passed"] and p5["passed"]))
    jdump("summary.json", out)
    return out


def main():
    cids = RN.eligible_cases("dev")
    cal, hold = cids[:5], cids[5:]
    jdump("split.json", dict(calibration=cal, heldout=hold))
    pr = Pred()
    sd = C.SD(device="cpu")
    sd.unet.to(torch.float32)
    sd.pipe.text_encoder.to(torch.float32)
    sd.dt = torch.float32
    for cid in cids:
        stages(sd, cid)
        log(f"stages {cid} ready")
    scores = part_scores(pr, cids)
    grads = part_grads(pr, sd, cids, scores)
    asc = part_ascent(pr, sd, hold, scores)
    s = summarise(cids, cal, hold, scores, grads, asc)
    log("summary", json.dumps({k: v.get("passed") for k, v in s.items() if isinstance(v, dict) and "passed" in v}))
    log("done")


if __name__ == "__main__":
    main()
