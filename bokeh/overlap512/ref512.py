"""Experiment A (GPU, torch): aperture-sampled linear-light reference renderer, OR-PHYS, checks C1-C3. Plan: Reference.

usage: python ref512.py <A0|A1>   -> <OUT>/ref/<set>_<V>_r<r>.npy (768x768x3 linear float32), <OUT>/<stage>/ref512.json
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import common512 as C  # noqa: E402
import blur40  # noqa: E402
import measure18 as m18  # noqa: E402

STAGE = sys.argv[1]
dev = "cuda" if torch.cuda.is_available() else "cpu"
GOLD = np.pi * (3 - np.sqrt(5))


def sunflower(n, seed):
    rot = np.random.default_rng(seed).uniform(0, 2 * np.pi)
    i = np.arange(n)
    r, th = np.sqrt((i + 0.5) / n), i * GOLD + rot
    return np.stack([r * np.cos(th), r * np.sin(th)], 1)


def tt(a):
    a = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)
    return (a.permute(2, 0, 1) if a.ndim == 3 else a[None])[None]


def render(planes, n=1024, seed=0, B=16):
    """planes: back to front [(premultiplied colour (1,3,H,W), alpha (1,1,H,W), radius px)]; returns (H,W,3) numpy."""
    H, W = planes[0][0].shape[-2:]
    u = torch.from_numpy(sunflower(n, seed)).float().to(dev)
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    out = torch.zeros(1, 3, H, W, device=dev)
    for b0 in range(0, n, B):
        ub = u[b0:b0 + B]
        nb = ub.shape[0]
        acc = torch.zeros(nb, 3, H, W, device=dev)
        for c, a, r in planes:
            ca = torch.cat([c, a], 1)
            if r > 0:
                gx = (xs[None] + r * ub[:, 0, None, None] + 0.5) / W * 2 - 1
                gy = (ys[None] + r * ub[:, 1, None, None] + 0.5) / H * 2 - 1
                s = Fn.grid_sample(ca.expand(nb, -1, -1, -1), torch.stack([gx, gy], -1), mode="bilinear",
                                   padding_mode="border", align_corners=False)
            else:
                s = ca.expand(nb, -1, -1, -1)
            acc = s[:, :3] + (1 - s[:, 3:]) * acc
        out += acc.sum(0, keepdim=True)
    return (out[0] / n).permute(1, 2, 0).cpu().numpy().astype(np.float64)


def planes(L, variant, r, background_only=False):
    one = np.ones(L["far"].shape[:2], np.float32)
    p = [(tt(L["far"]), tt(one), r), (tt(L["mid"] * L["mid_a"][..., None]), tt(L["mid_a"]), r * C.MID_RATIO)]
    fr = C.front(L, variant)
    if fr is not None and not background_only:
        a, F = fr
        p.append((tt(F * a[..., None]), tt(a), 0.0))
    return p


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(f"{C.OUT}/ref", exist_ok=True)
    res = dict(stage=STAGE, smoke=C.SMOKE, C1=[], C2=[], C3=[], seconds={})
    calf = f"{C.OUT}/A0/calib512.json"                 # a replaced level is rendered at its replacement radius
    used = C.jload(calf)["level_used"] if os.path.exists(calf) else {}
    res["level_used"] = used
    for sid in C.sets(STAGE):
        L = C.layers(sid)
        a768, p768 = C.crop(L["alpha"]), C.crop(L["pane"])
        for lv in C.levels():
            r = float(used.get(str(int(lv))) or lv)
            ts = time.time()
            bg = C.crop(render(planes(L, "N", r)))
            for v in C.VARIANTS:
                R = C.crop(render(planes(L, v, r)))
                np.save(f"{C.OUT}/ref/{sid}_{v}_r{int(lv)}.npy", R.astype(np.float32))
                if STAGE != "A0":
                    continue
                av = a768 if v == "G" else (p768 if v == "P" else np.zeros_like(a768))
                regs = C.regions(av, p768)
                if v != "N":                                                   # C1: OR-PHYS vs R
                    a, F = [C.crop(q) for q in C.front(L, v)]
                    orp = a[..., None] * F + (1 - a[..., None]) * bg
                    res["C1"].append(dict(set=sid, variant=v, r=r, err=C.region_err(orp, R, regs)))
                R2 = C.crop(render(planes(L, v, r), n=2048, seed=1))           # C2: sampling noise
                res["C2"].append(dict(set=sid, variant=v, r=r, err=C.region_err(R2, R, regs)))
            res["seconds"][f"{sid}_r{int(lv)}"] = time.time() - ts
            print(sid, f"r {r}", f"{time.time() - ts:.1f}s", flush=True)
        if STAGE == "A0":                                                      # C3: single far plane vs disk
            far = L["far"].astype(np.float64)
            x = C.to_srgb(C.crop(far)) * 255
            tiles = [dict(y=y, x=xx) for y in range(64, 640, 128) for xx in range(64, 640, 128)]
            ts_ = blur40.TileStack(x, tiles)
            for r in C.levels():
                one = np.ones(far.shape[:2], np.float32)
                y = C.crop(render([(tt(far), tt(one), r)]))
                k = m18.disk(r)
                conv = C.crop(np.stack([fftconvolve(far[..., c], k, mode="same") for c in range(3)], -1))
                est = ts_.measure(C.to_srgb(y) * 255)
                res["C3"].append(dict(set=sid, r=r, mae_vs_disk=float(np.abs(y - conv).mean() * 255),
                                      r_hat=est["r"], n_good=est["n_good"]))
                print("C3", sid, r, res["C3"][-1], flush=True)
    if STAGE == "A0":
        mx = lambda rows: max(max(v for v in q["err"].values() if np.isfinite(v)) for q in rows)
        res["C1_max"], res["C2_max"] = mx(res["C1"]), mx(res["C2"])
        res["C1_pass"], res["C2_pass"] = res["C1_max"] <= 0.1, res["C2_max"] <= 0.25
        res["C3_pass"] = all(q["mae_vs_disk"] <= 0.5 and np.isfinite(q["r_hat"]) and abs(q["r_hat"] - q["r"]) <= 0.25
                             for q in res["C3"])
        res["sigma_ref_pane"] = float(np.nanmean([q["err"]["pane"] for q in res["C2"]]))
        print("checks C1", res["C1_max"], res["C1_pass"], "C2", res["C2_max"], res["C2_pass"], "C3", res["C3_pass"],
              flush=True)
    res["total_s"] = time.time() - t0
    C.jdump(res, f"{C.OUT}/{STAGE}/ref512.json")
