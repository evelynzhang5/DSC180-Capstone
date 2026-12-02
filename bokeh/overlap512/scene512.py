"""Experiment A (CPU): photo selection, layered scenes (G/N/P), sharp inputs and single-depth maps. Plan: Scenes.

usage: RB_VAL=<dir of validation/in f22 JPGs> python scene512.py
writes <OUT>/data/{layers/<set>.npz, input/<set>_<V>.png, maps/<set>_{S,A}.npy, scenes512.json, sheets/<set>.png}
All 16 sets are built (inputs only, no method output); A0 uses d0-d3, A1 t01-t12.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "transparency"))
import common512 as C  # noqa: E402
import synth47 as S  # noqa: E402

D = f"{C.OUT}/data"
for d in ["layers", "input", "maps", "sheets"]:
    os.makedirs(f"{D}/{d}", exist_ok=True)


def prep(path):
    im = Image.open(path).convert("RGB")
    s = C.NB / min(im.size)
    im = im.resize((max(C.NB, round(im.size[0] * s)), max(C.NB, round(im.size[1] * s))), Image.LANCZOS)
    x0, y0 = (im.size[0] - C.NB) // 2, (im.size[1] - C.NB) // 2
    return np.asarray(im.crop((x0, y0, x0 + C.NB, y0 + C.NB))).astype(np.float64) / 255.0


def eligible(srgb):
    lum = C.to_lin(C.crop(srgb)) @ np.array([0.2126, 0.7152, 0.0722])
    t = lum.reshape(12, 64, 12, 64).std(axis=(1, 3))
    return float((t >= 0.02).mean())


def blob(rng):
    u = rng.uniform(0.25, 0.45)
    r0 = np.sqrt(u * C.N * C.N / np.pi)
    cx, cy = rng.uniform(0.2, 0.8, 2) * C.N + C.M
    n = int(rng.integers(6, 11))
    th = np.linspace(0, 2 * np.pi, n + 1)
    rad = r0 * rng.uniform(0.75, 1.25, n)
    cs = CubicSpline(th, np.r_[rad, rad[0]], bc_type="periodic")
    t = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    ss = 4
    im = Image.new("L", (C.NB * ss, C.NB * ss), 0)
    ImageDraw.Draw(im).polygon([((cx + cs(a) * np.cos(a)) * ss, (cy + cs(a) * np.sin(a)) * ss) for a in t], fill=255)
    return np.asarray(im, np.float64).reshape(C.NB, ss, C.NB, ss).mean((1, 3)) / 255.0


def pad(a, v=0.0):
    w = ((C.M, C.M), (C.M, C.M)) + (((0, 0),) if a.ndim == 3 else ())
    return np.pad(a, w, constant_values=v)


def composite(L, variant):
    c = L["far"] * 1.0
    c = L["mid_a"][..., None] * L["mid"] + (1 - L["mid_a"][..., None]) * c
    fr = C.front(L, variant)
    if fr is not None:
        a, F = fr
        c = a[..., None] * F + (1 - a[..., None]) * c
    return c


if __name__ == "__main__":
    files = sorted(glob.glob(f"{os.environ['RB_VAL']}/*_f22.JPG"))
    order = np.random.default_rng(512).permutation(len(files))
    ids = [f"d{k}" for k in range(C.N_DEV)] + [f"t{k + 1:02d}" for k in range(C.N_TEST)]
    need = 3 * len(ids)
    photos, skipped = [], []
    for j in order:
        x = prep(files[j])
        e = eligible(x)
        (photos if e >= 0.5 else skipped).append((os.path.basename(files[j]), x, e))
        if len(photos) == need:
            break
    assert len(photos) == need, f"only {len(photos)} eligible photos"
    meta = dict(source="RealBokeh_3MP validation/in f22", n_files=len(files),
                skipped=[dict(file=f, textured_frac=e) for f, _, e in skipped], sets={})
    for k, sid in enumerate(ids):
        (ff, far, ef), (fm, mid, em), (fo, opq, eo) = photos[3 * k:3 * k + 3]
        fam = C.DEV_FAMILIES[k] if k < C.N_DEV else C.TEST_FAMILIES[(k - C.N_DEV) % len(C.TEST_FAMILIES)]
        rng = np.random.default_rng(5120 + k)
        for tries in range(1, 201):
            pane768 = S.random_pane(rng, C.N, C.N)
            ma = blob(rng)
            frame = float(C.crop(ma).mean())
            cov = float((C.crop(ma) * pane768).sum() / pane768.sum())
            if 0.25 <= frame <= 0.45 and 0.2 <= cov <= 0.8:
                break
        else:
            raise RuntimeError(f"{sid}: no valid geometry in 200 tries")
        a768, F768 = S._layer(rng, fam, pane768, C.N, C.N)
        L = dict(far=C.to_lin(far), mid=C.to_lin(mid), opq=C.to_lin(opq), mid_a=ma, pane=pad(pane768),
                 alpha=pad(a768), F=pad(F768, 1.0))
        L = {n: v.astype(np.float32) for n, v in L.items()}
        np.savez(f"{D}/layers/{sid}.npz", **L)
        for v in C.VARIANTS:
            C.save_srgb(C.crop(composite(L, v)), f"{D}/input/{sid}_{v}.png")
        Smap = C.D_FAR + (C.D_MID - C.D_FAR) * C.crop(ma)
        Amap = np.where(pane768 > 0.5, C.FOC, Smap)
        np.save(f"{D}/maps/{sid}_S.npy", Smap.astype(np.float32))
        np.save(f"{D}/maps/{sid}_A.npy", Amap.astype(np.float32))
        regs = C.regions(a768, pane768)
        meta["sets"][sid] = dict(split="dev" if k < C.N_DEV else "test", family=fam, far=ff, mid=fm, opq=fo,
                                 textured_frac=[ef, em, eo], geometry_tries=tries, blob_frame_frac=frame,
                                 blob_cover_of_pane=cov, pane_frac=float(pane768.mean()),
                                 regions_px={n: int(g.sum()) for n, g in regs.items()})
        sheet = np.concatenate([C.to_srgb(C.crop(composite(L, v))) for v in C.VARIANTS]
                               + [np.repeat(((Smap - 0.1) / 0.85)[..., None], 3, -1)], 1)
        Image.fromarray((sheet * 255).round().astype(np.uint8)).resize((4 * 384, 384)).save(f"{D}/sheets/{sid}.png")
        print(sid, fam, ff, fm, fo, f"tries {tries} blob {frame:.2f} cover {cov:.2f}",
              meta["sets"][sid]["regions_px"], flush=True)
    C.jdump(meta, f"{D}/scenes512.json")
