"""Experiment A (study 12): shared constants, paths, I/O and regions. See README.md (frozen plan)."""
import json
import os

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT512", os.path.join(HERE, "..", "..", "outputs", "overlap512"))
SMOKE = os.environ.get("SMOKE", "0") == "1"
N, M = 768, 32                      # scene size, layer margin (layers are N + 2M)
NB = N + 2 * M
D_FAR, D_MID, FOC = 0.10, 0.50, 0.95
MID_RATIO = (FOC - D_MID) / (FOC - D_FAR)
LEVELS = [4.0, 8.0, 12.0]
K_GRID = [4, 6, 8, 12, 16, 24, 32, 48, 64]
MIN_PX = 2000
N_DEV, N_TEST = 4, 12
DEV_FAMILIES = ["text", "strokes", "tint", "specular"]
TEST_FAMILIES = ["text", "strokes", "dust", "tint", "grid", "specular"]      # cycled over test sets 1-12
VARIANTS = ["G", "N", "P"]


def tol(r):
    return max(2.0, 0.20 * r)


def sets(stage):
    """set ids for a stage; dev sets d0-d3, test sets t01-t12."""
    if stage == "A0":
        ids = [f"d{k}" for k in range(N_DEV)]
    else:
        ids = [f"t{k + 1:02d}" for k in range(N_TEST)]
    return ids[:1] if SMOKE else ids


def levels():
    return LEVELS[:1] if SMOKE else LEVELS


def to_lin(x):
    """x in [0, 1] sRGB -> linear."""
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def save_srgb(lin, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((to_srgb(lin) * 255).round().astype(np.uint8)).save(path)


def load_lin(path):
    return to_lin(np.asarray(Image.open(path).convert("RGB")).astype(np.float64) / 255.0)


def load_u8(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float64)


def crop(a):
    return a[M:M + N, M:M + N]


def layers(sid):
    """the set's layers at NB x NB (linear light, float32)."""
    z = np.load(f"{OUT}/data/layers/{sid}.npz")
    return {k: z[k] for k in z.files}


def front(L, variant):
    """(alpha, F) of the in-focus front layer at NB, or None for N."""
    if variant == "G":
        return L["alpha"], L["F"]
    if variant == "P":
        return L["pane"], L["opq"]
    return None


def regions(alpha, pane):
    """768-px boolean regions (plan: Measures). alpha, pane at 768."""
    p = pane > 0.5
    d_in = distance_transform_edt(p)
    d_out = distance_transform_edt(~p)
    band = ((d_in > 0) & (d_in <= 16)) | ((d_out > 0) & (d_out <= 16))
    r = dict(pane=p, surface=p & (alpha >= 0.8), overlap=p & (alpha > 0.2) & (alpha < 0.8),
             transmission=p & (alpha <= 0.2), band=band, outside=~p & ~band)
    return r


def region_err(y, R, regs):
    """MAE x255 (linear light, channel mean) per region; NaN if < MIN_PX."""
    e = np.abs(y - R).mean(-1) * 255
    return {k: (float(e[g].mean()) if g.sum() >= MIN_PX else float("nan")) for k, g in regs.items()}


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1, default=float)


def jload(path):
    return json.load(open(path))
