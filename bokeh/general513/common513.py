"""Study 13: shared paths, I/O, regions, measures and rules. See README.md (frozen plan)."""
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "controller"))
import blur40  # noqa: E402
import common40 as C40  # noqa: E402
import measure18 as m18  # noqa: E402
import measures40 as M40  # noqa: E402

OUT = os.environ.get("OUT513", os.path.join(HERE, "..", "..", "outputs", "general513"))
D = f"{OUT}/data"
SMOKE = os.environ.get("SMOKE", "0") == "1"
LEVELS = [4.0, 8.0, 12.0]
APERTURES = [2.0, 2.2, 2.5, 2.8, 3.2, 3.5, 4.0, 4.5, 5.0, 5.6, 6.3, 7.1, 8.0, 9.0, 10.0, 11.0, 13.0, 14.0, 16.0, 18.0, 20.0]
TOL = C40.TOL
K_SEARCH = [4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64]


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(o, open(p, "w"), indent=1, default=float)


def jload(p):
    return json.load(open(p))


def sid(i):
    return f"v{int(i)}"


def img(path):
    """sRGB float 0-255."""
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float64)


def lin(x255):
    return C40.to_lin(x255)


def srgb255(xl):
    xl = np.clip(xl, 0, 1)
    return np.where(xl <= 0.0031308, 12.92 * xl, 1.055 * xl ** (1 / 2.4) - 0.055) * 255


def save(x255, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.clip(np.round(x255), 0, 255).astype(np.uint8)).save(path)


def inp(s):
    return img(f"{D}/input/{s}.png")


def target(s, av):
    return img(f"{D}/targets/{s}_f{av:g}.png")


def mask_soft(s, shape):
    H, W = shape
    return np.asarray(Image.open(f"{D}/mask/{s}.png").convert("L").resize((W, H))).astype(np.float64) / 255


class Scene:
    """frozen regions of one scene (from the input only); every method is scored on these."""

    def __init__(self, s, regions, plan=None):
        self.s = s
        self.x = inp(s)
        self.shape = self.x.shape[:2]
        self.m = mask_soft(s, self.shape)
        self.subj = self.m >= 0.5
        rg = regions[s]
        self.tiles = rg["tiles"]
        self.sel = self.tiles[0::2]
        self.ev = self.tiles[1::2]
        self.din = distance_transform_edt(self.subj)
        self.dout = distance_transform_edt(~self.subj)
        self.interior = self.din >= 8
        self.band = ((self.din > 0) & (self.din <= 16)) | ((self.dout > 0) & (self.dout <= 16))
        self.evmask = M40.tile_mask(self.shape, self.ev)
        self._st = {}
        h = hashlib.sha256()
        for a in (self.subj, self.interior, self.band, self.evmask):
            h.update(np.packbits(a).tobytes())
        h.update(json.dumps(self.tiles, sort_keys=True).encode())
        self.hash = h.hexdigest()[:16]

    def blur(self, y, which="ev", x=None):
        """additional blur of y vs the input (or x) on the evaluation / selection tiles."""
        tiles = self.ev if which == "ev" else self.sel
        key = (which, None if x is None else id(x))
        if not tiles:
            return dict(r=float("nan"), n_good=0, n_tiles=0)
        if key not in self._st:
            self._st[key] = blur40.TileStack(self.x if x is None else x, tiles)
        m = self._st[key].measure(y)
        return dict(r=m["r"], n_good=m["n_good"], n_tiles=m["n_tiles"])

    def pres(self, y):
        return M40.preservation(self.x, y, self.subj)


def preserved(p, th):
    """Q1 rule: every kept measure within its threshold."""
    if th is None:
        return None
    ok = True
    if th.get("hf_lo") is not None:
        ok &= p["hf_ratio"] >= th["hf_lo"]
    if th.get("hf_hi") is not None:
        ok &= p["hf_ratio"] <= th["hf_hi"]
    if th.get("detail") is not None:
        ok &= p["detail"] <= th["detail"]
    if th.get("colour_shift") is not None:
        ok &= p["colour_shift"] <= th["colour_shift"]
    return bool(ok)


def on_target(r_hat, r):
    return bool(np.isfinite(r_hat) and abs(r_hat - r) <= TOL(r))


def post(x255, msoft, r):
    """POST arm: linear light, y = m x + (1 - m) disk_r(x), m = mask feathered (Gaussian sigma 1.5 px)."""
    xl = lin(x255)
    m = gaussian_filter(msoft, 1.5)[..., None]
    b = m18.blur(xl, m18.disk(r)) if r > 0 else xl
    return srgb255(m * xl + (1 - m) * b)


def boot(v, n=10000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(n=0, est=float("nan"), lo=float("nan"), hi=float("nan"))
    rng = np.random.default_rng(seed)
    b = [np.mean(rng.choice(v, len(v))) for _ in range(n)]
    return dict(n=int(len(v)), est=float(np.mean(v)), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))
