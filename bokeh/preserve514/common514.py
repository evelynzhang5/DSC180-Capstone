"""Study 14: shared paths, cases (real and synthetic), measures and arms. See README.md (frozen plan)."""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, label, shift as ndshift

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, "..", "general513"))
sys.path.insert(0, os.path.join(HERE, "..", "overlap512"))
import common513 as C13  # noqa: E402

OUT = os.environ.get("OUT514", os.path.join(ROOT, "outputs", "preserve514"))
G13 = os.environ.get("G13", os.path.join(ROOT, "outputs", "general513"))
X12 = os.environ.get("X12", os.path.join(ROOT, "outputs", "overlap512"))
SMOKE = os.environ.get("SMOKE", "0") == "1"
LEVELS = [4.0, 8.0, 12.0]
TH13 = dict(hf_lo=0.6557800196475431, hf_hi=2.083386753165438, detail=25.497107161481356, colour_shift=9.675653596582993)
OVERSHARP = 1.30
AUDIT = ["v79", "v22", "v42", "v211", "v70", "v11"]
SYN_DEV = [f"t{k:02d}" for k in range(1, 13)]
SYN_CONF = ["d0", "d1", "d2", "d3"]
LUM = np.array([0.2126, 0.7152, 0.0722])


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(o, open(p, "w"), indent=1, default=float)


def jload(p):
    return json.load(open(p))


def img(p):
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float64)


def lin(x):
    return C13.lin(x)


def srgb(xl):
    return np.clip(np.round(C13.srgb255(xl)), 0, 255)


def save(x255, p):
    C13.save(x255, p)


# ------------------------------------------------------------------ focus region rule (README: Focus regions)
def hp_energy(x255, s=15.0):
    L = lin(x255) @ LUM
    h = L - gaussian_filter(L, 1.0)
    return gaussian_filter(h * h, s)


def candidate_region(x255, cap255):
    ex, ec = hp_energy(x255), hp_energy(cap255)
    ratio = ec / np.maximum(ex, 1e-12)
    cand = (ratio >= 0.6) & (ex > np.percentile(ex, 5))
    lab, n = label(cand)
    if n == 0:
        return cand, ratio
    k = 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    return binary_fill_holes(lab == k), ratio


# ------------------------------------------------------------------ cases
class Case:
    """one scene: input x (sRGB 0-255), focus region (bool), feathered mask M, interior, band, blur tiles."""

    def __init__(self, kind, s):
        self.kind, self.s = kind, s
        if kind == "real":
            self.x = img(f"{G13}/data/input/{s}.png")
            self.region = np.asarray(Image.open(f"{OUT}/focus/{s}.png").convert("L")) > 127
            reg = jload(f"{G13}/data/regions40.json")[s]
            ev = reg["tiles"][1::2]
            self.depth = None
        else:
            self.x = img(f"{X12}/data/input/{s}_P.png")
            z = np.load(f"{X12}/data/layers/{s}.npz")
            m = 32
            self.region = z["pane"][m:-m, m:-m] > 0.5
            sys.path.insert(0, os.path.join(HERE, "..", "overlap512"))
            ev = None
        self.shape = self.x.shape[:2]
        self.M = gaussian_filter(self.region.astype(float), 2.0)
        din, dout = distance_transform_edt(self.region), distance_transform_edt(~self.region)
        self.interior = din >= 8
        self.band = ((din > 0) & (din <= 16)) | ((dout > 0) & (dout <= 16))
        self.contour = ((din > 0) & (din <= 3)) | ((dout > 0) & (dout <= 3))
        if ev is None:                                              # synthetic: far-plane tiles outside the object
            blob = z["mid_a"][m:-m, m:-m] > 0.01
            db = distance_transform_edt(~blob)
            ev = [dict(y=y, x=xx) for y in range(32, self.shape[0] - 96 + 1, 64) for xx in range(32, self.shape[1] - 96 + 1, 64)
                  if db[y:y + 64, xx:xx + 64].min() >= 40 and dout[y:y + 64, xx:xx + 64].min() >= 40]
        else:
            ev = [t for t in ev if dout[t["y"]:t["y"] + 64, t["x"]:t["x"] + 64].min() >= 24]
        self.ev = ev
        self._st = None

    def blur(self, y):
        if len(self.ev) < 2:
            return float("nan")
        if self._st is None:
            self._st = C13.blur40.TileStack(self.x, self.ev)
        return self._st.measure(y)["r"]

    def pres(self, y):
        x, yy = self.x, y
        m = self.interior
        p = C13.M40.preservation(x, yy, self.region) if m.any() else None
        return p

    def ref(self, r):
        return np.load(f"{X12}/ref/{self.s}_P_r{int(r)}.npy").astype(np.float64)  # linear


def preserved(p):
    return C13.preserved(p, TH13)


def seam(y, xref, case):
    """median over the contour band (+-3 px) of |grad L(y)| - |grad L(xref)| (luminance, sRGB/255)."""
    def g(z):
        L = (z / 255.0) @ LUM
        gy, gx = np.gradient(L)
        return np.hypot(gx, gy)
    return float(np.median((g(y) - g(xref))[case.contour]))


def band_err(y, R, case):
    """synthetic: linear MAE x255 vs the physical reference in the +-16 px band, interior and outside."""
    e = np.abs(lin(y) - R).mean(-1) * 255
    out = dict(band=float(e[case.band].mean()), interior=float(e[case.interior].mean()))
    o = ~(case.band | case.region)
    out["outside"] = float(e[o].mean())
    return out


def arms(x255, b255, z255, M):
    """B0-B3 (README Stage B), linear light, returned as sRGB 0-255 (8-bit rounded, like every output)."""
    xl, bl = lin(x255), lin(b255)
    M3 = M[..., None]
    hp = lambda a: a - np.stack([gaussian_filter(a[..., c], 2.0) for c in range(3)], -1)  # noqa: E731
    out = {"B0": b255, "B1": srgb(M3 * xl + (1 - M3) * bl), "B2": srgb(bl + M3 * (hp(xl) - hp(bl)))}
    if z255 is not None:
        out["B3"] = srgb(bl + M3 * (xl - lin(z255)))
    return out


def boot(v, n=10000, seed=0):
    return C13.boot(v, n, seed)
