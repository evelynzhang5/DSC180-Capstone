"""Study 15: shared paths, preparation, mask metrics and readout models. See README.md (frozen plan)."""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, binary_opening, distance_transform_edt, label

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT515", os.path.join(HERE, "..", "..", "outputs", "maskread515"))
D = f"{OUT}/data"
SMOKE = os.environ.get("SMOKE", "0") == "1"
SETS = {"train": 400, "dev": 100, "test": 300}
LOCS = ["mid", "up0", "up2"]                     # mid_block (1/32), up_blocks.0 (1/16), up_blocks.2 (1/8)


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(o, open(p, "w"), indent=1, default=float)


def jload(p):
    return json.load(open(p))


def crop43(im):                                  # = realbokeh40 prep geometry
    w, h = im.size
    land = w >= h
    tw, th = (4, 3) if land else (3, 4)
    if w * th > h * tw:
        nw = h * tw // th
        box = ((w - nw) // 2, 0, (w - nw) // 2 + nw, h)
    else:
        nh = w * th // tw
        box = (0, (h - nh) // 2, w, (h - nh) // 2 + nh)
    return box, ((1024, 768) if land else (768, 1024))


def prep_pair(img, mask):
    box, size = crop43(img)
    x = img.convert("RGB").crop(box).resize(size, Image.LANCZOS)
    m = mask.convert("L").crop(box).resize(size, Image.BILINEAR)
    return x, m


def ambiguous(ref):
    frac = ref.mean()
    if frac < 0.02 or frac > 0.70:
        return True
    lab, n = label(ref)
    if n == 0:
        return True
    return np.bincount(lab.ravel())[1:].max() < 0.9 * ref.sum()


def load_ref(s, sid):
    return np.asarray(Image.open(f"{D}/{s}/ref/{sid}.png").convert("L")) >= 128


# ------------------------------------------------------------------ mask metrics (README Q1)
def tau(shape):
    return max(2, int(round(0.005 * np.hypot(*shape))))


def boundary(m):
    return m & ~binary_erosion(m)


def thin_part(ref):
    disk = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3
    return ref & ~binary_opening(ref, structure=disk)


def metrics(pred, ref):
    pred, ref = pred.astype(bool), ref.astype(bool)
    inter, union = (pred & ref).sum(), (pred | ref).sum()
    t = tau(ref.shape)
    bp, br = boundary(pred), boundary(ref)
    dr, dp = distance_transform_edt(~br), distance_transform_edt(~bp)
    prec = float((dr[bp] <= t).mean()) if bp.any() else 0.0
    rec = float((dp[br] <= t).mean()) if br.any() else 0.0
    th = thin_part(ref)
    return dict(iou=float(inter / union) if union else 1.0, bprec=prec, brec=rec,
                bf=float(2 * prec * rec / (prec + rec)) if prec + rec > 0 else 0.0,
                fn=float((ref & ~pred).sum() / max(ref.sum(), 1)), fp=float((pred & ~ref).sum() / max((~ref).sum(), 1)),
                thin_n=int(th.sum()), thin_recall=float((pred & th).sum() / th.sum()) if th.sum() >= 500 else float("nan"))


# ------------------------------------------------------------------ readouts (README Q2; fixed designs)
def models():
    import torch.nn as nn

    class LIN(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(1280, 1, 1)

        def forward(self, f, rgb=None):
            return self.c(f["up0"])

    def blk(ci, co, s=1):
        return nn.Sequential(nn.Conv2d(ci, co, 3, stride=s, padding=1), nn.GroupNorm(8, co), nn.SiLU())

    class DEC(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.ModuleDict({"mid": nn.Conv2d(1280, 64, 1), "up0": nn.Conv2d(1280, 64, 1), "up2": nn.Conv2d(320, 64, 1)})
            self.h = nn.Sequential(blk(192, 64), blk(64, 64), nn.Conv2d(64, 1, 1))

        def forward(self, f, rgb=None):
            import torch.nn.functional as F
            size = f["up2"].shape[-2:]
            z = [F.interpolate(self.p[k](f[k]), size=size, mode="bilinear", align_corners=False) for k in ("mid", "up0", "up2")]
            import torch
            return self.h(torch.cat(z, 1))

    class RGB(nn.Module):
        def __init__(self):
            super().__init__()
            self.n = nn.Sequential(blk(3, 32, 2), blk(32, 64, 2), blk(64, 128, 2), blk(128, 128), blk(128, 128), nn.Conv2d(128, 1, 1))

        def forward(self, f, rgb):
            return self.n(rgb)

    return {"LIN": LIN, "DEC": DEC, "RGB": RGB}
