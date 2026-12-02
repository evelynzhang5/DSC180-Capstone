"""Study 14 focus regions (CPU; README: Focus regions).

  python focus514.py candidates     -> <OUT>/focus_cand/<s>.png and review sheets <OUT>/focus_sheets/*.png
  python focus514.py freeze         reads focus514.json (reviewer decisions, committed) -> <OUT>/focus/<s>.png
Decisions: "accept" (candidate), "birefnet" (BiRefNet mask >= 0.5 matches the visible focus), "exclude".
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common514 as C  # noqa: E402

sp = C.jload(f"{C.G13}/data/splits513.json")
tg = C.jload(f"{C.G13}/data/targets513.json")
scenes = sp["test"] + sp["confirm"]


def outline(a, m, colour):
    e = m & (distance_transform_edt(m) <= 3)
    a = a.copy()
    a[e] = colour
    return a


if sys.argv[1] == "candidates":
    os.makedirs(f"{C.OUT}/focus_cand", exist_ok=True)
    os.makedirs(f"{C.OUT}/focus_sheets", exist_ok=True)
    panels, info = [], {}
    for s in scenes:
        x = C.img(f"{C.G13}/data/input/{s}.png")
        av = min(tg[s])
        cap = C.img(f"{C.G13}/data/targets/{s}_f{av:g}.png")
        reg, ratio = C.candidate_region(x, cap)
        Image.fromarray((reg * 255).astype(np.uint8)).save(f"{C.OUT}/focus_cand/{s}.png")
        bm = C.C13.mask_soft(s, x.shape[:2]) >= 0.5
        info[s] = dict(aperture=av, cand_frac=float(reg.mean()), birefnet_frac=float(bm.mean()),
                       iou=float((reg & bm).sum() / max((reg | bm).sum(), 1)))
        a = outline(outline(x.astype(np.uint8), reg, [0, 255, 0]), bm, [255, 0, 255])
        row = [Image.fromarray(a), Image.fromarray(cap.astype(np.uint8)),
               Image.fromarray((np.clip(ratio, 0, 1.5) / 1.5 * 255).astype(np.uint8)).convert("RGB")]
        H, W = x.shape[:2]
        sc = 330 / W
        p = Image.new("RGB", (3 * 336, int(H * sc) + 24), "white")
        for k, r in enumerate(row):
            p.paste(r.resize((330, int(H * sc))), (k * 336, 24))
        ImageDraw.Draw(p).text((4, 6), f"{s} {sp['category'][s]}  green = candidate (f/{av:g} sharpness), magenta = BiRefNet  "
                                        f"IoU {info[s]['iou']:.2f}", fill="black")
        panels.append(p)
    for k in range(0, len(panels), 6):
        ps = panels[k:k + 6]
        sh = Image.new("RGB", (ps[0].width, sum(q.height + 6 for q in ps)), "white")
        y = 0
        for q in ps:
            sh.paste(q, (0, y))
            y += q.height + 6
        sh.save(f"{C.OUT}/focus_sheets/sheet_{k // 6}.png")
    C.jdump(info, f"{C.OUT}/focus_cand/info.json")
    print(len(scenes), "candidates")
elif sys.argv[1] == "freeze":
    dec = C.jload(f"{HERE}/focus514.json")["decisions"]
    os.makedirs(f"{C.OUT}/focus", exist_ok=True)
    for s in scenes:
        d = dec[s]["decision"]
        if d == "exclude":
            continue
        x = C.img(f"{C.G13}/data/input/{s}.png")
        m = (np.asarray(Image.open(f"{C.OUT}/focus_cand/{s}.png")) > 127) if d == "accept" else \
            (C.C13.mask_soft(s, x.shape[:2]) >= 0.5)
        Image.fromarray((m * 255).astype(np.uint8)).save(f"{C.OUT}/focus/{s}.png")
    print("frozen", sum(dec[s]["decision"] != "exclude" for s in scenes), "regions")
