"""Experiment A (GPU): round 47 separator inference (SEP-full, SEP-oracle) and check C5. Plan: Methods, C5.

usage: python sep512.py <A0|A1> <full.pt> <oracle.pt>
-> <OUT>/sep/<set>_<V>_<full|oracle>_{alpha,F,B}.npy (linear, float16), ..._B.png (sRGB, BokehDiff input),
   <OUT>/<stage>/sep512.json
G: full and oracle (true alpha). N: full only (C5 no-glass control: mean alpha_hat in the pane <= 0.05).
"""
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "transparency"))
import common512 as C  # noqa: E402
import train47 as T  # noqa: E402

STAGE, FULL, ORACLE = sys.argv[1:4]
models = {}
for v, p in [("full", FULL), ("oracle", ORACLE)]:
    ck = torch.load(p, map_location="cuda")
    m = T.make_model(v).cuda().eval()
    m.load_state_dict(ck["state"])
    models[v] = m
os.makedirs(f"{C.OUT}/sep", exist_ok=True)
rows, c5 = [], []
t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).cuda()
with torch.no_grad():
    for sid in C.sets(STAGE):
        L = C.layers(sid)
        pane, alpha = C.crop(L["pane"]), C.crop(L["alpha"])
        for var, variants in [("G", ["full", "oracle"]), ("N", ["full"])]:
            I = np.asarray(Image.open(f"{C.OUT}/data/input/{sid}_{var}.png").convert("RGB")) / 255.0
            for v in variants:
                ts = time.time()
                ah, Fh, Bh = T.predict(models[v], v, t(I).permute(2, 0, 1)[None], t(pane)[None, None],
                                       t(alpha)[None, None] if v == "oracle" else None)
                torch.cuda.synchronize()
                tag = f"{sid}_{var}_{v}"
                for k, arr in [("alpha", ah[0, 0]), ("F", Fh[0].permute(1, 2, 0)), ("B", Bh[0].permute(1, 2, 0))]:
                    np.save(f"{C.OUT}/sep/{tag}_{k}.npy", arr.float().cpu().numpy().astype(np.float16))
                C.save_srgb(Bh[0].permute(1, 2, 0).cpu().numpy(), f"{C.OUT}/sep/{tag}_B.png")
                ma = float(ah[0, 0][t(pane) > 0.5].mean())
                rows.append(dict(set=sid, variant=var, model=v, tag=tag, mean_alpha_hat_pane=ma,
                                 seconds=time.time() - ts))
                if var == "N":
                    c5.append(dict(set=sid, mean_alpha_hat_pane=ma))
                print(tag, f"mean alpha_hat in pane {ma:.3f}", flush=True)
C.jdump(dict(rows=rows, C5=c5, C5_pass=bool(c5) and max(q["mean_alpha_hat_pane"] for q in c5) <= 0.05,
             loaded=True), f"{C.OUT}/{STAGE}/sep512.json")
