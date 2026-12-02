"""Study 13 preparation (README: Scenes and splits).

usage:
  python prep513.py inputs            labelled candidates -> data/input/v<id>.png (4:3 centre crop, 1024x768 Lanczos)
  (then BokehDiff prepare_data.py --root data, then regions40.py data)
  python prep513.py assign            E1/E2 eligibility + manifest-order assignment -> data/splits513.json
  python prep513.py targets           real captures of assigned scenes -> data/targets/v<id>_f<av>.png
  python prep513.py maps [depth_dir] [mask_dir] [suffix]
                                      BokehDiff map (training convention) + focus per assigned scene -> data/maps/
env: RB_VAL (validation/in dir), OUT513, SMOKE
"""
import glob
import json
import os
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as sw
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common513 as C  # noqa: E402

MAN = C.jload(f"{HERE}/manifest513.json")
QUOTA = {"opaque": (2, 8, 4), "thin": (2, 8, 4), "overlap": (0, 8, 4)}


def prep(path):                                                     # = realbokeh40.prep
    im = Image.open(path).convert("RGB")
    w, h = im.size
    land = w >= h
    tw, th = (4, 3) if land else (3, 4)
    if w * th > h * tw:
        nw = h * tw // th
        im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = w * th // tw
        im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return im.resize((1024, 768) if land else (768, 1024), resample=Image.LANCZOS)


def labelled():
    return [r for r in MAN["rows"] if r["category"] != "skip"]


def _mm(d, fn):
    return fn(sw(np.pad(d, 1, mode="edge"), (3, 3)), axis=(-2, -1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    os.makedirs(f"{C.D}/input", exist_ok=True)
    if cmd == "inputs":
        rows = labelled()
        if C.SMOKE:
            rows = [r for c in ("opaque", "thin", "overlap") for r in [q for q in rows if q["category"] == c][:4]]
        for r in rows:
            prep(f"{os.environ['RB_VAL']}/{r['id']}_f22.JPG").save(f"{C.D}/input/{C.sid(r['id'])}.png")
        print(len(rows), "inputs", flush=True)
    elif cmd == "assign":
        reg = C.jload(f"{C.D}/regions40.json")
        out = dict(rule="README: E1 mask 2-60% and >= 2000 interior px; E2 >= 4 behind tiles; manifest order per category",
                   dev=[], test=[], confirm=[], ineligible=[], category={}, unassigned=[])
        filled = {c: [0, 0, 0] for c in QUOTA}
        for r in labelled():
            s = C.sid(r["id"])
            if s not in reg:
                continue
            g = reg[s]
            e1 = 0.02 <= g["subject_frac"] <= 0.60 and g["n_inner"] >= 2000
            e2 = len(g["tiles"]) >= 4
            c = r["category"]
            out["category"][s] = c
            if not (e1 and e2):
                out["ineligible"].append(dict(scene=s, category=c, E1=bool(e1), E2=bool(e2),
                                              subject_frac=g["subject_frac"], n_inner=g["n_inner"], n_behind=len(g["tiles"])))
                continue
            for k, name in enumerate(("dev", "test", "confirm")):
                if filled[c][k] < QUOTA[c][k]:
                    out[name].append(s)
                    filled[c][k] += 1
                    break
            else:
                out["unassigned"].append(s)
        out["filled"] = filled
        out["shortfall"] = {c: [QUOTA[c][k] - filled[c][k] for k in range(3)] for c in QUOTA}
        C.jdump(out, f"{C.D}/splits513.json")
        print({k: len(v) for k, v in out.items() if isinstance(v, list)}, "shortfall", out["shortfall"], flush=True)
    elif cmd == "targets":
        from huggingface_hub import snapshot_download
        sp = C.jload(f"{C.D}/splits513.json")
        scenes = sp["dev"] + sp["test"] + sp["confirm"]
        ids = [s[1:] for s in scenes]
        cache = snapshot_download("timseizinger/RealBokeh_3MP", repo_type="dataset",
                                  allow_patterns=[f"validation/gt/{i}/*" for i in ids] + [f"validation/metadata/{i}.json" for i in ids])
        os.makedirs(f"{C.D}/targets", exist_ok=True)
        have = {}
        for s, i in zip(scenes, ids):
            meta = json.load(open(f"{cache}/validation/metadata/{i}.json"))
            have[s] = []
            for av, f in zip(meta["target_avs"], meta["target_images"]):
                prep(f"{cache}/validation/{f}").save(f"{C.D}/targets/{s}_f{av:g}.png")
                have[s].append(av)
        C.jdump(have, f"{C.D}/targets513.json")
        print(len(scenes), "scenes' targets", flush=True)
    elif cmd == "maps":
        ddir = sys.argv[2] if len(sys.argv) > 2 else f"{C.D}/depth"
        mdir = sys.argv[3] if len(sys.argv) > 3 else f"{C.D}/mask"
        suf = sys.argv[4] if len(sys.argv) > 4 else "base"
        scenes = sys.argv[5].split(",") if len(sys.argv) > 5 else None
        sp = C.jload(f"{C.D}/splits513.json")
        scenes = scenes or (sp["dev"] + sp["test"] + sp["confirm"])
        os.makedirs(f"{C.D}/maps", exist_ok=True)
        foc = {}
        for s in scenes:                                            # = bd45.prepared_disp (mask median focus, flip)
            d = np.load(f"{ddir}/{s}_pred.npy").astype(np.float32)
            d = (d - d.min()) / (d.max() - d.min())
            dm = _mm(_mm(d, np.min), np.max)
            d = np.clip((d - dm.min()) / (dm.max() - dm.min()), 0, 1)
            m = np.array(Image.open(f"{mdir}/{s}.png").resize((d.shape[1], d.shape[0]), resample=Image.LANCZOS)
                         .convert("L")) / 255.0
            f = float(np.median(d[m > 0.5]))
            np.save(f"{C.D}/maps/{s}_{suf}.npy", (1 - d).astype(np.float32))
            foc[s] = 1 - f
        C.jdump(foc, f"{C.D}/maps/focus_{suf}.json")
        print(len(foc), "maps", suf, flush=True)
