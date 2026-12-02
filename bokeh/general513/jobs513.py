"""Study 13: job lists for BokehDiff (bd512.py) and Bokehlicious (bkl513.py); POST outputs (CPU); Q3 inputs.

usage:
  python jobs513.py q2                -> <OUT>/Q2/{bd_jobs,bkl_jobs}.json, POST renders, Q2/plan.json
  python jobs513.py mask2 <scenes>    -> data/mask2/<s>.png (D2 depth-consistent mask rule)
  python jobs513.py q3                -> <OUT>/Q3/bd_jobs.json (needs Q3/select.json, D1 depth and D2 masks)
  python jobs513.py q4                -> <OUT>/Q4/{bd_jobs}.json (needs Q3/decision.json)
Controller (frozen): K = fit45.plan_K(rule45, r, gap), gap = fit42.gap's definition (BokehDiff preprocessing of the
stored depth; focus = median inside the mask (> 0.5); median over ALL behind tiles of each tile's median |d - f|).
"""
import json
import os
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as sw
from PIL import Image
from scipy.ndimage import binary_dilation, label

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common513 as C  # noqa: E402
import fit45  # noqa: E402

RULE45 = C.jload(os.path.join(HERE, "..", "controller", "results", "rule45.json"))
MAP40 = C.jload(os.path.join(HERE, "..", "common", "results", "stage3", "mapping.json"))
KFIX = {f"{t:g}": float(MAP40["bokehdiff"]["gen"][f"{t:g}"]["setting"]) for t in C.LEVELS}
AVFIX = {f"{t:g}": float(MAP40["bokehlicious"]["gen"][f"{t:g}"]["setting"]) for t in C.LEVELS}


def _mm(d, fn):
    return fn(sw(np.pad(d, 1, mode="edge"), (3, 3)), axis=(-2, -1))


def prepared(depth_path):
    d = np.load(depth_path).astype(np.float32)
    d = (d - d.min()) / (d.max() - d.min())
    dm = _mm(_mm(d, np.min), np.max)
    return np.clip((d - dm.min()) / (dm.max() - dm.min()), 0, 1)


def gap(s, reg, depth_path, mask_path):                             # = fit42.gap with explicit inputs
    d = prepared(depth_path)
    m = np.array(Image.open(mask_path).resize((d.shape[1], d.shape[0]), resample=Image.LANCZOS).convert("L")) / 255.0
    f = np.median(d[m > 0.5])
    H, W = reg[s]["size"]
    d = np.asarray(Image.fromarray(d.astype(np.float32)).resize((W, H), resample=Image.BILINEAR))
    return float(np.median([np.median(np.abs(d[t["y"]:t["y"] + 64, t["x"]:t["x"] + 64] - f)) for t in reg[s]["tiles"]]))


def kmono(g):
    return {f"{t:g}": fit45.plan_K(RULE45, t, g) for t in C.LEVELS}


def job(tag, s, mapsuf, focus, K, **kw):
    return dict(tag=tag, input=f"{C.D}/input/{s}.png", map=f"{C.D}/maps/{s}_{mapsuf}.npy", focus=float(focus),
                K=float(K), seed=0, scene=s, **kw)


def levels():
    return C.LEVELS[:1] if C.SMOKE else C.LEVELS


if __name__ == "__main__":
    cmd = sys.argv[1]
    reg = C.jload(f"{C.D}/regions40.json")
    sp = C.jload(f"{C.D}/splits513.json")
    if cmd == "q2":
        test = sp["test"][:2] if C.SMOKE else sp["test"]
        foc = C.jload(f"{C.D}/maps/focus_base.json")
        bd, bk, plan = [], [], {}
        for s in test:
            g = gap(s, reg, f"{C.D}/depth/{s}_pred.npy", f"{C.D}/mask/{s}.png")
            km = kmono(g)
            plan[s] = dict(gap=g, monotone={k: v[0] for k, v in km.items()}, monotone_info={k: v[1] for k, v in km.items()},
                           fixed=KFIX, bkl_av=AVFIX)
            bd.append(job(f"q2/{s}/BDzero", s, "base", foc[s], 0.0, arm="BD-zero", r=0.0))
            bk.append(dict(tag=f"q2/{s}/BKLzero", input=f"{C.D}/input/{s}.png", av=20.0, scene=s, arm="BKL-zero", r=0.0))
            x = C.inp(s)
            msoft = C.mask_soft(s, x.shape[:2])
            for lv in levels():
                r = f"{lv:g}"
                bd.append(job(f"q2/{s}/BDfixed_r{r}", s, "base", foc[s], KFIX[r], arm="BD-fixed", r=lv))
                bd.append(job(f"q2/{s}/BDmono_r{r}", s, "base", foc[s], km[r][0], arm="BD-monotone", r=lv))
                bk.append(dict(tag=f"q2/{s}/BKL_r{r}", input=f"{C.D}/input/{s}.png", av=AVFIX[r], scene=s, arm="BKL", r=lv))
                C.save(C.post(x, msoft, lv), f"{C.OUT}/render/q2/{s}/POST_r{r}.png")
        C.jdump(bd, f"{C.OUT}/Q2/bd_jobs.json")
        C.jdump(bk, f"{C.OUT}/Q2/bkl_jobs.json")
        C.jdump(plan, f"{C.OUT}/Q2/plan.json")
        print(len(bd), "BokehDiff jobs,", len(bk), "Bokehlicious jobs, POST written", flush=True)
    elif cmd == "mask2":
        scenes = sys.argv[2].split(",")
        os.makedirs(f"{C.D}/mask2", exist_ok=True)
        info = {}
        for s in scenes:                                            # README Q3-D2
            H, W = reg[s]["size"]
            d = prepared(f"{C.D}/depth/{s}_pred.npy")
            d = np.asarray(Image.fromarray(d.astype(np.float32)).resize((W, H), resample=Image.BILINEAR))
            m = C.mask_soft(s, (H, W)) >= 0.5
            f = float(np.median(d[m]))
            cand = binary_dilation(m, iterations=16) & (np.abs(d - f) <= 0.10)
            lab, n = label(cand)
            if n == 0:
                new = m
            else:
                sizes = np.bincount(lab.ravel())[1:]
                new = lab == (1 + int(np.argmax(sizes)))
            Image.fromarray((new * 255).astype(np.uint8)).save(f"{C.D}/mask2/{s}.png")
            info[s] = dict(base_frac=float(m.mean()), new_frac=float(new.mean()), iou=float((m & new).sum() / max((m | new).sum(), 1)))
        C.jdump(info, f"{C.OUT}/Q3/mask2.json")
        print(info, flush=True)
    elif cmd == "q3":
        sel = C.jload(f"{C.OUT}/Q3/select.json")["scenes"]
        p2 = C.jload(f"{C.OUT}/Q2/plan.json")
        fb, fl, fm = (C.jload(f"{C.D}/maps/focus_{k}.json") for k in ("base", "L", "M"))
        bd, plan = [], {}
        for s in sel:
            gL = gap(s, reg, f"{C.D}/depthL/{s}_pred.npy", f"{C.D}/mask/{s}.png")
            gM = gap(s, reg, f"{C.D}/depth/{s}_pred.npy", f"{C.D}/mask2/{s}.png")
            kL, kM = kmono(gL), kmono(gM)
            plan[s] = dict(gap_base=p2[s]["gap"], gap_L=gL, gap_M=gM, K_base=p2[s]["monotone"],
                           K_L={k: v[0] for k, v in kL.items()}, K_M={k: v[0] for k, v in kM.items()})
            for lv in levels():
                r = f"{lv:g}"
                kb = p2[s]["monotone"][r]
                bd.append(job(f"q3/{s}/D1_r{r}", s, "L", fl[s], kL[r][0], arm="D1", r=lv))
                bd.append(job(f"q3/{s}/D1fixK_r{r}", s, "L", fl[s], kb, arm="D1-fixK", r=lv))
                bd.append(job(f"q3/{s}/D2_r{r}", s, "M", fm[s], kM[r][0], arm="D2", r=lv))
                bd.append(job(f"q3/{s}/D2fixK_r{r}", s, "M", fm[s], kb, arm="D2-fixK", r=lv))
            for K in C.K_SEARCH:
                bd.append(job(f"q3/{s}/D3_K{K}", s, "base", fb[s], K, arm="D3", K_grid=K))
        C.jdump(bd, f"{C.OUT}/Q3/bd_jobs.json")
        C.jdump(plan, f"{C.OUT}/Q3/plan.json")
        print(len(bd), "Q3 BokehDiff jobs", flush=True)
    elif cmd == "q4":
        dec = C.jload(f"{C.OUT}/Q3/decision.json")
        corr = dec["correction"]
        conf = sp["confirm"][:2] if C.SMOKE else sp["confirm"]
        fb = C.jload(f"{C.D}/maps/focus_base.json")
        bd, plan = [], {}
        for s in conf:
            g = gap(s, reg, f"{C.D}/depth/{s}_pred.npy", f"{C.D}/mask/{s}.png")
            kb = kmono(g)
            plan[s] = dict(gap=g, K_base={k: v[0] for k, v in kb.items()})
            for lv in levels():
                r = f"{lv:g}"
                bd.append(job(f"q4/{s}/BDmono_r{r}", s, "base", fb[s], kb[r][0], arm="BD-monotone", r=lv))
            if corr == "D1":
                fl = C.jload(f"{C.D}/maps/focus_L.json")
                kL = kmono(gap(s, reg, f"{C.D}/depthL/{s}_pred.npy", f"{C.D}/mask/{s}.png"))
                plan[s]["K_L"] = {k: v[0] for k, v in kL.items()}
                for lv in levels():
                    r = f"{lv:g}"
                    bd.append(job(f"q4/{s}/D1_r{r}", s, "L", fl[s], kL[r][0], arm="D1", r=lv))
            elif corr == "D2":
                fm = C.jload(f"{C.D}/maps/focus_M.json")
                kM = kmono(gap(s, reg, f"{C.D}/depth/{s}_pred.npy", f"{C.D}/mask2/{s}.png"))
                plan[s]["K_M"] = {k: v[0] for k, v in kM.items()}
                for lv in levels():
                    r = f"{lv:g}"
                    bd.append(job(f"q4/{s}/D2_r{r}", s, "M", fm[s], kM[r][0], arm="D2", r=lv))
            elif corr == "D3":
                for K in C.K_SEARCH:
                    bd.append(job(f"q4/{s}/D3_K{K}", s, "base", fb[s], K, arm="D3", K_grid=K))
        C.jdump(bd, f"{C.OUT}/Q4/bd_jobs.json")
        C.jdump(plan, f"{C.OUT}/Q4/plan.json")
        print(len(bd), "Q4 BokehDiff jobs, correction", corr, flush=True)
