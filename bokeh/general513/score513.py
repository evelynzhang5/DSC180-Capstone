"""Study 13 scoring (CPU, on saved outputs). README: Q2 measures, Q3 selection/attribution, Q4 decision.

usage: python score513.py q2 | q3select | q3 | q4
"""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common513 as C  # noqa: E402

reg = C.jload(f"{C.D}/regions40.json")
sp = C.jload(f"{C.D}/splits513.json")
q1 = C.jload(f"{C.OUT}/Q1/q1513.json")
TH = q1["thresholds"] if q1["gate"]["preservation_valid"] else None
REAL_OK = q1["gate"]["real_reference_valid"]
E3 = set(q1["gate"]["E3_test_ok"])
ARMS2 = ["BD-fixed", "BD-monotone", "POST", "BKL"]
FILE2 = {"BD-fixed": "BDfixed", "BD-monotone": "BDmono", "POST": "POST", "BKL": "BKL"}
CATS = ["opaque", "thin", "overlap"]
_scenes = {}


def scene(s):
    if s not in _scenes:
        _scenes[s] = C.Scene(s, reg)
        assert _scenes[s].hash == q1["region_hashes"].get(s, _scenes[s].hash), "regions changed since Q1"
    return _scenes[s]


def depth_for_boundary(s, S):
    d = np.load(f"{C.D}/depth/{s}_pred.npy").astype(np.float32)
    H, W = S.shape
    d = np.asarray(Image.fromarray(d).resize((W, H), resample=Image.BILINEAR)).astype(np.float64)
    return d, float(np.median(d[S.subj]))


def lin_err(y, ref, S):
    yl, rl = C.lin(y), C.lin(ref)
    g = np.array([(yl[..., c] * rl[..., c]).sum() / max((yl[..., c] ** 2).sum(), 1e-12) for c in range(3)])
    out = {}
    for name, m in (("subject", S.interior), ("band", S.band), ("behind", S.evmask)):
        out[f"raw_{name}"] = float(np.abs(yl - rl).mean(-1)[m].mean() * 255) if m.any() else float("nan")
        out[f"gain_{name}"] = float(np.abs(yl * g - rl).mean(-1)[m].mean() * 255) if m.any() else float("nan")
    return out


def matched_aperture(s, r):
    rb = C.jload(f"{C.D}/realblur513.json").get(s, {})
    best = None
    for av, rr in rb.items():
        if np.isfinite(rr) and abs(rr - r) <= C.TOL(r) and (best is None or abs(rr - r) < abs(rb[best] - r)):
            best = av
    return best


def cell(S, y, r, with_boundary=True, depth=None):
    b = S.blur(y)
    p = S.pres(y)
    q = dict(r_hat=b["r"], n_good=b["n_good"], measurable=bool(np.isfinite(b["r"])),
             on_target=C.on_target(b["r"], r) if r else None,
             abs_err=float(abs(b["r"] - r)) if np.isfinite(b["r"]) and r else float("nan"),
             pres=p, preserved=C.preserved(p, TH))
    q["joint"] = bool(q["on_target"] and (q["preserved"] if q["preserved"] is not None else True)) if r else None
    if with_boundary and depth is not None:
        q["boundary"] = C.M40.boundary(S.x, y, S.subj, S.ev, depth[0], depth[1])
    return q


def summarise(rows, arms, scenes, cats):
    out = {}
    for a in arms:
        out[a] = {}
        for cname, ss in [("all", scenes)] + [(c, [s for s in scenes if cats[s] == c]) for c in CATS]:
            per = {k: [] for k in ("on_target", "preserved", "joint", "abs_err", "coverage", "hf_ratio")}
            for s in ss:
                rr = [q for q in rows if q["scene"] == s and q["arm"] == a and q.get("r")]
                if not rr:
                    continue
                per["on_target"].append(np.mean([bool(q["on_target"]) for q in rr]))
                per["coverage"].append(np.mean([q["measurable"] for q in rr]))
                per["joint"].append(np.mean([bool(q["joint"]) for q in rr]))
                if rr[0]["preserved"] is not None:
                    per["preserved"].append(np.mean([q["preserved"] for q in rr]))
                e = [q["abs_err"] for q in rr if np.isfinite(q["abs_err"])]
                per["abs_err"].append(np.median(e) if e else np.nan)
                per["hf_ratio"].append(np.median([q["pres"]["hf_ratio"] for q in rr]))
            out[a][cname] = {k: C.boot(v) for k, v in per.items()}
            out[a][cname]["n_scenes"] = len([s for s in ss if any(q["scene"] == s and q["arm"] == a for q in rows)])
    return out


def q2():
    test = sp["test"]
    if C.SMOKE:
        test = test[:2]
    cats = sp["category"]
    rows = []
    for s in test:
        S = scene(s)
        dep = depth_for_boundary(s, S)
        for z in ("BDzero", "BKLzero"):
            p = f"{C.OUT}/render/q2/{s}/{z}.png"
            if os.path.exists(p):
                rows.append(dict(scene=s, category=cats[s], arm=z, r=0.0, **cell(S, C.img(p), 0.0, False)))
        for a in ARMS2:
            for lv in (C.LEVELS[:1] if C.SMOKE else C.LEVELS):
                p = f"{C.OUT}/render/q2/{s}/{FILE2[a]}_r{lv:g}.png"
                if not os.path.exists(p):
                    rows.append(dict(scene=s, category=cats[s], arm=a, r=lv, missing=True, measurable=False,
                                     on_target=False, joint=False, abs_err=float("nan"), preserved=None,
                                     pres=dict(hf_ratio=float("nan"))))
                    continue
                y = C.img(p)
                q = dict(scene=s, category=cats[s], arm=a, r=lv, **cell(S, y, lv, True, dep))
                if REAL_OK and s in E3:
                    av = matched_aperture(s, lv)
                    q["real_av"] = av
                    if av is not None:
                        q["real_err"] = lin_err(y, C.target(s, float(av)), S)
                rows.append(q)
        print("scored", s, flush=True)
    summ = summarise(rows, ARMS2, test, cats)
    rt = {}
    for f in ("bd512_Q2.json", "bkl513_Q2.json"):
        p = f"{C.OUT}/render/{f}"
        if os.path.exists(p):
            for q in C.jload(p)["rows"]:
                rt.setdefault(q["arm"], []).append(q["render_s"])
    prep = C.jload(f"{C.OUT}/Q2/prep_timing.json") if os.path.exists(f"{C.OUT}/Q2/prep_timing.json") else {}
    pre = sum(v["median_s"] for v in prep.values()) if prep else float("nan")
    runtime = {a: dict(render_median_s=float(np.median(v)), n=len(v)) for a, v in rt.items()}
    for a in ("BD-fixed", "BD-monotone"):
        if a in runtime:
            runtime[a]["end_to_end_s"] = runtime[a]["render_median_s"] + pre
    runtime["POST"] = dict(end_to_end_s=float(prep.get("birefnet", {}).get("median_s", float("nan"))), note="mask + CPU blur")
    if "BKL" in runtime:
        runtime["BKL"]["end_to_end_s"] = runtime["BKL"]["render_median_s"]
    real = {}
    for a in ARMS2:
        rr = [q for q in rows if q["arm"] == a and q.get("real_err")]
        real[a] = dict(n_cells=len(rr), n_scenes=len({q["scene"] for q in rr}),
                       **{k: C.boot([np.mean([q["real_err"][k] for q in rr if q["scene"] == s])
                                     for s in sorted({q["scene"] for q in rr})]) for k in
                          (["raw_subject", "gain_subject", "raw_band", "gain_band", "raw_behind", "gain_behind"] if rr else [])})
    C.jdump(dict(summary=summ, runtime=runtime, real_reference=real, preservation_rule_valid=TH is not None,
                 real_reference_valid=REAL_OK, E3_scenes=sorted(E3), rows=rows), f"{C.OUT}/Q2/q2513.json")
    for a in ARMS2:
        print(a, {c: (round(summ[a][c]["on_target"]["est"], 2), round(summ[a][c]["joint"]["est"], 2),
                      round(summ[a][c]["preserved"]["est"], 2) if summ[a][c]["preserved"]["n"] else None) for c in ["all"] + CATS})


def failed(q):
    return not (q["measurable"] and q["on_target"] and (q["preserved"] if q["preserved"] is not None else True))


def q3select():                                                     # README Q3 selection rule (frozen)
    d = C.jload(f"{C.OUT}/Q2/q2513.json")
    man = C.jload(f"{HERE}/manifest513.json")["rows"]
    order = [C.sid(r["id"]) for r in man]
    test = [s for s in order if s in set(sp["test"])]
    fails = []
    for s in test:
        rr = [q for q in d["rows"] if q["scene"] == s and q["arm"] == "BD-monotone"]
        if not rr:
            continue
        off = any(q["measurable"] and not q["on_target"] for q in rr)
        pf = any(q["preserved"] is False for q in rr)
        unm = all(not q["measurable"] for q in rr)
        if off or pf or unm:
            fails.append(s)
    cats = sp["category"]
    picked, per = [], {c: 0 for c in CATS}
    queues = {c: [s for s in fails if cats[s] == c] for c in ("overlap", "thin", "opaque")}
    while len(picked) < 6 and any(queues.values()):
        progressed = False
        for c in ("overlap", "thin", "opaque"):
            if queues[c] and per[c] < 2 and len(picked) < 6:
                picked.append(queues[c].pop(0)); per[c] += 1; progressed = True
        if not progressed:
            break
    rest = [s for s in fails if s not in picked]
    while len(picked) < 6 and rest:
        picked.append(rest.pop(0))
    if C.SMOKE:
        picked = picked[:1] or sp["test"][:1]
    C.jdump(dict(rule="README Q3", failing_scenes=fails, scenes=picked), f"{C.OUT}/Q3/select.json")
    print("Q3 failing", len(fails), "selected", picked, flush=True)


def q3():
    sel = C.jload(f"{C.OUT}/Q3/select.json")["scenes"]
    d2 = C.jload(f"{C.OUT}/Q2/q2513.json")
    rows, attrib = [], []
    for s in sel:
        S = scene(s)
        base = {q["r"]: q for q in d2["rows"] if q["scene"] == s and q["arm"] == "BD-monotone"}
        grid = {}
        for K in C.K_SEARCH:
            p = f"{C.OUT}/render/q3/{s}/D3_K{K}.png"
            if os.path.exists(p):
                y = C.img(p)
                grid[K] = (y, S.blur(y, "sel")["r"])
        for lv in (C.LEVELS[:1] if C.SMOKE else C.LEVELS):
            r = f"{lv:g}"
            res = {"base": base[lv]}
            for a in ("D1", "D1fixK", "D2", "D2fixK"):
                p = f"{C.OUT}/render/q3/{s}/{a}_r{r}.png"
                if os.path.exists(p):
                    res[a] = cell(S, C.img(p), lv, False)
            meas = {K: v for K, v in grid.items() if np.isfinite(v[1])}
            desc = len(S.sel) < 2
            if meas:
                Kb = min(meas, key=lambda K: abs(meas[K][1] - lv))
                res["D3"] = dict(cell(S, meas[Kb][0], lv, False), K_selected=Kb, r_sel=meas[Kb][1], descriptive=desc)
            for a, q in res.items():
                rows.append(dict(scene=s, category=sp["category"][s], r=lv, arm=a,
                                 **{k: v for k, v in q.items() if k not in ("boundary", "real_err", "scene", "category", "arm", "r")}))
            if failed(base[lv]):
                fix = None
                for a in ("D3", "D1", "D2"):
                    q = res.get(a)
                    if q and not failed(q) and not (base[lv]["preserved"] and q["preserved"] is False):
                        fix = a
                        break
                attrib.append(dict(scene=s, r=lv, first_fix=fix or "renderer_limit_at_these_inputs",
                                   fixed_by={a: (a in res and not failed(res[a])) for a in ("D1", "D1fixK", "D2", "D2fixK", "D3")}))
        print("Q3 scored", s, flush=True)
    nf = len(attrib)
    cand = {}
    for a in ("D1", "D2", "D3"):
        fixed = sum(q["fixed_by"][a] for q in attrib)
        added = sum(1 for q in rows if q["arm"] == a and q.get("preserved") is False and
                    any(b["scene"] == q["scene"] and b["r"] == q["r"] and b["arm"] == "base" and b.get("preserved")
                        for b in rows))
        cand[a] = dict(fixed=int(fixed), failed_cells=nf, frac=fixed / nf if nf else 0.0, added_preservation_failures=added,
                       qualifies=bool(nf and fixed / nf >= 0.5 and added == 0))
    q = [a for a in ("D1", "D2", "D3") if cand[a]["qualifies"]]
    corr = max(q, key=lambda a: (cand[a]["fixed"], -("D1", "D2", "D3").index(a))) if q else None
    C.jdump(dict(candidates=cand, correction=corr, run_q4=corr is not None,
                 note="D4 (true transmission) not rerun: Experiment A answers it on synthetic scenes; blocked for real scenes"),
            f"{C.OUT}/Q3/decision.json")
    C.jdump(dict(rows=rows, attribution=attrib), f"{C.OUT}/Q3/q3513.json")
    print("Q3 candidates", cand, "-> correction", corr, flush=True)


def q4():
    dec = C.jload(f"{C.OUT}/Q3/decision.json")
    corr = dec["correction"]
    conf = sp["confirm"][:2] if C.SMOKE else sp["confirm"]
    rows = []
    for s in conf:
        S = scene(s)
        grid = {}
        if corr == "D3":
            for K in C.K_SEARCH:
                y = C.img(f"{C.OUT}/render/q4/{s}/D3_K{K}.png")
                grid[K] = (y, S.blur(y, "sel")["r"])
        for lv in (C.LEVELS[:1] if C.SMOKE else C.LEVELS):
            r = f"{lv:g}"
            rows.append(dict(scene=s, category=sp["category"][s], r=lv, arm="base",
                             **cell(S, C.img(f"{C.OUT}/render/q4/{s}/BDmono_r{r}.png"), lv, False)))
            if corr in ("D1", "D2"):
                y = C.img(f"{C.OUT}/render/q4/{s}/{corr}_r{r}.png")
                rows.append(dict(scene=s, category=sp["category"][s], r=lv, arm=corr, **cell(S, y, lv, False)))
            else:
                meas = {K: v for K, v in grid.items() if np.isfinite(v[1])}
                if meas:
                    Kb = min(meas, key=lambda K: abs(meas[K][1] - lv))
                    rows.append(dict(scene=s, category=sp["category"][s], r=lv, arm=corr, K_selected=Kb,
                                     **cell(S, meas[Kb][0], lv, False)))
    sc = sorted({q["scene"] for q in rows})
    j = lambda a, s: np.mean([bool(q["joint"]) for q in rows if q["arm"] == a and q["scene"] == s] or [0])  # noqa: E731
    pr = lambda a, s: np.mean([bool(q["preserved"]) for q in rows if q["arm"] == a and q["scene"] == s] or [0])  # noqa: E731
    dj = C.boot([j(corr, s) - j("base", s) for s in sc])
    dp = float(np.mean([pr(corr, s) for s in sc]) - np.mean([pr("base", s) for s in sc])) if TH is not None else float("nan")
    ok = bool(dj["est"] >= 0.15 and dj["lo"] > 0 and (TH is None or dp >= -0.05))
    C.jdump(dict(correction=corr, joint_diff=dj, preservation_diff=dp, confirmed=ok, rows=rows,
                 cost_renders_per_image=len(C.K_SEARCH) if corr == "D3" else 1), f"{C.OUT}/Q4/q4513.json")
    print("Q4", corr, "joint diff", dj, "pres diff", dp, "confirmed", ok, flush=True)


if __name__ == "__main__":
    {"q2": q2, "q3select": q3select, "q3": q3, "q4": q4}[sys.argv[1]]()
