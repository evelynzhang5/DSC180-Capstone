"""Experiment A (CPU): measurement tiles, CAL's deployed plan, job lists, A0 calibration and thresholds, A1 decision.

usage:
  python score512.py jobs <A0|A1> <calib|vary|test>   -> <OUT>/<stage>/jobs_<pass>.json (+ cal_plan.json)
  python score512.py calib                             -> <OUT>/A0/calib512.json      (after the calibration renders)
  python score512.py thresholds                        -> <OUT>/A0/thresholds512.json (after the variability renders)
  python score512.py decide                            -> <OUT>/A1/score512.json      (A1 only)
"""
import json
import os
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as sw
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "controller"))
import common512 as C  # noqa: E402
import blur40  # noqa: E402
import fit45  # noqa: E402

RULE45 = json.load(open(os.path.join(HERE, "..", "controller", "results", "rule45.json")))
SEEDS = [0] if C.SMOKE else [0, 1, 2]
G_METHODS = ["CAL", "A", "S", "SEPF", "SEPO", "ORBD"]           # BokehDiff renders per G variant
ALL_METHODS = ["CAL", "A", "S", "BLEND", "SEP-full", "SEP-oracle", "OR-BD"]
KNOWN = ["A", "S", "BLEND", "SEP-oracle"]                       # candidates for S*
REGS = ["pane", "surface", "overlap", "transmission", "band", "outside"]


# ---------------------------------------------------------------- tiles (plan: Measures, delivered blur)
def _clear(mask):
    return distance_transform_edt(~mask)


def tiles_outside(L):
    blob, pane = C.crop(L["mid_a"]) > 0.01, C.crop(L["pane"]) > 0.5
    db, dp = _clear(blob), _clear(pane)
    out = []
    for y in range(32, C.N - 32 - 64 + 1, 64):
        for x in range(32, C.N - 32 - 64 + 1, 64):
            if db[y:y + 64, x:x + 64].min() >= 40 and dp[y:y + 64, x:x + 64].min() >= 40:
                out.append(dict(y=y, x=x))
    return out


def tiles_inside(L):
    blob, pane, a = C.crop(L["mid_a"]) > 0.01, C.crop(L["pane"]) > 0.5, C.crop(L["alpha"])
    db = _clear(blob)
    taken = np.zeros((C.N, C.N), bool)
    out = []
    for y in range(32, C.N - 32 - 64 + 1, 32):
        for x in range(32, C.N - 32 - 64 + 1, 32):
            sl = (slice(y, y + 64), slice(x, x + 64))
            if pane[sl].all() and a[sl].max() <= 0.05 and db[sl].min() >= 40 and not taken[sl].any():
                out.append(dict(y=y, x=x))
                taken[sl] = True
    return out


_STACKS = {}


def delivered(x_u8, tiles, y_u8, key=None):
    if len(tiles) == 0:
        return dict(r=float("nan"), n_good=0, n_tiles=0)
    if key is None or key not in _STACKS:
        st = blur40.TileStack(x_u8, tiles)
        if key is not None:
            _STACKS[key] = st
    else:
        st = _STACKS[key]
    m = st.measure(y_u8)
    return dict(r=m["r"], n_good=m["n_good"], n_tiles=m["n_tiles"])


# ---------------------------------------------------------------- CAL as deployed (rule 45, estimated depth)
def _mm(d, fn):
    return fn(sw(np.pad(d, 1, mode="edge"), (3, 3)), axis=(-2, -1))


def cal_plan(sid, v, L):
    d = np.load(f"{C.OUT}/data/depth/{sid}_{v}_pred.npy").astype(np.float32)
    d = (d - d.min()) / (d.max() - d.min())
    dm = _mm(_mm(d, np.min), np.max)
    d = np.clip((d - dm.min()) / (dm.max() - dm.min()), 0, 1)
    pane = C.crop(L["pane"])
    m = np.asarray(Image.fromarray((pane * 255).astype(np.uint8)).resize((d.shape[1], d.shape[0]), Image.LANCZOS)) / 255.0
    f = float(np.median(d[m > 0.5]))
    d768 = np.asarray(Image.fromarray(d.astype(np.float32)).resize((C.N, C.N), resample=Image.BILINEAR))
    excl = binary_dilation(pane > 0.5, iterations=24)
    gaps = []
    for y in range(0, C.N - 64 + 1, 64):
        for x in range(0, C.N - 64 + 1, 64):
            if excl[y:y + 64, x:x + 64].any():
                continue
            t = d768[y:y + 64, x:x + 64]
            if np.median(t) > f and np.percentile(np.abs(t - f), 10) >= 0.15:
                gaps.append(float(np.median(np.abs(t - f))))
    fallback = len(gaps) == 0
    gap = float(np.median(np.abs(d768 - f)[~excl])) if fallback else float(np.median(gaps))
    np.save(f"{C.OUT}/data/maps/{sid}_{v}_CAL.npy", (1 - d).astype(np.float32))
    Ks = {str(int(r)): fit45.plan_K(RULE45, r, gap) for r in C.LEVELS}
    return dict(focus=1 - f, gap=gap, n_gap_tiles=len(gaps), gap_fallback=fallback,
                K={k: v_[0] for k, v_ in Ks.items()}, K_info={k: v_[1] for k, v_ in Ks.items()})


# ---------------------------------------------------------------- job lists
def jobs(stage, pss):
    D = f"{C.OUT}/data"
    J = []

    def job(tag, inp, mp, f, K, seed=0, **kw):
        J.append(dict(tag=tag, input=inp, map=mp, focus=float(f), K=float(K), seed=int(seed), **kw))

    if pss == "calib":
        for sid in C.sets("A0"):
            for K in ([8, 32] if C.SMOKE else C.K_GRID):
                job(f"{sid}/calK{K}", f"{D}/input/{sid}_N.png", f"{D}/maps/{sid}_S.npy", C.FOC, K, set=sid, K_grid=K)
        J.append(dict(J[0], tag=J[0]["tag"] + "_c4", c4_of=J[0]["tag"]))
        return J
    cal = C.jload(f"{C.OUT}/A0/calib512.json")
    plans = {}
    for sid in C.sets(stage):
        L = C.layers(sid)
        plans[sid] = {v: cal_plan(sid, v, L) for v in ["G", "P"]}
    C.jdump(plans, f"{C.OUT}/{stage}/cal_plan.json")
    seeds = SEEDS if pss == "vary" else [0]
    for sid in C.sets(stage):
        for lv in C.levels():
            r = str(int(lv))
            K = cal["K"][r]
            S, A = f"{D}/maps/{sid}_S.npy", f"{D}/maps/{sid}_A.npy"
            for s in seeds:
                t = f"{sid}/{{}}_r{r}_s{s}"
                cp = plans[sid]["G"]
                job(t.format("CAL"), f"{D}/input/{sid}_G.png", f"{D}/maps/{sid}_G_CAL.npy", cp["focus"],
                    cp["K"][r], s)
                job(t.format("A"), f"{D}/input/{sid}_G.png", A, C.FOC, K, s)
                job(t.format("S"), f"{D}/input/{sid}_G.png", S, C.FOC, K, s)
                job(t.format("SEPF"), f"{C.OUT}/sep/{sid}_G_full_B.png", S, C.FOC, K, s)
                job(t.format("SEPO"), f"{C.OUT}/sep/{sid}_G_oracle_B.png", S, C.FOC, K, s)
                job(t.format("ORBD"), f"{D}/input/{sid}_N.png", S, C.FOC, K, s)    # = BD-true on N
                if pss == "test":
                    pp = plans[sid]["P"]
                    job(t.format("PBD"), f"{D}/input/{sid}_P.png", A, C.FOC, K, s)
                    job(t.format("PCAL"), f"{D}/input/{sid}_P.png", f"{D}/maps/{sid}_P_CAL.npy", pp["focus"],
                        pp["K"][r], s)
    return J


# ---------------------------------------------------------------- outputs of the methods (plan: Methods)
def npy(p):
    return np.load(p).astype(np.float64)


def outputs(sid, r, s, L, variant="G"):
    rd = lambda m: C.load_lin(f"{C.OUT}/render/{sid}/{m}_r{r}_s{s}.png")
    if variant == "N":
        return {"BD-true": rd("ORBD")}
    if variant == "P":
        return {"BD-true": rd("PBD"), "CAL": rd("PCAL")}
    a = C.crop(L["alpha"]).astype(np.float64)[..., None]
    F = C.crop(L["F"]).astype(np.float64)
    sp = f"{C.OUT}/sep/{sid}_G"
    o = {"CAL": rd("CAL"), "A": rd("A"), "S": rd("S")}
    o["BLEND"] = a * o["A"] + (1 - a) * o["S"]
    ah = npy(f"{sp}_full_alpha.npy")[..., None]
    o["SEP-full"] = ah * npy(f"{sp}_full_F.npy") + (1 - ah) * rd("SEPF")
    o["SEP-oracle"] = a * npy(f"{sp}_oracle_F.npy") + (1 - a) * rd("SEPO")
    o["OR-BD"] = a * F + (1 - a) * rd("ORBD")
    return o


def hp(x):
    return x - np.stack([gaussian_filter(x[..., c], 2.0) for c in range(3)], -1)


def measure_set(sid, r, s, L, variant="G"):
    a768, p768 = C.crop(L["alpha"]).astype(np.float64), C.crop(L["pane"])
    av = a768 if variant == "G" else (p768 if variant == "P" else np.zeros_like(a768))
    regs = C.regions(av, p768)
    R = npy(f"{C.OUT}/ref/{sid}_{variant}_r{r}.npy")
    det = binary_dilation((av >= 0.2) & (p768 > 0.5), iterations=2) & (p768 > 0.5)
    x_in = C.load_u8(f"{C.OUT}/data/input/{sid}_{variant}.png")
    x_bg = C.load_u8(f"{C.OUT}/data/input/{sid}_N.png")
    to, ti = tiles_outside(L), tiles_inside(L)
    rows = {}
    for m, y in outputs(sid, r, s, L, variant).items():
        yu = C.to_srgb(y) * 255
        q = dict(err=C.region_err(y, R, regs))
        q["detail_corr"] = (float(np.corrcoef(hp(y)[det].ravel(), hp(R)[det].ravel())[0, 1])
                            if det.sum() >= C.MIN_PX else float("nan"))
        q["blur_out"] = delivered(x_in, to, yu, key=(sid, variant, "out"))
        q["blur_in"] = (delivered(x_bg, ti, yu, key=(sid, "in")) if variant == "G"
                        else dict(r=float("nan"), n_good=0, n_tiles=0))
        rows[m] = q
    return rows


# ---------------------------------------------------------------- statistics
rng = np.random.default_rng(0)


def boot(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(n=0, est=float("nan"), lo=float("nan"), hi=float("nan"))
    b = [np.mean(rng.choice(v, len(v))) for _ in range(10000)]
    return dict(n=int(len(v)), est=float(np.mean(v)), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))


# ---------------------------------------------------------------- A0: calibration
def calib():
    rows = C.jload(f"{C.OUT}/render/bd512_A0_calib.json")["rows"]
    pts = []
    per = []
    for q in rows:
        if "c4_of" in q:
            continue
        sid = q["set"]
        L = C.layers(sid)
        x = C.load_u8(f"{C.OUT}/data/input/{sid}_N.png")
        d = delivered(x, tiles_outside(L), C.load_u8(f"{C.OUT}/render/{q['tag']}.png"), key=(sid, "N", "out"))
        per.append(dict(set=sid, K=q["K_grid"], **d))
        if np.isfinite(d["r"]):
            pts.append((q["K_grid"], d["r"]))
        print("calib", sid, q["K_grid"], d, flush=True)
    kx, ky = fit45.fit([p[0] for p in pts], [p[1] for p in pts])
    out = dict(knots_K=kx.tolist(), knots_r=ky.tolist(), points=per, K={}, level_used={}, replaced={}, flags={})
    for lv in C.LEVELS:
        t = lv
        if t > ky.max():
            t2 = float(np.floor(ky.max()))
            out["replaced"][str(int(lv))] = t2 if t2 >= 2 else None
            t = t2
        x, flag = fit45.inverse(kx, ky, t)
        out["K"][str(int(lv))] = float(np.clip(x, 4, 64))
        out["level_used"][str(int(lv))] = t
        out["flags"][str(int(lv))] = flag
    out["n_tiles_outside"] = {s: len(tiles_outside(C.layers(s))) for s in C.sets("A0")}
    C.jdump(out, f"{C.OUT}/A0/calib512.json")
    print("calibration K", out["K"], "levels", out["level_used"], "replaced", out["replaced"], flush=True)


# ---------------------------------------------------------------- A0: variability, checks, budget
def interpretable(checks):
    """plan: C1-C4 failures make the stage not interpretable; C5 only flags SEP-full (never dropped)."""
    return bool(all(checks[k] for k in ["C1", "C2", "C3", "C4", "C4_pisa_fp32"]))


def thresholds():
    run = C.jload(f"{C.OUT}/render/bd512_A0_vary.json")
    cal = C.jload(f"{C.OUT}/A0/calib512.json")
    per = {}
    for sid in C.sets("A0"):
        L = C.layers(sid)
        for lv in C.levels():
            r = int(lv)
            for s in SEEDS:
                for m, q in measure_set(sid, r, s, L).items():
                    per.setdefault(m, {}).setdefault(sid, {}).setdefault(s, []).append(q["err"]["pane"])
                    print("vary", sid, r, s, m, round(q["err"]["pane"], 3), "blur_out", q["blur_out"]["r"],
                          "blur_in", q["blur_in"]["r"], flush=True)
    sig = {}
    for m, d in per.items():
        sds = [np.std([np.mean(v) for v in d[sid].values()], ddof=1) for sid in d if len(d[sid]) > 1]
        sig[m] = float(np.mean(sds)) if sds else float("nan")
    level_err = {m: {sid: float(np.mean(d[sid][0])) for sid in d} for m, d in per.items()}
    ref, sep = C.jload(f"{C.OUT}/A0/ref512.json"), C.jload(f"{C.OUT}/A0/sep512.json")
    calrun = C.jload(f"{C.OUT}/render/bd512_A0_calib.json")
    checks = dict(C1=ref.get("C1_pass"), C2=ref.get("C2_pass"), C3=ref.get("C3_pass"),
                  C4=calrun["c4"].get("pass"), C4_pisa_fp32=calrun["pisa_fp32_only"] and run["pisa_fp32_only"],
                  C5=sep["C5_pass"], C5_values=sep["C5"])
    rs = [q["render_s"] for q in run["rows"]]
    n_a1 = C.N_TEST * len(C.LEVELS) * (len(G_METHODS) + 2)
    ref_per = np.mean([v for v in ref["seconds"].values()])
    proj_h = (n_a1 * np.mean(rs) + C.N_TEST * len(C.LEVELS) * ref_per / 2 + 2 * 300 + 600) / 3600
    out = dict(sigma_seed=sig, sigma_ref_pane=ref.get("sigma_ref_pane"), dev_err_pane_seed0=level_err,
               checks=checks, all_checks_pass=interpretable(checks), sep_full_flagged=not checks["C5"],
               render_s_mean=float(np.mean(rs)), render_s_max=float(np.max(rs)), a1_renders=n_a1,
               a1_projected_gpu_h=float(proj_h), a1_cap_gpu_h=1.25, a1_within_cap=bool(proj_h <= 1.25),
               calibration=dict(K=cal["K"], level_used=cal["level_used"], replaced=cal["replaced"]))
    C.jdump(out, f"{C.OUT}/A0/thresholds512.json")
    print(json.dumps({k: v for k, v in out.items() if k != "dev_err_pane_seed0"}, indent=1, default=float))


# ---------------------------------------------------------------- A1: decision (frozen rule)
def decide():
    th = C.jload(f"{C.OUT}/A0/thresholds512.json")
    sids = C.sets("A1")
    lv = [int(x) for x in C.levels()]
    G, Nn, P = {}, {}, {}
    for sid in sids:
        L = C.layers(sid)
        G[sid] = {r: measure_set(sid, r, 0, L, "G") for r in lv}
        Nn[sid] = {r: measure_set(sid, r, 0, L, "N") for r in lv}
        P[sid] = {r: measure_set(sid, r, 0, L, "P") for r in lv}
        print("scored", sid, flush=True)

    def setval(D, sid, m, key="pane"):
        return float(np.nanmean([D[sid][r][m]["err"][key] for r in lv]))

    mean_pane = {m: float(np.mean([setval(G, s, m) for s in sids])) for m in ALL_METHODS}
    Sst = min(KNOWN, key=lambda m: mean_pane[m])
    g = np.array([setval(G, s, Sst) for s in sids])
    n = np.array([setval(Nn, s, "BD-true") for s in sids])
    p = np.array([setval(P, s, "BD-true") for s in sids])
    o = np.array([setval(G, s, "OR-BD") for s in sids])
    bGN, bGP, bOG = boot(g - n), boot(g - p), boot(o - g)
    a11 = dict(ratio=float(g.mean() / max(n.mean(), p.mean())), G_minus_N=bGN, G_minus_P=bGP,
               n_worse_both=int(((g > n) & (g > p)).sum()))
    a11["pass"] = bool(a11["ratio"] >= 1.25 and bGN["lo"] > 0 and bGP["lo"] > 0 and a11["n_worse_both"] >= 8)
    sig = th["sigma_seed"].get(Sst, float("nan"))
    a12 = dict(rel_change=float(o.mean() / g.mean() - 1), OR_minus_S=bOG, n_better=int((o < g).sum()),
               abs_reduction=float(g.mean() - o.mean()), two_sigma_seed=float(2 * sig))
    a12["pass"] = bool(a12["rel_change"] <= -0.25 and bOG["hi"] < 0 and a12["n_better"] >= 8
                       and a12["abs_reduction"] >= 2 * sig)
    sep_flag = not th["checks"]["C5"]
    if not interpretable(th["checks"]):
        reading = "NOT INTERPRETABLE: an A0 check failed"
    elif a11["pass"] and a12["pass"]:
        reading = "A1-1 and A1-2 pass: Experiment B is justified on this benchmark (plan B next, smoke test first)"
    elif not a11["pass"]:
        reading = "A1-1 fails: no meaningful overlap-concentrated error established; do not train for this benchmark"
    else:
        reading = "A1-1 passes, A1-2 fails: error not removed with true layers; B as planned not justified"
    report = dict(S_star=Sst, mean_pane=mean_pane, sep_full_flagged_C5=sep_flag, A1_1=a11, A1_2=a12, reading=reading,
                  per_region={m: {k: float(np.nanmean([setval(G, s, m, k) for s in sids])) for k in REGS}
                              for m in ALL_METHODS},
                  decomposition=dict(layer_information=float(g.mean() - o.mean()), editor_rendering=float(o.mean())))
    C.jdump(dict(report=report, G=G, N=Nn, P=P), f"{C.OUT}/A1/score512.json")
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "jobs":
        stage, pss = sys.argv[2], sys.argv[3]
        J = jobs(stage, pss)
        C.jdump(J, f"{C.OUT}/{stage}/jobs_{pss}.json")
        print(f"{len(J)} jobs -> {stage}/jobs_{pss}.json", flush=True)
    elif cmd == "calib":
        calib()
    elif cmd == "thresholds":
        thresholds()
    elif cmd == "decide":
        decide()
