"""Study 3, part B driver: learned vs random encoder direction at matched immediate output change (README section B).
Resumable; one ledger; CamEdit val pairs only. Reuses night 50's sampler (Steer), pair helpers and meters unchanged.

usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/steer51/spec51.py
"""
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "steer50"))
import night50 as N   # noqa: E402  (sets sys.path, C.LAYERS["enc"], Steer, Ctx, Ledger, Records)
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402

C, N9 = N.C, N.N9
OUT = N.P48L.parent / "steer51"
N.OUT = OUT                                   # Ledger, Records and stage files go to outputs/steer51
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(B=2.0), 2.0, 0.0
K0, KF = 25, 31
ACT = list(range(31, 50))
S_AMP = 4.0
WL = [0.7, 0.35, 1.4]                          # learned feature strengths, priority order (0.7 always kept)
RSEEDS = list(range(777, 785))                 # 8 random directions, j = 1..8
W_MAX, TOL = 8.0, 0.05
SHEET_N = 4


def log(msg):
    C.log(f"[spec51] {msg}")


def split_pairs():
    """val pairs in sha1 order, minus the 12 used in night 49 / night 50 E5; first 8 calibrate, the rest evaluate."""
    val = [p for p in N9.camedit_pairs() if p["split"] == "val"]
    val.sort(key=lambda p: hashlib.sha1(p["id"].encode()).hexdigest())
    assert [p["id"] for p in val[:12]] == [p["id"] for p in N9.diag_pairs()]
    rest = val[12:]
    return rest[:8], rest[8:]


class Run:
    def __init__(self):
        self.ctx = N.Ctx()
        self.ctx.dirs["enc"] = torch.load(N.P48L.parent / "steer50" / "enc_direction.pt").float()
        self.S = N.Steer(self.ctx.sd)
        self.sd = self.ctx.sd
        self.D = type("D", (), {"sd": self.sd})()
        self.prep = {}

    def act(self, kind, w):
        d = self.ctx.direction("enc", "learned" if kind == "learned" else kind)
        return dict(layer="enc", d=d, w=float(w), s=S_AMP, steps=ACT)

    @torch.no_grad()
    def z_at(self, zt, k1):
        """Unedited continuation from K0 to k1 with exactly Steer.continue_'s arithmetic."""
        sd, z = self.sd, zt
        for k in range(K0, k1):
            t, a = sd.ts[k], sd.alpha_at(k)
            zf = z.float()
            e = sd.eps(z, t, self.ctx.empty).float()
            x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
            e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
            z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
        return z

    @torch.no_grad()
    def m_imm(self, z31, act):
        """immediate output change at KF: ||s (x0h - x0c)|| / ||x0||, the first entry of Steer's x0_rel."""
        sd = self.sd
        t, a = sd.ts[KF], sd.alpha_at(KF)
        zf = z31.float()
        e = sd.eps(z31, t, self.ctx.empty).float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        term = self.S._act(z31, t, self.ctx.empty, a, act, self.S._info(), KF)
        return float(term.norm() / (x0.norm() + 1e-12))

    def zt(self, pid, img):
        return N9.Diag.noised(self.D, img, pid, K0)


# ---------------------------------------------------------------- calibration (calibration subset only)
def calibrate(R, cal):
    f = OUT / "matched_strengths.json"
    if f.exists():
        return json.loads(f.read_text())
    t0 = time.time()
    z31 = []
    for p in cal:
        sh, _ = N9.load_pair(p["id"])
        z31.append(R.z_at(R.zt(p["id"], sh), KF))
    med = lambda kind, w: float(np.median([R.m_imm(z, R.act(kind, w)) for z in z31]))
    res = dict(calibration_pairs=[p["id"] for p in cal], k=KF, s=S_AMP, tol=TOL, w_max=W_MAX, learned={}, matched={})
    for wl in WL:
        per = [R.m_imm(z, R.act("learned", wl)) for z in z31]
        tgt = float(np.median(per))
        res["learned"][str(wl)] = dict(m_median=tgt, m_per_pair=per)
        res["matched"][str(wl)] = {}
        for j, seed in enumerate(RSEEDS, 1):
            hist = []
            m_hi = med(seed, W_MAX)
            hist.append((W_MAX, m_hi))
            if m_hi < tgt * (1 - TOL):
                res["matched"][str(wl)][str(j)] = dict(seed=seed, w=None, unmatched=True, m_at_wmax=m_hi)
                continue
            lo, hi, w, m = 0.0, W_MAX, W_MAX, m_hi
            for _ in range(40):
                if abs(m / tgt - 1) <= TOL:
                    break
                w = 0.5 * (lo + hi)
                m = med(seed, w)
                hist.append((w, m))
                lo, hi = (w, hi) if m < tgt else (lo, w)
            ok = abs(m / tgt - 1) <= TOL
            res["matched"][str(wl)][str(j)] = dict(seed=seed, w=w if ok else None, unmatched=not ok, m_cal=m,
                                                   ratio_cal=m / tgt, history=hist)
            log(f"calibration w_L {wl}: random j{j} w {w:.3f} m {m:.4f} target {tgt:.4f}")
    res["seconds"] = time.time() - t0
    f.write_text(json.dumps(res, indent=1))
    log(f"calibration frozen -> {f.name} ({res['seconds']:.0f} s)")
    return res


# ---------------------------------------------------------------- evaluation
def arms_for(group, M):
    """group: ('core', wl) -> learned + eqout j1..8 + eqfeat j1..4; ('extra', j) -> eqfeat j for every kept wl."""
    kind, v = group
    out = []
    if kind == "core":
        wl = v
        out.append((f"learned|w{wl:g}", "learned", wl))
        for j, seed in enumerate(RSEEDS, 1):
            mm = M["matched"][str(wl)][str(j)]
            if not mm["unmatched"]:
                out.append((f"eqout{j}|wL{wl:g}", seed, mm["w"]))
        for j, seed in enumerate(RSEEDS[:4], 1):
            out.append((f"eqfeat{j}|w{wl:g}", seed, wl))
    else:
        j = v
        for wl in v_keep_wl:
            out.append((f"eqfeat{j}|w{wl:g}", RSEEDS[j - 1], wl))
    return out


v_keep_wl = list(WL)


def prep_pair(R, p):
    if p["id"] in R.prep:
        return R.prep[p["id"]]
    sh, bl = N9.load_pair(p["id"])
    blur, focus = N9.pair_regions(sh, bl)
    zt, zb = R.zt(p["id"], sh), R.zt(p["id"], bl)
    f0, snaps0, _ = R.S.continue_(zt, K0, R.ctx.empty, keep=(KF,))
    mf = N9.PairMeter(R.ctx.M, f0, blur, focus)
    eligible = len(mf.tiles) >= N9.common40.MIN_TILES
    d = dict(zt=zt, f0=f0, mf=mf, eligible=eligible, blur=blur, focus=focus, snap0=snaps0[KF])
    if eligible:
        fb, _, _ = R.S.continue_(zb, K0, R.ctx.empty)
        d["tgt"] = mf(fb)
        d["mi"] = N9.PairMeter(R.ctx.M, snaps0[KF], blur, focus)
        d["recon_vs_source"] = N9.PairMeter(R.ctx.M, sh.astype(np.float64), blur, focus)(f0)
        d["fb"] = fb
    R.prep[p["id"]] = d
    return d


def run_arm(R, Rec, p, key, kind, w, sheet):
    k = f"{p['id']}|{key}"
    if Rec.has(k):
        return
    d = prep_pair(R, p)
    fin, snaps, info = R.S.continue_(d["zt"], K0, R.ctx.empty, act=R.act(kind, w), keep=(KF,))
    Rec.add(dict(key=k, pair=p["id"], arm=key, dir="learned" if kind == "learned" else int(kind), w=w, s=S_AMP,
                 final=d["mf"](fin), immediate=d["mi"](snaps[KF]), m_achieved=info["x0_rel"][0],
                 x0_rel_med=float(np.median(info["x0_rel"])), eps_rel_med=float(np.median(info["eps_rel"])),
                 r_target=d["tgt"]["r"]))
    if sheet:
        (OUT / "img").mkdir(exist_ok=True)
        Image.fromarray(fin.astype(np.uint8)).save(OUT / "img" / f"{p['id']}_{key.replace('|', '_')}.jpg", quality=90)


def run_none(R, Rec, p, sheet):
    k = f"{p['id']}|none"
    d = prep_pair(R, p)
    if Rec.has(k):
        return d["eligible"]
    rec = dict(key=k, pair=p["id"], arm="none", eligible=d["eligible"], n_tiles=len(d["mf"].tiles))
    if d["eligible"]:
        rec.update(final=d["mf"](d["f0"]), r_target=d["tgt"]["r"], recon_vs_source=d["recon_vs_source"])
        if sheet:
            (OUT / "img").mkdir(exist_ok=True)
            Image.fromarray(d["f0"].astype(np.uint8)).save(OUT / "img" / f"{p['id']}_none.jpg", quality=90)
            Image.fromarray(d["fb"].astype(np.uint8)).save(OUT / "img" / f"{p['id']}_camedit.jpg", quality=90)
    Rec.add(rec)
    return d["eligible"]


def evaluate(R, L, M, ev):
    Rec = N.Records("b")
    elig = [p for p in ev if run_none(R, Rec, p, True)]      # eligibility is pre-outcome (reconstruction only)
    sheet_ids = {p["id"] for p in elig[:SHEET_N]}
    L.tick()
    log(f"evaluation pairs {len(ev)}, eligible {len(elig)}")
    groups = [("core", wl) for wl in WL] + [("extra", j) for j in (5, 6, 7, 8)]
    # benchmark: the first core group on the first eligible pair (arms only; preparation already timed above)
    p0 = elig[0]
    a0 = arms_for(groups[0], M)
    t0 = time.time()
    for key, kind, w in a0:
        run_arm(R, Rec, p0, key, kind, w, p0["id"] in sheet_ids)
    L.tick()
    per_arm = max(time.time() - t0, 1.0) / max(len(a0), 1) / 3600
    est = lambda gs: per_arm * sum(len(arms_for(g, M)) for g in gs) * len(elig)
    keep, trimmed = list(groups), []
    while est(keep) > L.left("B") and len(keep) > 1:          # extras j8..j5 first, then core 1.4, then core 0.35
        g = keep.pop()
        trimmed.append(f"{g[0]}{g[1]}")
        if g[0] == "core":
            v_keep_wl.remove(g[1])
    log(f"benchmark {per_arm * 3600:.1f} s/arm; estimate {est(keep):.2f} h; left {L.left('B'):.2f} h; trimmed {trimmed}")
    status = "complete"
    for g in keep:
        for p in elig:
            for key, kind, w in arms_for(g, M):
                if L.left("B") <= 0:
                    return dict(status="incomplete", why="budget", trimmed=trimmed, per_arm_s=per_arm * 3600,
                                n_eligible=len(elig), n_eval=len(ev))
                run_arm(R, Rec, p, key, kind, w, p["id"] in sheet_ids)
            L.tick()
        log(f"group {g} done")
    return dict(status=status, trimmed=trimmed, per_arm_s=per_arm * 3600, n_eligible=len(elig), n_eval=len(ev))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    L.stage = "B"
    R = Run()
    cal, ev = split_pairs()
    (OUT / "pairs.json").write_text(json.dumps(dict(calibration=[p["id"] for p in cal],
                                                    evaluation=[p["id"] for p in ev]), indent=1))
    M = calibrate(R, cal)
    L.tick()
    if not (OUT / "stages" / "B.json").exists():
        res = evaluate(R, L, M, ev)
        N.finish("B", **res)
    L.tick()
    (OUT / "DONE").write_text(f"total {L.total():.2f} GPU-h\n")
    log(f"DONE {L.total():.2f} GPU-h")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
