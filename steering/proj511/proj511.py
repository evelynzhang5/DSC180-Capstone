"""Study 11: subject-protected projection of the existing RFM direction (README; plan frozen before any code).
Pilot on t03a-t06a (checks, runtime, decisions D1-D3) -> evaluation on t07a-t14a: per step k of 17-49 a subject-
sensitivity basis U_k (latent-region or decoded-subject Jacobian), arms none / original / per rank r in {8, 32}:
projected, norm-matched original, projected random; c in {1, 2}; full 50-step sampling; frozen readings.
usage (repo root, A5000 pod):  P48_OUT=outputs/pareto48L python steering/proj511/proj511.py
"""
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "steering" / "rfm510"))
import rfm510 as R10   # noqa: E402
import numpy as np     # noqa: E402
import torch           # noqa: E402
from PIL import Image  # noqa: E402

S7, E, N, C, T = R10.S7, R10.E, R10.N, R10.C, R10.T
OUT = REPO / "outputs" / "proj511"
N.OUT = OUT
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(P511=2.0), 2.0, 0.0
STEPS = list(range(17, 50))
STRENGTHS = (1.0, 2.0)
RANKS = (8, 32)
RMAX = 32
R_MIN, R_TOL, MIN_COV = 0.75, 0.5, 5          # usable blur, matching tolerance, matching coverage (of 8)
RHO_SEED = 5111
FD = R10.FD_EPS
D_ACT = 1280 * 8 * 8


def log(msg):
    C.log(f"[proj511] {msg}")


def save(store, res):
    store.write_text(json.dumps(res, indent=1, default=float))


def finite(x, what):
    if not torch.isfinite(x).all():
        raise FloatingPointError(f"non-finite values in {what}")
    return x


def ordered(Q2, JQ2):
    """right singular vectors of J restricted to span(Q2), ordered by singular value, via the small Gram matrix
    (float64 eigh of JQ2 JQ2^T, p x p) instead of an SVD of the tall (out x p) matrix."""
    G = (JQ2.double() @ JQ2.double().T)
    ev, Vec = torch.linalg.eigh(G)
    Vec = Vec[:, torch.argsort(ev, descending=True)].float()
    return Q2 @ Vec


def jt_lat(ctx, hk, z, t, cond, m, W_out):
    """study 10's latent J^T w with unit-norm probes (fp16 backward headroom)."""
    sd = ctx.sd
    outs = []
    for i in range(0, W_out.shape[0], R10.CHUNK_BWD):
        w = W_out[i:i + R10.CHUNK_BWD]
        w = w / (w.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-30)
        b = w.shape[0]
        v0 = torch.zeros(b, D_ACT, device=E.DEV, requires_grad=True)
        hk.v, hk.rows = v0, (0, b)
        try:
            e = sd.eps(z.expand(b, -1, -1, -1), t, cond.expand(b, -1, -1)).float()
        finally:
            hk.v, hk.rows = None, None
        ((e * m * w).sum() * S7.LOSS_SCALE).backward()
        outs.append(v0.grad.detach() / S7.LOSS_SCALE)
    return finite(torch.cat(outs).T, "J_lat^T probes")


def basis_lat(ctx, hk, sc, k, seed):
    sd = ctx.sd
    t, z, cond, m = sd.ts[k], sc["zr"][k], sc["cond"], sc["m64"]
    p = RMAX + 8
    g = torch.Generator().manual_seed(seed)
    Om = torch.randn(p, 4, 64, 64, generator=g).to(E.DEV)
    Q, _ = torch.linalg.qr(jt_lat(ctx, hk, z, t, cond, m, Om))
    JQ = finite(R10.j_apply(ctx, hk, z, t, cond, m, Q), "J_lat q")
    Q2, _ = torch.linalg.qr(jt_lat(ctx, hk, z, t, cond, m, JQ.view(p, 4, 64, 64)))
    JQ2 = finite(R10.j_apply(ctx, hk, z, t, cond, m, Q2), "J_lat q (power)")
    return ordered(Q2, JQ2)[:, :RMAX].contiguous()


# ---------------------------------------------------------------- decoded-subject Jacobian
def x0_hooked(sd, hk, z, k, cond, v):
    t = sd.ts[k]
    a = sd.alpha_at(k)
    b = v.shape[0]
    hk.v, hk.rows = v, (0, b)
    try:
        eh = sd.eps(z.expand(b, -1, -1, -1), t, cond.expand(b, -1, -1)).float()
    finally:
        hk.v, hk.rows = None, None
    return (z.float() - (1 - a) ** 0.5 * eh) / a ** 0.5


def jt_dec(ctx, hk, sc, k, W_out):
    """J_dec^T w for probes w (p, 3, 512, 512): one forward, retained graph, one backward per probe."""
    sd = ctx.sd
    v0 = torch.zeros(1, D_ACT, device=E.DEV, requires_grad=True)
    img = sd.decode32(x0_hooked(sd, hk, sc["zr"][k], k, sc["cond"], v0)) * sc["mpix"]
    outs = []
    for i in range(W_out.shape[0]):
        w = W_out[i] / (W_out[i].norm() + 1e-30)                     # unit probe: span unchanged, no fp16 overflow
        g, = torch.autograd.grad((img[0] * w).sum() * S7.LOSS_SCALE, v0, retain_graph=i < W_out.shape[0] - 1)
        outs.append(g[0] / S7.LOSS_SCALE)
    return finite(torch.stack(outs, 1), "J_dec^T probes")             # (D, p)


@torch.no_grad()
def j_dec(ctx, hk, sc, k, Q, chunk=2):
    """J_dec q for columns q of Q (D, p) by central finite differences; returns (p, 3*512*512)."""
    sd = ctx.sd
    outs = []
    for i in range(0, Q.shape[1], chunk):
        q = Q[:, i:i + chunk].T
        vals = [sd.decode32(x0_hooked(sd, hk, sc["zr"][k], k, sc["cond"], s * FD * q)) * sc["mpix"]
                for s in (1.0, -1.0)]
        outs.append(((vals[0] - vals[1]) / (2 * FD)).flatten(1))
    return torch.cat(outs)


def basis_dec(ctx, hk, sc, k, seed):
    p = RMAX + 8
    g = torch.Generator().manual_seed(seed)
    Om = torch.randn(p, 3, 512, 512, generator=g).to(E.DEV)
    Q, _ = torch.linalg.qr(jt_dec(ctx, hk, sc, k, Om))
    JQ = finite(j_dec(ctx, hk, sc, k, Q), "J_dec q")
    Q2, _ = torch.linalg.qr(jt_dec(ctx, hk, sc, k, JQ.view(p, 3, 512, 512)))
    JQ2 = finite(j_dec(ctx, hk, sc, k, Q2), "J_dec q (power)")
    return ordered(Q2, JQ2)[:, :RMAX].contiguous()


def basis(ctx, hk, sc, k, kind, si):
    seed = 61000 + 100 * si + k
    if kind == "decoded":
        return basis_dec(ctx, hk, sc, k, seed)
    return basis_lat(ctx, hk, sc, k, seed)


# ---------------------------------------------------------------- per-scene directions and immediate ratios
def scene_dirs(ctx, hk, sc, d, rho, kind, si, ratios=True, check=False):
    """per-step directions for every arm, retained norms, immediate decoded ratios vs the original."""
    R10.ref_states(ctx, sc, STEPS)
    dirs = {f"{a}{r}": {} for r in RANKS for a in ("projected-", "norm-matched-", "projected-random-")}
    info = dict(retained={str(r): [] for r in RANKS}, retained_random={str(r): [] for r in RANKS},
                ratio={}, check3_proj=0.0, check3_norm=0.0)
    names = ["original"] + [f"{a}{r}" for r in RANKS for a in ("projected-", "projected-random-")]
    for n in names[1:] + ["norm-matched-8", "norm-matched-32"]:
        info["ratio"][n] = []
    for k in STEPS:
        U = basis(ctx, hk, sc, k, kind, si)
        for r in RANKS:
            Ur = U[:, :r]
            pd = d - Ur @ (Ur.T @ d)
            pr = rho - Ur @ (Ur.T @ rho)
            s = pd.norm() / d.norm()
            dirs[f"projected-{r}"][k] = pd
            dirs[f"norm-matched-{r}"][k] = s * d
            dirs[f"projected-random-{r}"][k] = pr
            info["retained"][str(r)].append(float(s))
            info["retained_random"][str(r)].append(float(pr.norm() / rho.norm()))
            if check:
                info["check3_proj"] = max(info["check3_proj"], float((Ur.T @ pd).abs().max()))
                info["check3_norm"] = max(info["check3_norm"], float(abs((s * d).norm() - pd.norm())))
        if ratios:
            cols = [d] + [dirs[n][k] for n in names[1:]]
            J = j_dec(ctx, hk, sc, k, torch.stack(cols, 1))
            base = float(J[0].norm()) + 1e-30
            for i, n in enumerate(names[1:], 1):
                info["ratio"][n].append(float(J[i].norm()) / base)
            for r in RANKS:
                info["ratio"][f"norm-matched-{r}"].append(info["retained"][str(r)][-1])   # linear: equals s_k
        del U
    sc.pop("zr", None)
    return dirs, info


# ---------------------------------------------------------------- readings
def pair(ra, rb):
    """best matched pair between two arms' outputs {c: eval} in one scene, or None."""
    best = None
    for ca, a in ra.items():
        for cb, b in rb.items():
            if not (a["measurable"] and b["measurable"] and a["r"] >= R_MIN and b["r"] >= R_MIN):
                continue
            dr = abs(a["r"] - b["r"])
            if dr > R_TOL:
                continue
            key = (dr, float(ca) + float(cb))
            if best is None or key < best[0]:
                best = (key, a, b, ca, cb)
    return best


def usable(ra):
    return any(x["measurable"] and x["r"] >= R_MIN for x in ra.values())


def compare(ev, A, B, scenes):
    rows, unmatched = [], []
    for c in scenes:
        p = pair(ev[c][A], ev[c][B])
        if p is None:
            unmatched.append(c)
            continue
        _, a, b, ca, cb = p
        rows.append(dict(case=c, cA=ca, cB=cb, rA=a["r"], rB=b["r"], subjA=a["subject_ok"], subjB=b["subject_ok"],
                         bgA=a["bg_ok"], bgB=b["bg_ok"], d_int_hf=a["int_hf"] - b["int_hf"],
                         d_int_dino=a["int_dino"] - b["int_dino"]))
    aw = sum(r["subjA"] and not r["subjB"] for r in rows)
    bw = sum(r["subjB"] and not r["subjA"] for r in rows)
    med = float(np.median([r["d_int_hf"] for r in rows])) if rows else None
    ok = bool(len(rows) >= MIN_COV and aw - bw >= 2 and med is not None and med >= 0)
    return dict(pairs=rows, unmatched=unmatched, coverage=len(rows), A_only_kept=aw, B_only_kept=bw,
                median_d_int_hf=med, rule_met=ok,
                usable_A=sum(usable(ev[c][A]) for c in scenes), usable_B=sum(usable(ev[c][B]) for c in scenes))


def readings(ev, scenes, d2_passed):
    out = {}
    for r in RANKS:
        A = f"projected-{r}"
        prot = compare(ev, A, f"norm-matched-{r}", scenes)
        spec = compare(ev, A, f"projected-random-{r}", scenes)
        if spec["coverage"] >= MIN_COV:
            spec_res = dict(testable=True, holds=spec["rule_met"])
        else:
            spec_res = dict(testable=False, blur_retention_holds=bool(spec["usable_A"] - spec["usable_B"] >= 3))
        out[str(r)] = dict(protection=prot, specificity=spec, specificity_result=spec_res,
                           secondary_vs_original=compare(ev, A, "original", scenes),
                           protection_works=prot["rule_met"], blur_disappears=bool(prot["usable_A"] <= 2),
                           immediate_ok_final_fails=bool(d2_passed and not prot["rule_met"]),
                           continue_=bool(prot["rule_met"] and spec_res.get("holds", False)))
    return out


def arm_summary(ev, scenes, arm):
    rows = {c: ev[c][arm] for c in scenes}
    return {cs: R10.summ([rows[c][cs] for c in scenes]) for cs in next(iter(rows.values()))}


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    L.stage = "P511"
    store = OUT / "proj511.json"
    res = json.loads(store.read_text()) if store.exists() else {}
    th = json.loads((REPO / "outputs" / "ground56" / "ground56.json").read_text())["thresholds"]
    res["thresholds"] = th
    ctx = N.Ctx()
    sd = ctx.sd
    P = R10.Pm.Pres(E.Asc(sd, ctx.M), ctx.M)
    d = ctx.dirs["mid"].float().to(E.DEV).flatten()
    d = d / d.norm()
    rho = C.seeded_random_direction(d.numel(), RHO_SEED).to(E.DEV)
    hk = R10.PHook(sd, d)
    dev_ids, _, _ = S7.split_train()
    man, elig = S7.train_ids()
    ev_ids = []
    for n in range(7, 40):
        c = f"t{n:02d}a"
        if c in elig and c not in dev_ids and n not in range(32, 37):
            ev_ids.append(c)
        if len(ev_ids) == 8:
            break
    res.update(dev_scenes=dev_ids, eval_scenes=ev_ids, gpu=torch.cuda.get_device_name(0))
    save(store, res)

    def mk(cid):
        sc = R10.pack(ctx, cid)
        sc["mpix"] = sc["al"][None, None]
        return sc

    dev = [mk(c) for c in dev_ids]
    # ---- implementation checks 1, 2, 4 (3 after the first basis)
    if "checks" not in res:
        sc = dev[0]
        t0 = time.time()
        x0 = R10.full_sample(ctx, hk, sc["prompt"], sc["seed"], torch.zeros_like(d), STEPS)
        t_sample = time.time() - t0
        xa = R10.full_sample(ctx, hk, sc["prompt"], sc["seed"], d, STEPS)
        xb = R10.full_sample(ctx, hk, sc["prompt"], sc["seed"], {k: d for k in STEPS}, STEPS)
        mods = list(sd.unet.parameters())[::200] + list(sd.vae32.parameters())[::40]
        pre = [p.detach().float().sum().item() for p in mods]
        R10.ref_states(ctx, sc, [17])
        t1 = time.time()
        try:
            Ud = basis_dec(ctx, hk, sc, 17, 1)                  # also times one decoded-basis step (D1)
            t_dec_step, dec_finite = time.time() - t1, bool(torch.isfinite(Ud).all())
            del Ud
        except torch.cuda.OutOfMemoryError:                     # decoded basis infeasible on this GPU -> D1 latent
            torch.cuda.empty_cache()
            t_dec_step, dec_finite = float("inf"), None
            jt_dec(ctx, hk, sc, 17, torch.randn(1, 3, 512, 512, device=E.DEV))   # one decoded backward for check 4
        post = [p.detach().float().sum().item() for p in mods]
        sc.pop("zr", None)
        frozen = bool(pre == post and not any(p.requires_grad for p in sd.unet.parameters())
                      and not any(p.requires_grad for p in sd.vae32.parameters()))
        ch = dict(c1_zero_vs_ref_max=float(np.abs(x0 - sc["y"]).max()), c2_perstep_vs_const_max=float(np.abs(xa - xb).max()),
                  c4_frozen=frozen, t_sample_s=t_sample, t_decoded_basis_step_s=t_dec_step,
                  decoded_basis_finite=dec_finite)
        ch["passed"] = bool(ch["c1_zero_vs_ref_max"] == 0 and ch["c2_perstep_vs_const_max"] == 0 and frozen)
        res["checks"] = ch
        save(store, res)
        L.tick()
        log(f"checks {json.dumps(ch)}")
        if not ch["passed"]:
            raise SystemExit("implementation checks failed")
    # ---- pilot: latent bases on the development scenes, D2 ratios, timings, decisions
    if "pilot" not in res:
        pil = dict(scenes={})
        for si, sc in enumerate(dev):
            t0 = time.time()
            _, info = scene_dirs(ctx, hk, sc, d, rho, "latent", si, ratios=True, check=(si == 0))
            info["seconds"] = time.time() - t0
            pil["scenes"][sc["cid"]] = info
            L.tick()
            log(f"pilot {sc['cid']}: {info['seconds']:.0f} s; median ratio r8 "
                f"{np.median(info['ratio']['projected-8']):.3f} r32 {np.median(info['ratio']['projected-32']):.3f}; "
                f"retained r8 {np.median(info['retained']['8']):.3f} r32 {np.median(info['retained']['32']):.3f}")
        c3 = pil["scenes"][dev_ids[0]]
        pil["check3_passed"] = bool(c3["check3_proj"] <= 1e-4 and c3["check3_norm"] <= 1e-5)
        t_lat = float(np.mean([s["seconds"] for s in pil["scenes"].values()]))
        t_s = res["checks"]["t_sample_s"] * 1.15                 # hooked samples cost a little more than v = 0
        n_ev = len(ev_ids)
        h_samples = n_ev * 15 * t_s / 3600
        h_dec = (res["checks"]["t_decoded_basis_step_s"] * len(STEPS) * (n_ev + len(dev_ids))) / 3600
        h_lat = n_ev * t_lat / 3600
        left = L.left("P511")
        pil["timing_h"] = dict(latent_per_scene=t_lat / 3600, decoded_eval_plus_dev=h_dec, samples=h_samples, left=left)
        pil["D1_basis"] = "decoded" if h_dec + h_samples <= left else "latent"
        med = {c: float(np.median(s["ratio"]["projected-32"])) for c, s in pil["scenes"].items()}
        pil["D2_median_ratio_r32"] = med
        pil["D2_median_ratio_r8"] = {c: float(np.median(s["ratio"]["projected-8"])) for c, s in pil["scenes"].items()}
        pil["D2_passed"] = bool(sum(v <= 0.5 for v in med.values()) >= 3)
        need = (h_dec + h_samples) if pil["D1_basis"] == "decoded" else (h_lat + h_samples)
        pil["D3_fits"] = bool(need <= left)
        res["pilot"] = pil
        save(store, res)
        log(f"pilot decisions: D1 {pil['D1_basis']} (decoded {h_dec:.2f} h + samples {h_samples:.2f} h vs left "
            f"{left:.2f}); D2 {pil['D2_passed']} {json.dumps(med)}; D3 fits {pil['D3_fits']} (need {need:.2f} h); "
            f"check3 {pil['check3_passed']}")
        if not pil["check3_passed"]:
            raise SystemExit("check 3 failed")
    pil = res["pilot"]
    if pil["D1_basis"] == "decoded":
        # the decoded basis replaces the latent one for D2 as well (README D1/D2)
        if "D2_decoded" not in pil:
            med = {}
            for si, sc in enumerate(dev):
                _, info = scene_dirs(ctx, hk, sc, d, rho, "decoded", si, ratios=True)
                med[sc["cid"]] = float(np.median(info["ratio"]["projected-32"]))
                L.tick()
            pil["D2_decoded"] = med
            pil["D2_passed"] = bool(sum(v <= 0.5 for v in med.values()) >= 3)
            save(store, res)
    if not pil["D2_passed"]:
        res["stopped"] = "D2 failed: the projection does not protect the decoded subject locally"
        save(store, res)
        log("stop: D2 failed")
        return
    if not pil["D3_fits"]:
        res["stopped"] = "D3: the full evaluation does not fit the remaining cap"
        save(store, res)
        log("stop: D3")
        return
    # ---- evaluation
    kind = pil["D1_basis"]
    res["label"] = "decoded-subject projection" if kind == "decoded" else "latent-region projection"
    ev = res.setdefault("eval", {})
    info_all = res.setdefault("eval_info", {})
    for si, cid in enumerate(ev_ids):
        if cid in ev and ev[cid].get("_done"):
            continue
        if L.left("P511") <= 0:
            res["eval_incomplete"] = True
            break
        sc = mk(cid)
        dirs, info = scene_dirs(ctx, hk, sc, d, rho, kind, 10 + si, ratios=True)
        info_all[cid] = info
        od = OUT / "img" / cid
        od.mkdir(parents=True, exist_ok=True)
        rec = {}
        xn = R10.full_sample(ctx, hk, sc["prompt"], sc["seed"], None, [])
        rec["none"] = {"0": R10.evaluate(P, th, sc, xn)}
        arms = {"original": d, **dirs}
        for name, v in arms.items():
            rec[name] = {}
            for cs in STRENGTHS:
                x = R10.full_sample(ctx, hk, sc["prompt"], sc["seed"], v, STEPS, None, cs)
                Image.fromarray(x.astype(np.uint8)).save(od / f"{name}_c{cs:g}.jpg", quality=90)
                rec[name][f"{cs:g}"] = R10.evaluate(P, th, sc, x)
        rec["_done"] = True
        ev[cid] = rec
        save(store, res)
        L.tick()
        log(f"eval {cid}: " + json.dumps({n: [(round(x['r'], 2) if x['r'] == x['r'] else None, x['subject_ok'],
                                               x['bg_ok']) for x in rec[n].values()]
                                          for n in rec if n != "_done"}))
    done = [c for c in ev_ids if ev.get(c, {}).get("_done")]
    res["eval_done_scenes"] = done
    if len(done) == len(ev_ids):
        evc = {c: {k: v for k, v in ev[c].items() if k != "_done"} for c in done}
        res["summary"] = {a: arm_summary(evc, done, a) for a in evc[done[0]]}
        res["readings"] = readings(evc, done, pil["D2_passed"])
        log("readings " + json.dumps({r: dict(protection=x["protection_works"],
                                              specificity=x["specificity_result"], blur_disappears=x["blur_disappears"],
                                              coverage_prot=x["protection"]["coverage"],
                                              coverage_spec=x["specificity"]["coverage"], continue_=x["continue_"])
                                      for r, x in res["readings"].items()}))
    save(store, res)
    L.tick()
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
