"""Study 8: objective audit and grounding audit (README; frozen before any output). No training.
Reuses study 7 (VHook, continuation, loss_of, scene loading, scoring) and study 6 / target51 (guided sampling).
usage (repo root, A5000 pod):  P48_OUT=outputs/pareto48L python steering/audit58/audit58.py
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("UPDATE", "tfg")
os.environ.setdefault("G55_STORE", "gpu")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "steering" / "steer57"))
import steer57 as S7   # noqa: E402
import numpy as np     # noqa: E402
import torch           # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402

G6, G5, T, Pm, E, N, C, Mx, O = S7.G6, S7.G5, S7.T, S7.Pm, S7.E, S7.N, S7.C, S7.Mx, S7.O
OUT = REPO / "outputs" / "audit58"
N.OUT = OUT
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(OBJ=0.4, GRD=0.6), 1.0, 0.0
ST57, G56 = REPO / "outputs" / "steer57", REPO / "outputs" / "ground56"
EPS_STEPS = (0.1, 0.3)                    # step sizes along / against the unit gradient (||v0|| = 1)
ETA = 0.018                               # study 6's selected grounded-guidance strength
KS = (34, 39, 44)                         # grounding-audit states (start, middle, end of the guidance window)


def log(msg):
    C.log(f"[audit58] {msg}")


def save(store, res):
    store.write_text(json.dumps(res, indent=1, default=float))


def t01(img):
    return (torch.from_numpy(np.asarray(img, np.float64)).permute(2, 0, 1).float().to(E.DEV) / 255)[None]


def losses(x01, sc):
    """study 7's training loss and its parts, on an image in [0,1]."""
    al = sc["al"][None, None]
    lb = (((x01 - sc["t_bg"]) ** 2) * (1 - al)).sum() / ((1 - al).sum() * 3)
    ls = (((x01 - sc["ref01"]) ** 2) * al).sum() / (al.sum() * 3 + 1e-8)
    lw = ((x01 - sc["t_whole"]) ** 2).mean()
    return dict(L_bg_part=float(lb), L_subj_part=float(ls), L_bgtask=float(lb + ls), L_whole=float(lw))


def score_all(P, th, sc, x):
    s = S7.score(P, th, sc, x)
    s.update(losses(t01(x), sc))
    return s


# ---------------------------------------------------------------- objective audit
def objective(ctx, hk, P, th, A, res, store, L):
    rec = res.setdefault("objective", {})
    tiny, _, _ = S7.split_train()
    scenes = {c: S7.load_train_scene(ctx, c) for c in tiny}
    d0 = ctx.dirs["mid"].float().to(E.DEV)
    vs = {"v0": d0, "v_bg113": torch.load(ST57 / "q2_bg" / "v_0113.pt").to(E.DEV),
          "v_whole113": torch.load(ST57 / "q2_whole" / "v_0113.pt").to(E.DEV)}
    man, ids = S7.train_ids()
    # part 1: known outputs scored with the training loss
    p1 = rec.setdefault("p1", {})
    for i, (cid, sc) in enumerate(scenes.items()):
        if cid in p1:
            continue
        y = sc["y"]
        yt = torch.from_numpy(y).permute(2, 0, 1).float().to(E.DEV)
        tb = sc["t_bg"][0].permute(1, 2, 0).cpu().numpy() * 255
        tw = sc["t_whole"][0].permute(1, 2, 0).cpu().numpy() * 255
        part = O.q8(E.comp(sc["al"], yt, O.disk_sub(yt, 1.5))).permute(1, 2, 0).cpu().numpy()
        other = cid[:-1] + ("b" if cid.endswith("a") else "a")
        yo = np.asarray(Image.open(G56 / "val" / f"{other}.png").convert("RGB")).astype(np.float64)
        s = sc["R"]["subject"].astype(bool)
        swap = y.copy()
        swap[s] = yo[s]
        donor = np.asarray(Image.open(G56 / "val" / f"{ids[(ids.index(cid) + 7) % len(ids)]}.png").convert("RGB")).astype(np.float64)
        bg = sc["R"]["background"].astype(bool) & ~binary_dilation(s, iterations=8)
        tiles = y.copy()
        cand = [(a, b) for a in range(0, 448, 32) for b in range(0, 448, 32) if bg[a:a + 64, b:b + 64].all()][::3][:4]
        for a, b in cand:
            tiles[a:a + 64, b:b + 64] = donor[a:a + 64, b:b + 64]
        outs = {"reference": y, "target_bg_3px": tb, "target_whole_3px": tw, "partial_bg_1.5px": part,
                "vae_reference": Pm.vae_rt(A, y), "vae_target_bg": Pm.vae_rt(A, tb),
                "damaged_subject_swap": swap, "damaged_bg_tiles": tiles}
        for name, v in vs.items():
            outs[f"gen_{name}"] = S7.sample(ctx, hk, sc["prompt"], sc["seed"], v)
        p1[cid] = {k: score_all(P, th, sc, x) for k, x in outs.items()}
        save(store, res)
        L.tick()
    # part 2: background vs subject loss gradients at v0
    p2 = rec.setdefault("p2", {})
    for cid, sc in scenes.items():
        if cid in p2:
            continue
        v = d0.clone().requires_grad_(True)
        x01 = S7.continuation(ctx, hk, sc, v, None)
        al = sc["al"][None, None]
        lb = (((x01 - sc["t_bg"]) ** 2) * (1 - al)).sum() / ((1 - al).sum() * 3)
        ls = (((x01 - sc["ref01"]) ** 2) * al).sum() / (al.sum() * 3 + 1e-8)
        lw = ((x01 - sc["t_whole"]) ** 2).mean()
        gb, = torch.autograd.grad(lb * S7.LOSS_SCALE, v, retain_graph=True)
        gs, = torch.autograd.grad(ls * S7.LOSS_SCALE, v, retain_graph=True)
        gw, = torch.autograd.grad(lw * S7.LOSS_SCALE, v)
        gb, gs, gw = gb / S7.LOSS_SCALE, gs / S7.LOSS_SCALE, gw / S7.LOSS_SCALE
        gt = gb + gs + 2 * S7.LAM * d0
        cos = lambda a, b: float((a * b).sum() / (a.norm() * b.norm() + 1e-20))
        p2[cid] = dict(L_bg_part=float(lb), L_subj_part=float(ls), L_whole=float(lw),
                       g_bg=float(gb.norm()), g_subj=float(gs.norm()), g_whole=float(gw.norm()),
                       g_pen=float((2 * S7.LAM * d0).norm()), g_total=float(gt.norm()),
                       ratio_subj_over_bg=float(gs.norm() / (gb.norm() + 1e-20)),
                       cos_bg_subj=cos(gb, gs), cos_total_bg=cos(gt, gb), cos_total_subj=cos(gt, gs),
                       cos_bgtask_wholetask=cos(gb + gs, gw), finite=bool(torch.isfinite(gt).all()))
        torch.save(dict(gb=gb.cpu(), gs=gs.cpu(), gw=gw.cpu()), OUT / f"grad_{cid}.pt")
        save(store, res)
        L.tick()
    # part 3: one step along / against the gradient, then full sampling (per-scene and mean gradient)
    p3 = rec.setdefault("p3", {})
    G = {c: torch.load(OUT / f"grad_{c}.pt") for c in scenes}
    gtot = {c: (G[c]["gb"] + G[c]["gs"]).to(E.DEV) + 2 * S7.LAM * d0 for c in scenes}
    gmean = sum(g / g.norm() for g in gtot.values())
    for cid, sc in scenes.items():
        if cid in p3:
            continue
        rows = {}
        for gname, g in (("own", gtot[cid]), ("mean", gmean)):
            gh = g / g.norm()
            for e in EPS_STEPS:
                for sign, lab in ((-1, "descent"), (1, "ascent")):
                    v = d0 + sign * e * gh
                    with torch.no_grad():
                        xc = S7.continuation(ctx, hk, sc, v, None)
                    full = S7.sample(ctx, hk, sc["prompt"], sc["seed"], v)
                    s = score_all(P, th, sc, full)
                    s["L_bgtask_continuation"] = losses(xc, sc)["L_bgtask"]
                    rows[f"{gname}|{lab}|{e:g}"] = s
        with torch.no_grad():
            xc0 = S7.continuation(ctx, hk, sc, d0, None)
        rows["start"] = dict(score_all(P, th, sc, S7.sample(ctx, hk, sc["prompt"], sc["seed"], d0)),
                             L_bgtask_continuation=losses(xc0, sc)["L_bgtask"])
        p3[cid] = rows
        save(store, res)
        L.tick()
    # part 4: training continuation vs full sampling, same v
    p4 = rec.setdefault("p4", {})
    for cid, sc in scenes.items():
        if cid in p4:
            continue
        rows = {}
        for name, v in vs.items():
            with torch.no_grad():
                xc = S7.continuation(ctx, hk, sc, v, None)
            cu8 = (xc[0].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255)
            full = S7.sample(ctx, hk, sc["prompt"], sc["seed"], v)
            rows[name] = dict(max_abs=float(np.abs(cu8 - full).max()), mean_abs=float(np.abs(cu8 - full).mean()),
                              L_cont=losses(xc, sc)["L_bgtask"], L_full=losses(t01(full), sc)["L_bgtask"],
                              r_cont=S7.score(P, th, sc, cu8)["r"], r_full=S7.score(P, th, sc, full)["r"])
        p4[cid] = rows
        save(store, res)
        L.tick()


# ---------------------------------------------------------------- grounding audit
@torch.no_grad()
def guided_from(sd, A, ctl, man, tgt01, eta, k_start=0, z_start=None, ground=(), capture=()):
    """target51.sample's arithmetic from step k_start (state z_start), grounding (reference Q/K in ctl.store) on the
    steps in `ground`; returns the final image and the states z_k captured before step k."""
    uncond, cond = sd.embed([""]), sd.embed([man["prompt"]])
    z = sd.init_latent(man["seed"]) if z_start is None else z_start.clone()
    caps = {}
    ctl.mode, ctl.window = ("ground", set(ground)) if ground else (None, set())
    try:
        for k in range(k_start, 50):
            t = sd.ts[k]
            if k in capture:
                caps[k] = z.clone()
            out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
            eu, ec = out[:1].float(), out[1:2].float()
            e = eu + C.CFG * (ec - eu)
            a = sd.alpha_at(k)
            zf = z.float()
            x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
            x0_orig = x0
            if eta > 0 and k in T.WINDOW:
                lr = eta * float(x0.norm())
                for _ in range(T.ITERS):
                    with torch.enable_grad():
                        xx = x0.detach().requires_grad_(True)
                        loss = ((A.dec01(xx) - tgt01) ** 2).mean()
                        g, = torch.autograd.grad(loss, xx)
                    x0 = x0 - lr * g / (g.norm() + 1e-20)
            z = T.step(sd, k, t, zf, e, x0_orig, x0, T.UPDATE).to(sd.dt)
    finally:
        ctl.mode, ctl.window = None, set()
    return sd.to_uint8(z).astype(np.float64), caps


@torch.no_grad()
def x0_at(sd, A, ctl, man, z, k, mode):
    """CFG x0 prediction at state z, step k, with normal attention / self-grounding / reference grounding."""
    uncond, cond = sd.embed([""]), sd.embed([man["prompt"]])
    t = sd.ts[k]
    ref_store = ctl.store
    try:
        if mode == "self":
            ctl.store = {}
            ctl.mode, ctl.window = "record", set()
            sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
        if mode in ("self", "reference"):
            ctl.mode, ctl.window = "ground", {k}
        else:
            ctl.mode, ctl.window = None, set()
        out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
    finally:
        ctl.store = ref_store
        ctl.mode, ctl.window = None, set()
    eu, ec = out[:1].float(), out[1:2].float()
    e = eu + C.CFG * (ec - eu)
    a = sd.alpha_at(k)
    x0 = (z.float() - (1 - a) ** 0.5 * e) / a ** 0.5
    return A.u8(A.dec01(x0)).astype(np.float64)


def grounding(ctx, P, th, A, res, store, L):
    sd, ctl = ctx.sd, S7.G5_CTL[0]
    rec = res.setdefault("grounding", dict(scenes={}))
    cases = [(s, c) for s in ("select", "test") for c in E.scenes(s)[0]]
    for split, cid in cases:
        if cid in rec["scenes"]:
            continue
        if L.left("GRD") <= 0:
            rec["incomplete"] = True
            break
        sc = S7.dev_scene(ctx, split, cid)
        man = json.loads((E.D / split / "manifest.json").read_text())["scenes"][cid]
        ref = G5.gen(ctx, ctl, man["prompt"], man["seed"], mode="record")
        _, tgt01 = G6.target(ref, sc["al"])
        a0, caps = guided_from(sd, A, ctl, man, tgt01, ETA, capture=KS)
        r = dict(A0=S7.score(P, th, sc, a0), k={})
        for k in KS:
            z = caps[k]
            xa = x0_at(sd, A, ctl, man, z, k, "normal")
            xb = x0_at(sd, A, ctl, man, z, k, "self")
            xc = x0_at(sd, A, ctl, man, z, k, "reference")
            imm = dict(self_vs_normal_mean=float(np.abs(xb - xa).mean()), self_vs_normal_max=float(np.abs(xb - xa).max()),
                       ref_vs_normal=P.score(xa, xc, sc["R"], sc["al"]), self_vs_normal=P.score(xa, xb, sc["R"], sc["al"]))
            fi, _ = guided_from(sd, A, ctl, man, tgt01, ETA, k, z)
            fii, _ = guided_from(sd, A, ctl, man, tgt01, ETA, k, z, ground={k})
            fiii, _ = guided_from(sd, A, ctl, man, tgt01, ETA, k, z, ground=set(range(k, 50)))
            acc = {n: S7.score(P, th, sc, x) for n, x in (("none", fi), ("single_step", fii), ("from_k_on", fiii))}
            acc["none_vs_A0_mean"] = float(np.abs(fi - a0).mean())                  # guided-sampling noise floor
            r["k"][str(k)] = dict(immediate=imm, final=acc)
            od = OUT / "grd" / cid
            od.mkdir(parents=True, exist_ok=True)
            for n, x in (("x0_normal", xa), ("x0_ref", xc), ("final_single", fii), ("final_from_k", fiii)):
                Image.fromarray(x.astype(np.uint8)).save(od / f"k{k}_{n}.jpg", quality=90)
        ctl.store = {}
        rec["scenes"][cid] = r
        save(store, res)
        L.tick()
        log(f"grounding {cid}: " + json.dumps({k: [round(v["final"][n]["int_hf"], 3) for n in ("none", "single_step", "from_k_on")]
                                                 for k, v in r["k"].items()}))


# ---------------------------------------------------------------- checks
def checks(ctx, hk, A, res):
    sd, ctl = ctx.sd, S7.G5_CTL[0]
    man, _ = S7.train_ids()
    m = man["t01a"]
    ref = G5.gen(ctx, ctl, m["prompt"], m["seed"], mode="record")
    R = Mx.load_regions(G56 / "val" / "t01a_regions.npz")
    al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
    _, tgt01 = G6.target(ref, al)
    x0e, _ = guided_from(sd, A, ctl, m, tgt01, 0.0)
    a, _ = guided_from(sd, A, ctl, m, tgt01, ETA)
    b = np.asarray(T.sample(sd, A, m["prompt"], m["seed"], tgt01, ETA)[0]).astype(np.float64)
    b2 = np.asarray(T.sample(sd, A, m["prompt"], m["seed"], tgt01, ETA)[0]).astype(np.float64)   # amendment 1
    ctl.mode, ctl.window = "ground", set(range(50))
    try:
        bg_ = np.asarray(T.sample(sd, A, m["prompt"], m["seed"], tgt01, ETA)[0]).astype(np.float64)
    finally:
        ctl.mode, ctl.window = None, set()
    ag, _ = guided_from(sd, A, ctl, m, tgt01, ETA, ground=set(range(50)))
    out = dict(c1_eta0_vs_ref_max=float(np.abs(x0e - ref).max()),
               c2_guided_vs_target51_mean=float(np.abs(a - b).mean()), c2_max=float(np.abs(a - b).max()),
               c2_target51_noise_mean=float(np.abs(b - b2).mean()), c2_target51_noise_max=float(np.abs(b - b2).max()),
               c3_grounded_vs_target51_mean=float(np.abs(ag - bg_).mean()), c3_max=float(np.abs(ag - bg_).max()))
    c2_ok = (out["c2_guided_vs_target51_mean"] <= 0.5 or
             out["c2_guided_vs_target51_mean"] <= 1.5 * out["c2_target51_noise_mean"])          # amendment 1
    out["passed"] = bool(out["c1_eta0_vs_ref_max"] == 0 and c2_ok
                         and out["c3_grounded_vs_target51_mean"] <= 0.5)
    ctl.store = {}
    res["checks"] = out
    return out["passed"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    store = OUT / "audit58.json"
    res = json.loads(store.read_text()) if store.exists() else {}
    th = json.loads((G56 / "ground56.json").read_text())["thresholds"]
    res["thresholds"] = th
    ctx = N.Ctx()
    sd = ctx.sd
    A = E.Asc(sd, ctx.M)
    P = Pm.Pres(A, ctx.M)
    S7.G5_CTL[0] = G5.install(sd)
    hk = S7.VHook(sd, ctx.dirs["mid"].float().to(E.DEV))
    res["gpu"] = torch.cuda.get_device_name(0)
    L.stage = "OBJ"
    if "checks" not in res:
        ok = checks(ctx, hk, A, res)
        save(store, res)
        log(f"checks {json.dumps(res['checks'])}")
        if not ok:
            raise SystemExit("implementation checks failed")
    t0 = time.time()
    try:
        objective(ctx, hk, P, th, A, res, store, L)
    except Exception as ex:
        traceback.print_exc()
        res.setdefault("stopped", []).append(f"objective crashed: {type(ex).__name__}: {ex}")
    res.setdefault("timing", {})["objective"] = time.time() - t0
    save(store, res)
    L.tick()
    log("objective audit finished")
    L.stage = "GRD"
    t0 = time.time()
    try:
        grounding(ctx, P, th, A, res, store, L)
    except Exception as ex:
        traceback.print_exc()
        res.setdefault("stopped", []).append(f"grounding crashed: {type(ex).__name__}: {ex}")
    res["timing"]["grounding"] = time.time() - t0
    res["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    save(store, res)
    L.tick()
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
