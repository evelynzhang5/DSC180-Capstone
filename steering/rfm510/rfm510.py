"""Study 10: output-constrained RFM steering on selective background blur (README; plan frozen before any code).
A: preservation validation; B: free per-scene edit upper bound (gate); C1: RFM refit keeping 8 eigenvectors;
C3: scene-specific RFM-subspace coefficients vs random subspace; C2: Jacobian subject-protected direction
(order C3 before C2: amendment 1). Full 50-step sampling for every judgement.
usage (repo root, A5000 pod):  P48_OUT=outputs/pareto48L python steering/rfm510/rfm510.py
"""
import json
import os
import sys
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
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

G6, T, Pm, E, N, C, Mx, O = S7.G6, S7.T, S7.Pm, S7.E, S7.N, S7.C, S7.Mx, S7.O
OUT = REPO / "outputs" / "rfm510"
N.OUT = OUT
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(R510=3.0), 3.0, 0.0
S = C.S_BASE                              # x0-level strength 4
W = C.W_HOOK                              # 0.7
N_ITER = 40
ALPHA0, ALPHA_MAX, HALVINGS, ARMIJO = 0.01, 0.1, 10, 1e-4
SCHED = {"17-49": list(range(17, 50)), "34-49": list(range(34, 50))}
EVAL_AT = (0, 20, 40)
DD_ALPHAS = (0.03, 0.01, 0.003, 0.001)
A_RADII = (1.0, 2.0, 3.0, 4.0, 5.0)
C2_STRENGTHS = (1.0, 2.0, 4.0)            # hook multiplier c: w = 0.7 c in {0.7, 1.4, 2.8}
C2_RANKS = (8, 32)
N_EIG = 8
FD_EPS = 0.03                             # finite-difference step for J q (units of ||d0|| = 1)
CHUNK = 8                                 # batch size for finite-difference forwards
CHUNK_BWD = 4                             # batch size for probe backwards


def log(msg):
    C.log(f"[rfm510] {msg}")


def save(store, res):
    store.write_text(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------- hook and sampler
class PHook:
    """VHook's arithmetic h <- h + W*c*||h||*v[*mask]/(||d0||+1e-8) on rows [lo, hi), with v of shape (B, D) for B
    rows (B = 1 reproduces VHook). Differentiable, no in-place writes."""

    def __init__(self, sd, d0):
        self.v, self.mask, self.c, self.rows = None, None, 1.0, None
        self.den = d0.reshape(1, -1).norm() + 1e-8
        self.handle = C.resolve(sd.unet, C.LAYERS["mid"]).register_forward_hook(self.fn)

    def fn(self, mod, inp, out):
        if self.v is None or self.rows is None:
            return out
        lo, hi = self.rows
        h = out[lo:hi].float()
        norm = h.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        d = self.v.reshape(-1, *h.shape[1:])
        if self.mask is not None:
            d = d * self.mask
        g = (h + W * self.c * norm * d / self.den).to(out.dtype)
        return torch.cat([out[:lo], g, out[hi:]], 0)


def vk(v, k):
    return v[k] if isinstance(v, dict) else v


def step_sb(sd, hk, k, z, uncond, cond, v, steps, mask=None, c=1.0):
    """study 9's step: same-batch unhooked conditional call, so v = 0 adds nothing. v may be a per-step dict."""
    t = sd.ts[k]
    out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
    eu, ec = out[:1].float(), out[1:2].float()
    e = eu + C.CFG * (ec - eu)
    a = sd.alpha_at(k)
    zf = z.float()
    x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
    if v is not None and k in steps:
        hk.v, hk.mask, hk.c, hk.rows = vk(v, k), mask, c, (0, 1)
        try:
            eh = sd.eps(z, t, cond).float()
        finally:
            hk.v, hk.rows, hk.mask, hk.c = None, None, None, 1.0
        e1 = sd.eps(z, t, cond).float()
        x0 = x0 + S * ((zf - (1 - a) ** 0.5 * eh) / a ** 0.5 - (zf - (1 - a) ** 0.5 * e1) / a ** 0.5)
    e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
    return sd.sched.step(e, t, zf).prev_sample.to(sd.dt)


def run(ctx, hk, sc, v, steps, grad):
    sd = ctx.sd
    k0 = min(steps)
    z = sc["z"][k0]
    for k in range(k0, 50):
        if grad:
            z = checkpoint(lambda zz, kk=k: step_sb(sd, hk, kk, zz, sc["uncond"], sc["cond"], v, steps), z,
                           use_reentrant=False)
        else:
            z = step_sb(sd, hk, k, z, sc["uncond"], sc["cond"], v, steps)
    return (sd.decode32(z).clamp(-1, 1) + 1) / 2


@torch.no_grad()
def full_sample(ctx, hk, prompt, seed, v, steps, mask=None, c=1.0):
    sd = ctx.sd
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    for k in range(50):
        z = step_sb(sd, hk, k, z, uncond, cond, v, set(steps), mask, c)
    return sd.to_uint8(z).astype(np.float64)


# ---------------------------------------------------------------- scenes and scoring
def pack(ctx, cid):
    sc = S7.load_train_scene(ctx, cid, need_z=False)
    sc["cid"] = cid
    sc["z"], sc["uncond"], sc["cond"] = {}, ctx.sd.embed([""]), ctx.sd.embed([sc["prompt"]])
    m = F.avg_pool2d(sc["al"][None, None], 8)                    # feathered subject mask on the 64x64 latent grid
    sc["m64"] = m
    return sc


@torch.no_grad()
def add_states(ctx, sc):
    sd = ctx.sd
    z = sd.init_latent(sc["seed"])
    for k in range(50):
        if k in (17, 34):
            sc["z"][k] = z.clone()
        z = step_sb(sd, None, k, z, sc["uncond"], sc["cond"], None, set())


def u8(t01):
    return (t01[0].permute(1, 2, 0).cpu().numpy() * 255).round()


def evaluate(P, th, sc, x):
    s = S7.score(P, th, sc, x)
    keep = ("r", "measurable", "on_target", "subject_ok", "bg_ok", "success", "int_dino", "int_hf", "int_ssim",
            "bg_struct", "mean_abs_vs_ref")
    out = {k: s[k] for k in keep if k in s}
    out["preserved"] = bool(s["subject_ok"] and s["bg_ok"])
    return out


def summ(rows):
    rm = [r["r"] for r in rows if r["measurable"]]
    on = [r for r in rows if r["measurable"] and abs(r["r"] - T.T_BLUR) <= T.TOL]
    return dict(n=len(rows), coverage=sum(r["measurable"] for r in rows), median_r=float(np.median(rm)) if rm else None,
                subject_ok=sum(r["subject_ok"] for r in rows), bg_ok=sum(r["bg_ok"] for r in rows),
                preserved=sum(r["preserved"] for r in rows), on_target=sum(r["on_target"] for r in rows),
                success=sum(r["success"] for r in rows), on_target_preserved=sum(r["preserved"] for r in on))


def eval_set(ctx, hk, P, th, scenes, v, steps, od=None, tag="", mask_of=None, c=1.0):
    rows = []
    for sc in scenes:
        vv = v(sc) if callable(v) else v
        x = full_sample(ctx, hk, sc["prompt"], sc["seed"], vv, steps, mask_of(sc) if mask_of else None, c)
        if od is not None:
            Image.fromarray(x.astype(np.uint8)).save(od / f"{sc['cid']}_{tag}.jpg", quality=90)
        rows.append(dict(case=sc["cid"], **evaluate(P, th, sc, x)))
    return dict(summary=summ(rows), per_scene=rows)


# ---------------------------------------------------------------- loss and optimiser (study 9, target t_bg)
def mse(x01, sc):
    return ((x01 - sc["t_bg"]) ** 2).mean()


def loss_grad(ctx, hk, sc, v, steps):
    v = v.detach().clone().requires_grad_(True)
    lo = mse(run(ctx, hk, sc, v, set(steps), True), sc)
    (lo * S7.LOSS_SCALE).backward()
    return float(lo), v.grad.detach() / S7.LOSS_SCALE


@torch.no_grad()
def loss(ctx, hk, sc, v, steps):
    return float(mse(run(ctx, hk, sc, v, set(steps), False), sc))


def optimise(ctx, hk, P, th, sc, tag, sched, res, sect, store, L, basis=None, p0=None):
    """basis None: free edit v (81,920) from p0 = d0.  basis V (D x 8): v = V a, a from p0 (8,), g_a = V^T g_v."""
    rec = res[sect].setdefault(tag, dict(schedule=sched, scene=sc["cid"], iters=[], evals={}))
    if rec.get("done"):
        return rec
    steps = SCHED[sched]
    to_v = (lambda p: p) if basis is None else (lambda p: basis @ p)
    to_g = (lambda g: g) if basis is None else (lambda g: basis.T @ g)
    p = p0.clone()
    od = OUT / "img" / sect / tag.replace("|", "_")
    od.mkdir(parents=True, exist_ok=True)

    def lg(p):
        Lc, g = loss_grad(ctx, hk, sc, to_v(p), steps)
        return Lc, to_g(g.flatten())

    def lo(p):
        return loss(ctx, hk, sc, to_v(p), steps)

    Lc, g = lg(p)
    rec["L_start"], rec["L_ref"] = Lc, float(((sc["ref01"] - sc["t_bg"]) ** 2).mean())
    gn = float(g.norm())
    rec["grad_norm_start"], rec["grad_finite"] = gn, bool(torch.isfinite(g).all())
    gh = g / (g.norm() + 1e-30)
    rec["directional_derivative"] = [dict(alpha=a, slope=(lo(p - a * gh) - Lc) / a, predicted=-gn) for a in DD_ALPHAS]
    rec["evals"]["0"] = eval_set(ctx, hk, P, th, [sc], to_v(p), steps, od, "it00")
    save(store, res)
    alpha, accepted = ALPHA0, 0
    for it in range(1, N_ITER + 1):
        if L.left("R510") <= 0:
            rec["stopped"] = f"budget at iteration {it}"
            break
        if it > 1:
            Lc, g = lg(p)
            gh = g / (g.norm() + 1e-30)
        a = min(2 * alpha, ALPHA_MAX) if it > 1 else ALPHA0
        ok = False
        for j in range(HALVINGS + 1):
            Ln = lo(p - a * gh)
            if Ln <= Lc - ARMIJO * a * float(g.norm()):
                ok = True
                break
            a /= 2
        rec["iters"].append(dict(it=it, L=Lc, grad_norm=float(g.norm()), alpha=a if ok else None,
                                 L_new=Ln if ok else None, accepted=ok, halvings=j, p_norm=float(p.norm())))
        if not ok:
            rec["stopped"] = f"no descent found at iteration {it} after {HALVINGS} halvings"
            break
        p = p - a * gh
        alpha, accepted = a, accepted + 1
        if it in EVAL_AT:
            rec["evals"][str(it)] = eval_set(ctx, hk, P, th, [sc], to_v(p), steps, od, f"it{it:02d}")
        save(store, res)
        L.tick()
    rec["accepted"] = accepted
    rec["L_final"] = lo(p)
    rec["final"] = eval_set(ctx, hk, P, th, [sc], to_v(p), steps, od, "final")
    rec["final_success"] = bool(rec["final"]["per_scene"][0]["success"])
    torch.save(p.cpu(), od / "p_final.pt")
    rec["done"] = True
    save(store, res)
    L.tick()
    log(f"{sect} {tag}: L {rec['L_start']:.5f} -> {rec['L_final']:.5f} (ref {rec['L_ref']:.5f}), accepted "
        f"{accepted}, final {json.dumps(rec['final']['per_scene'][0], default=float)}")
    return rec


# ---------------------------------------------------------------- part A
def part_a(ctx, hk, P, th, dev, res, store, L):
    if res.get("A", {}).get("done"):
        return res["A"]
    rows = {"reference": [], "whole_3px": [], "different_seed": [], **{f"bg_{r:g}px": [] for r in A_RADII}}
    for sc in dev:
        yt = torch.from_numpy(sc["y"]).permute(2, 0, 1).float().to(E.DEV)
        rows["reference"].append(dict(case=sc["cid"], **evaluate(P, th, sc, sc["y"])))
        for r in A_RADII:
            x = O.q8(E.comp(sc["al"], yt, O.disk_sub(yt, r))).permute(1, 2, 0).cpu().numpy().astype(np.float64)
            rows[f"bg_{r:g}px"].append(dict(case=sc["cid"], **evaluate(P, th, sc, x)))
        xw = O.q8(O.disk_sub(yt, 3.0)).permute(1, 2, 0).cpu().numpy().astype(np.float64)
        rows["whole_3px"].append(dict(case=sc["cid"], **evaluate(P, th, sc, xw)))
        xs = full_sample(ctx, hk, sc["prompt"], sc["seed"] + 1000, None, [])
        rows["different_seed"].append(dict(case=sc["cid"], **evaluate(P, th, sc, xs)))
    n = len(dev)
    summ_ = {k: summ(v) for k, v in rows.items()}
    med = [summ_[f"bg_{r:g}px"]["median_r"] for r in A_RADII]
    crit = dict(
        reference_preserved=summ_["reference"]["preserved"] == n,
        bg_preserved=sum(summ_[f"bg_{r:g}px"]["preserved"] for r in A_RADII) >= int(round(0.9 * n * len(A_RADII))),
        whole_fails_subject=n - summ_["whole_3px"]["subject_ok"] >= n - 2,
        seed_not_preserved=n - summ_["different_seed"]["preserved"] >= n - 1,
        bg_r_monotone=all(m is not None for m in med) and all(b > a for a, b in zip(med, med[1:])))
    res["A"] = dict(rows=rows, summary=summ_, bg_median_r=med, criterion=crit, passed=bool(all(crit.values())),
                    done=True)
    save(store, res)
    L.tick()
    log(f"A: {json.dumps(crit)}; passed {res['A']['passed']}; summaries "
        f"{json.dumps({k: (v['preserved'], v['subject_ok'], v['median_r']) for k, v in summ_.items()}, default=float)}")
    return res["A"]


# ---------------------------------------------------------------- C1: RFM refit keeping eigenvectors
@torch.no_grad()
def collect_mid(sd):
    """round 48's collection (narfm48.collect), mid_block only, not saved (home quota)."""
    pairs = C.jload(N.P48 / "camedit" / "pairs.json")["pairs"]
    d = N.P48 / "camedit"
    t_c = int((sd.sig_all - C.SIG_COLLECT).abs().argmin())
    hook = sd.hook("mid")
    hook.capture = True
    empty = sd.embed([""])
    H, y, sids, splits = [], [], [], []
    for p in pairs:
        ims = [np.asarray(Image.open(d / "pairs" / f"{p['id']}_{s}.png").convert("RGB")) for s in ("s", "b")]
        x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float().to(sd.dev) / 127.5 - 1
        z0 = sd.vae32.encode(x).latent_dist.mean * sd.sf
        g = torch.Generator().manual_seed(N.narfm48.scene_seed(p["id"]))
        eps = torch.randn((1, 4, 64, 64), generator=g).to(sd.dev).expand(2, -1, -1, -1)
        tt = torch.full((2,), t_c, device=sd.dev, dtype=torch.long)
        zt = sd.sched.add_noise(z0, eps, tt)
        sd.unet(zt.to(sd.dt), tt, encoder_hidden_states=empty.expand(2, -1, -1))
        H.append(hook.last.float().flatten(1).half().cpu())
        y += [0, 1]
        sids += [p["id"], p["id"]]
        splits += [p["split"], p["split"]]
    hook.capture, hook.last = False, None
    return torch.cat(H), np.array(y), np.array(splits), t_c


def part_c1(ctx, res, store, L):
    f = OUT / "V.pt"
    if f.exists() and res.get("C1", {}).get("done"):
        return torch.load(f).to(E.DEV)
    sys.path.insert(0, str(C.NARFM))
    from na_rfm.dual_rfm import DualRFM
    H, y, sp, t_c = collect_mid(ctx.sd)
    tr, va = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val")
    D = H.shape[1]
    bw = 5000.0 * (D / 327680) ** 0.5
    out = None
    for dev in ("cuda", "cpu"):
        try:
            rfm = DualRFM(bandwidth=bw, reg=1e-3, center_grads=False, center_data=True, normalize=True, device=dev,
                          verbose=False)
            out = rfm.fit(H[tr].float(), torch.from_numpy(y[tr]).float(), H[va].float(),
                          torch.from_numpy(y[va]).float(), n_iters=5, top_k=N_EIG, early_stop=True,
                          early_stop_threshold=1.1)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    V = out.eigenvectors[:, :N_EIG].float().cpu()
    V[:, 0] = V[:, 0] * float(out.sign)                       # top-1 with upstream sign = get_direction(topk=1) / unit
    V, _ = torch.linalg.qr(V)                                 # orthonormal (sign of column 0 restored below)
    top1 = (out.eigenvectors[:, 0].float().cpu() * float(out.sign))
    if torch.dot(V[:, 0], top1) < 0:
        V[:, 0] = -V[:, 0]
    d0 = ctx.dirs["mid"].float().flatten().cpu()
    res["C1"] = dict(t=t_c, n_train=len(tr), n_val=len(va), D=D, bandwidth=bw, best_iter=int(out.best_iter),
                     val_auc=float(out.best_auc), eigenvalues=[float(e) for e in out.eigenvalues[:N_EIG]],
                     cos_top1_vs_saved_d0=float(torch.nn.functional.cosine_similarity(V[:, 0], d0, dim=0)),
                     check4_orthonormal_max=float((V.T @ V - torch.eye(N_EIG)).abs().max()), done=True)
    res["C1"]["check4_passed"] = bool(res["C1"]["check4_orthonormal_max"] <= 1e-4)
    res["C1"]["uses_refit_top1_as_original"] = bool(res["C1"]["cos_top1_vs_saved_d0"] < 0.99)
    torch.save(V, f)
    save(store, res)
    L.tick()
    log(f"C1: {json.dumps({k: v for k, v in res['C1'].items() if k != 'eigenvalues'})}")
    del H
    return V.to(E.DEV)


# ---------------------------------------------------------------- C2: Jacobian subject protection
def jt_probe(ctx, hk, z, t, cond, m, W_out):
    """J^T w for each probe w (rows of W_out, shape (p, 4, 64, 64)); J = d(m * eps_cond_hooked)/dv at v = 0."""
    sd = ctx.sd
    outs = []
    for i in range(0, W_out.shape[0], CHUNK_BWD):
        w = W_out[i:i + CHUNK_BWD]
        b = w.shape[0]
        v0 = torch.zeros(b, 1280 * 8 * 8, device=E.DEV, requires_grad=True)
        hk.v, hk.rows = v0, (0, b)
        try:
            e = sd.eps(z.expand(b, -1, -1, -1), t, cond.expand(b, -1, -1)).float()
        finally:
            hk.v, hk.rows = None, None
        ((e * m * w).sum() * S7.LOSS_SCALE).backward()
        outs.append(v0.grad.detach() / S7.LOSS_SCALE)
    return torch.cat(outs).T                                   # (D, p)


@torch.no_grad()
def j_apply(ctx, hk, z, t, cond, m, Q):
    """J q for each column q of Q (D, p) by central finite differences, batched; returns (p, 4*64*64)."""
    sd = ctx.sd
    outs = []
    for i in range(0, Q.shape[1], CHUNK):
        q = Q[:, i:i + CHUNK].T
        b = q.shape[0]
        vals = []
        for sgn in (1.0, -1.0):
            hk.v, hk.rows = sgn * FD_EPS * q, (0, b)
            try:
                vals.append(sd.eps(z.expand(b, -1, -1, -1), t, cond.expand(b, -1, -1)).float() * m)
            finally:
                hk.v, hk.rows = None, None
        outs.append(((vals[0] - vals[1]) / (2 * FD_EPS)).flatten(1))
    return torch.cat(outs)


def subject_basis(ctx, hk, sc, k, r_max, seed):
    """top-r_max right singular subspace of J_k: randomised range finder with r_max + 8 probes, one power iteration,
    columns ordered by the singular values of J U."""
    sd = ctx.sd
    t, z, cond, m = sd.ts[k], sc["zr"][k], sc["cond"], sc["m64"]
    p = r_max + 8
    g = torch.Generator().manual_seed(seed)
    Om = torch.randn(p, 4, 64, 64, generator=g).to(E.DEV)
    Y = jt_probe(ctx, hk, z, t, cond, m, Om)                  # (D, p)
    Q, _ = torch.linalg.qr(Y)
    JQ = j_apply(ctx, hk, z, t, cond, m, Q)                    # (p, out)
    Y2 = jt_probe(ctx, hk, z, t, cond, m, JQ.view(p, 4, 64, 64))
    Q2, _ = torch.linalg.qr(Y2)
    JQ2 = j_apply(ctx, hk, z, t, cond, m, Q2)                  # (p, out)
    _, sv, Vh = torch.linalg.svd(JQ2.T, full_matrices=False)  # JQ2.T = (out, p)
    U = Q2 @ Vh.T                                              # ordered by singular value
    return U[:, :r_max].contiguous(), sv[:r_max].cpu()


@torch.no_grad()
def ref_states(ctx, sc, steps):
    sd = ctx.sd
    z = sd.init_latent(sc["seed"])
    sc["zr"] = {}
    for k in range(50):
        if k in steps:
            sc["zr"][k] = z.clone()
        z = step_sb(sd, None, k, z, sc["uncond"], sc["cond"], None, set())


def part_c2(ctx, hk, P, th, dev, d, res, store, L):
    steps = SCHED["34-49"]
    rec = res.setdefault("C2", dict(scenes={}, arms={}))
    rnd = C.seeded_random_direction(d.numel(), 5102).to(E.DEV)
    for si, sc in enumerate(dev):
        if sc["cid"] in rec["scenes"] and rec["scenes"][sc["cid"]].get("done"):
            continue
        if L.left("R510") <= 0:
            rec["incomplete"] = True
            break
        ref_states(ctx, sc, steps)
        proj = {r: {} for r in C2_RANKS}
        prnd = {}
        info = dict(surv={str(r): [] for r in C2_RANKS}, surv_random=[], resid={str(r): [] for r in C2_RANKS},
                    check5_max=0.0, sv_top=[])
        for k in steps:
            U, sv = subject_basis(ctx, hk, sc, k, max(C2_RANKS), 51000 + 100 * si + k)
            info["sv_top"].append(float(sv[0]))
            for r in C2_RANKS:
                Ur = U[:, :r]
                pd = d - Ur @ (Ur.T @ d)
                proj[r][k] = pd
                info["surv"][str(r)].append(float(pd.norm() / d.norm()))
                info["check5_max"] = max(info["check5_max"], float((Ur.T @ pd).abs().max() / d.norm()))
                if si == 0:
                    J = j_apply(ctx, hk, sc["zr"][k], ctx.sd.ts[k], sc["cond"], sc["m64"],
                                torch.stack([d, pd], 1))
                    info["resid"][str(r)].append(float(J[1].norm() / (J[0].norm() + 1e-30)))
            pr = rnd - U @ (U.T @ rnd)
            prnd[k] = pr
            info["surv_random"].append(float(pr.norm() / rnd.norm()))
        info["check5_passed"] = bool(info["check5_max"] <= 1e-4)
        arms = {"original": (d, None), "masked": (d, S7.mask8(sc["R"])), "protected_r8": (proj[8], None),
                "protected_r32": (proj[32], None), "protected_random_r32": (prnd, None)}
        od = OUT / "img" / "C2" / sc["cid"]
        od.mkdir(parents=True, exist_ok=True)
        for name, (v, mk) in arms.items():
            for cst in C2_STRENGTHS:
                x = full_sample(ctx, hk, sc["prompt"], sc["seed"], v, steps, mk, cst)
                Image.fromarray(x.astype(np.uint8)).save(od / f"{name}_c{cst:g}.jpg", quality=90)
                rec["arms"].setdefault(f"{name}|c{cst:g}", {})[sc["cid"]] = evaluate(P, th, sc, x)
        info["done"] = True
        rec["scenes"][sc["cid"]] = info
        sc.pop("zr", None)
        save(store, res)
        L.tick()
        log(f"C2 {sc['cid']}: surv r8 {np.median(info['surv']['8']):.3f} r32 {np.median(info['surv']['32']):.3f} "
            f"random {np.median(info['surv_random']):.3f}; check5 {info['check5_max']:.2e}")
    # summaries and frozen reading
    summ_ = {}
    for a, per in rec["arms"].items():
        summ_[a] = summ(list(per.values()))
    rec["summary"] = summ_
    if not rec.get("incomplete"):
        helps = []
        for cst in C2_STRENGTHS:
            s = {n: summ_[f"{n}|c{cst:g}"]["success"] for n in
                 ("original", "protected_r8", "protected_r32", "protected_random_r32")}
            helps.append(any(s[a] >= s["original"] + 2 and s[a] >= s["protected_random_r32"] + 2
                             for a in ("protected_r8", "protected_r32")))
        rec["helps_per_strength"] = helps
        rec["protection_helps"] = bool(sum(helps) >= 2)
    save(store, res)
    log(f"C2 summary: {json.dumps({a: (s['success'], s['preserved'], s['median_r']) for a, s in summ_.items()}, default=float)}; "
        f"helps {rec.get('protection_helps')}")


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    L.stage = "R510"
    store = OUT / "rfm510.json"
    res = json.loads(store.read_text()) if store.exists() else dict(B={}, C3={})
    th = json.loads((REPO / "outputs" / "ground56" / "ground56.json").read_text())["thresholds"]
    res["thresholds"] = th
    ctx = N.Ctx()
    sd = ctx.sd
    P = Pm.Pres(E.Asc(sd, ctx.M), ctx.M)
    d0 = ctx.dirs["mid"].float().to(E.DEV).flatten()
    hk = PHook(sd, d0)
    tiny, _, val = S7.split_train()
    train = [pack(ctx, c) for c in tiny]
    for sc in train:
        add_states(ctx, sc)
    dev = train + [pack(ctx, c) for c in val]
    res.update(train_scenes=tiny, dev_scenes=tiny + list(val), gpu=torch.cuda.get_device_name(0))
    if "checks" not in res:
        sc = train[0]
        x0 = full_sample(ctx, hk, sc["prompt"], sc["seed"], torch.zeros_like(d0), SCHED["17-49"])
        c2 = {}
        for sch in SCHED:
            xc = run(ctx, hk, sc, d0, set(SCHED[sch]), False)
            xf = full_sample(ctx, hk, sc["prompt"], sc["seed"], d0, SCHED[sch])
            c2[sch] = float(np.abs(u8(xc).clip(0, 255) - xf).max())
        pre = [p.detach().float().sum().item() for p in list(sd.unet.parameters())[::200]]
        _, g0 = loss_grad(ctx, hk, sc, d0, SCHED["34-49"])
        post = [p.detach().float().sum().item() for p in list(sd.unet.parameters())[::200]]
        ch = dict(c1_zero_vs_ref_max=float(np.abs(x0 - sc["y"]).max()), c2_continuation_vs_full_max=c2,
                  c3_unet_frozen=bool(pre == post and not any(p.requires_grad for p in sd.unet.parameters())),
                  grad_finite=bool(torch.isfinite(g0).all()))
        ch["passed"] = bool(ch["c1_zero_vs_ref_max"] == 0 and max(c2.values()) <= 1 and ch["c3_unet_frozen"]
                            and ch["grad_finite"])
        res["checks"] = ch
        save(store, res)
        log(f"checks {json.dumps(ch)}")
        if not ch["passed"]:
            raise SystemExit("implementation checks failed")
    # A: preservation validation (gate)
    A = part_a(ctx, hk, P, th, dev, res, store, L)
    if not A["passed"]:
        res["stopped"] = "A failed: preservation measure misclassifies controls"
        save(store, res)
        log("stop: A failed")
        return
    # B: free per-scene edit, two schedules (gate)
    for sc in train:
        for sch in SCHED:
            if L.left("R510") <= 0:
                res["B_incomplete"] = True
                break
            optimise(ctx, hk, P, th, sc, f"{sc['cid']}|{sch}", sch, res, "B", store, L, None, d0.clone())
    per = {sc["cid"]: any(res["B"].get(f"{sc['cid']}|{s}", {}).get("final_success", False) for s in SCHED)
           for sc in train}
    res["B_summary"] = dict(per_scene_success_either=per, n_success=sum(per.values()),
                            usable_edit_exists=bool(sum(per.values()) >= 2))
    save(store, res)
    log(f"B: {json.dumps(res['B_summary'])}")
    if not res["B_summary"]["usable_edit_exists"]:
        res["stopped"] = "B failed: no usable per-scene edit at mid_block in the tested configuration; C not run"
        save(store, res)
        log("stop: B failed")
        return
    # C1 refit
    V = part_c1(ctx, res, store, L)
    if not res["C1"]["check4_passed"]:
        raise SystemExit("check 4 failed (V not orthonormal)")
    d = V[:, 0].clone()                                        # the "original" direction for C (README C1)
    if not res["C1"]["uses_refit_top1_as_original"]:
        d = d0.clone()
    # C3 (before C2: amendment 1): RFM subspace vs random subspace, per training scene, 34-49
    g = torch.Generator().manual_seed(5103)
    R, _ = torch.linalg.qr(torch.randn(V.shape[0], N_EIG, generator=g))
    R = R.to(E.DEV)
    a0 = torch.zeros(N_EIG, device=E.DEV)
    a0[0] = 1.0
    for sc in train:
        for name, B in (("rfm", V), ("random", R)):
            if L.left("R510") <= 0:
                res["C3_incomplete"] = True
                break
            optimise(ctx, hk, P, th, sc, f"{sc['cid']}|{name}", "34-49", res, "C3", store, L, B, a0.clone())
    if not res.get("C3_incomplete"):
        succ = {n: sum(res["C3"][f"{sc['cid']}|{n}"]["final_success"] for sc in train) for n in ("rfm", "random")}
        res["C3_summary"] = dict(success=succ, subspace_useful=bool(succ["rfm"] >= 2 and succ["rfm"] > succ["random"]))
        save(store, res)
        log(f"C3: {json.dumps(res['C3_summary'])}")
    # C2: protected direction on the 12 development scenes
    if L.left("R510") > 0:
        part_c2(ctx, hk, P, th, dev, d, res, store, L)
    else:
        res.setdefault("C2", {})["incomplete"] = True
    save(store, res)
    L.tick()
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
