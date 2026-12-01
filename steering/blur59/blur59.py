"""Study 9: final feasibility test of the activation parameterisation (README; frozen before any output).
Whole-image 3 px blur on four training scenes; existing direction vs zero-initialised additive intervention; whole-image
target matching only; backtracked updates accepted only if the actual training loss falls; schedule 17-49 first, then
34-49 and 0-49 at equal budgets; success judged by full sampling. No grounding, no masks.
usage (repo root, A5000 pod):  P48_OUT=outputs/pareto48L python steering/blur59/blur59.py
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
from torch.utils.checkpoint import checkpoint  # noqa: E402

G6, T, Pm, E, N, C, Mx = S7.G6, S7.T, S7.Pm, S7.E, S7.N, S7.C, S7.Mx
OUT = REPO / "outputs" / "blur59"
N.OUT = OUT
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(B59=3.0), 3.0, 0.0
S = C.S_BASE
N_ITER = 40                               # equal optimisation budget per arm (iterations)
ALPHA0, ALPHA_MAX, HALVINGS, ARMIJO = 0.01, 0.1, 10, 1e-4
SCHED = {"17-49": list(range(17, 50)), "34-49": list(range(34, 50)), "0-49": list(range(50))}
EVAL_AT = (0, 10, 20, 30, 40)
DD_ALPHAS = (0.03, 0.01, 0.003, 0.001)


def log(msg):
    C.log(f"[blur59] {msg}")


def save(store, res):
    store.write_text(json.dumps(res, indent=1, default=float))


def step_sb(sd, hk, k, z, uncond, cond, v, steps):
    """SD.sample's NA-RFM arithmetic with the unhooked conditional prediction from its own batch-1 call (round 48's
    same_batch form), so v = 0 adds exactly nothing. VHook: h + 0.7*||h||*v/(||d0|| + 1e-8), no renormalisation of v,
    so the gradient exists at v = 0."""
    t = sd.ts[k]
    out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
    eu, ec = out[:1].float(), out[1:2].float()
    e = eu + C.CFG * (ec - eu)
    a = sd.alpha_at(k)
    zf = z.float()
    x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
    if v is not None and k in steps:
        hk.v, hk.mask, hk.c, hk.rows = v, None, 1.0, (0, 1)
        try:
            eh = sd.eps(z, t, cond).float()
        finally:
            hk.v, hk.rows = None, None
        e1 = sd.eps(z, t, cond).float()
        x0 = x0 + S * ((zf - (1 - a) ** 0.5 * eh) / a ** 0.5 - (zf - (1 - a) ** 0.5 * e1) / a ** 0.5)
    e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
    return sd.sched.step(e, t, zf).prev_sample.to(sd.dt)


def run(ctx, hk, sc, v, steps, grad):
    """From the reference trajectory at the first steered step to the end; returns the image in [0,1]."""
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
def full_sample(ctx, hk, prompt, seed, v, steps):
    sd = ctx.sd
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    for k in range(50):
        z = step_sb(sd, hk, k, z, uncond, cond, v, set(steps))
    return sd.to_uint8(z).astype(np.float64)


def mse(x01, sc):
    return ((x01 - sc["t_whole"]) ** 2).mean()


def loss_grad(ctx, hk, scenes, v, steps):
    v = v.detach().clone().requires_grad_(True)
    tot = 0.0
    for sc in scenes:
        lo = mse(run(ctx, hk, sc, v, set(steps), True), sc)
        (lo * S7.LOSS_SCALE / len(scenes)).backward()
        tot += float(lo) / len(scenes)
    return tot, v.grad.detach() / S7.LOSS_SCALE


@torch.no_grad()
def loss(ctx, hk, scenes, v, steps):
    return float(np.mean([float(mse(run(ctx, hk, sc, v, set(steps), False), sc)) for sc in scenes]))


def scene_ref_loss(sc):
    return float(((sc["ref01"] - sc["t_whole"]) ** 2).mean())


def evaluate(P, th, sc, x):
    """Whole-image task: blur r from the independent disk-fit estimator (background, vs the reference); scene
    preserved = subject content kept (interior DINO vs the whole-image-blurred target >= the frozen DINO threshold) and
    background structure kept (blur-matched, vs the reference). Interior HF and SSIM are reported, not used: both
    respond to the amount of blur and would mix blur with preservation."""
    s_ref = P.score(sc["y"], x, sc["R"], sc["al"])
    s_tgt = G6.verdict(P.score(sc["tw_u8"], x, sc["R"], sc["al"]), th)
    bg_ok = bool(s_ref["bg_struct"] >= th["bg_struct"]["lo"])
    meas = bool(np.isfinite(s_ref["r"]))
    on = bool(meas and abs(s_ref["r"] - T.T_BLUR) <= T.TOL)
    dino_ok = bool(s_tgt["int_dino"] >= th["int_dino"]["lo"])
    pres = bool(dino_ok and bg_ok)
    return dict(r=s_ref["r"], measurable=meas, on_target=on, subject_content_ok=dino_ok,
                subject_ok_full_vs_target=s_tgt["subject_ok"], bg_ok=bg_ok,
                preserved=pres, success=bool(on and pres), int_hf_vs_ref=s_ref["int_hf"],
                int_dino_vs_target=s_tgt["int_dino"], int_ssim_vs_target=s_tgt["int_ssim"],
                int_hf_vs_target=s_tgt["int_hf"], mean_abs_vs_target=float(np.abs(x - sc["tw_u8"]).mean()),
                mean_abs_vs_ref=float(np.abs(x - sc["y"]).mean()))


def summ(rows):
    rm = [r["r"] for r in rows if r["measurable"]]
    return dict(n=len(rows), coverage=sum(r["measurable"] for r in rows), median_r=float(np.median(rm)) if rm else None,
                preserved=sum(r["preserved"] for r in rows), on_target=sum(r["on_target"] for r in rows),
                success=sum(r["success"] for r in rows),
                mean_abs_vs_target_median=float(np.median([r["mean_abs_vs_target"] for r in rows])),
                mean_abs_vs_ref_median=float(np.median([r["mean_abs_vs_ref"] for r in rows])))


def criterion(s, n):
    """frozen success criterion (README): coverage >= 3/4 (6/8), median r >= 2.0 px, preserved >= 3/4 (6/8)."""
    need = 3 if n == 4 else 6
    return bool(s["coverage"] >= need and s["median_r"] is not None and s["median_r"] >= 2.0 and s["preserved"] >= need)


def eval_set(ctx, hk, P, th, scenes, v, steps, od=None, tag=""):
    rows = []
    for sc in scenes:
        x = full_sample(ctx, hk, sc["prompt"], sc["seed"], v, steps)
        if od is not None:
            Image.fromarray(x.astype(np.uint8)).save(od / f"{sc['cid']}_{tag}.jpg", quality=90)
        rows.append(dict(case=sc["cid"], **evaluate(P, th, sc, x)))
    return dict(summary=summ(rows), per_scene=rows)


def optimise(ctx, hk, P, th, scenes, init, sched, res, store, L):
    tag = f"{init}|{sched}"
    rec = res["arms"].setdefault(tag, dict(init=init, schedule=sched, iters=[], evals={}))
    if rec.get("done"):
        return rec
    steps = SCHED[sched]
    d0 = ctx.dirs["mid"].float().to(E.DEV)
    v = d0.clone() if init == "d0" else torch.zeros_like(d0)
    od = OUT / "img" / tag.replace("|", "_")
    od.mkdir(parents=True, exist_ok=True)
    Lc, g = loss_grad(ctx, hk, scenes, v, steps)
    rec["L_start"], rec["L_ref"] = Lc, float(np.mean([scene_ref_loss(sc) for sc in scenes]))
    gn = float(g.norm())
    rec["grad_norm_start"], rec["grad_finite"] = gn, bool(torch.isfinite(g).all())
    gh = g / (g.norm() + 1e-30)
    rec["directional_derivative"] = [dict(alpha=a, slope=(loss(ctx, hk, scenes, v - a * gh, steps) - Lc) / a,
                                          predicted=-gn) for a in DD_ALPHAS]
    rec["evals"]["0"] = eval_set(ctx, hk, P, th, scenes, v, steps, od, "it00")
    save(store, res)
    alpha, accepted = ALPHA0, 0
    for it in range(1, N_ITER + 1):
        if L.left("B59") <= 0:
            rec["stopped"] = f"budget at iteration {it}"
            break
        if it > 1:
            Lc, g = loss_grad(ctx, hk, scenes, v, steps)
            gh = g / (g.norm() + 1e-30)
        a = min(2 * alpha, ALPHA_MAX) if it > 1 else ALPHA0
        ok = False
        for j in range(HALVINGS + 1):
            Ln = loss(ctx, hk, scenes, v - a * gh, steps)
            if Ln <= Lc - ARMIJO * a * float(g.norm()):
                ok = True
                break
            a /= 2
        rec["iters"].append(dict(it=it, L=Lc, grad_norm=float(g.norm()), alpha=a if ok else None,
                                 L_new=Ln if ok else None, accepted=ok, halvings=j, v_norm=float(v.norm())))
        if not ok:
            rec["stopped"] = f"no descent found at iteration {it} after {HALVINGS} halvings"
            save(store, res)
            break
        v = v - a * gh
        alpha, accepted = a, accepted + 1
        if it in EVAL_AT:
            rec["evals"][str(it)] = eval_set(ctx, hk, P, th, scenes, v, steps, od, f"it{it:02d}")
            torch.save(v.cpu(), od / f"v_{it:02d}.pt")
        save(store, res)
        L.tick()
    rec["accepted"], rec["L_final"] = accepted, loss(ctx, hk, scenes, v, steps)
    rec["final"] = eval_set(ctx, hk, P, th, scenes, v, steps, od, "final")
    rec["final_meets_criterion"] = criterion(rec["final"]["summary"], len(scenes))
    torch.save(v.cpu(), od / "v_final.pt")
    rec["done"] = True
    save(store, res)
    L.tick()
    log(f"{tag}: L {rec['L_start']:.5f} -> {rec['L_final']:.5f} (ref {rec['L_ref']:.5f}), accepted {accepted}, "
        f"final {json.dumps(rec['final']['summary'])} meets={rec['final_meets_criterion']}")
    return rec


def pack(ctx, cid):
    sc = S7.load_train_scene(ctx, cid, need_z=False)
    sc["cid"] = cid
    sc["tw_u8"] = (sc["t_whole"][0].permute(1, 2, 0).cpu().numpy() * 255).round()
    sc["z"], sc["uncond"], sc["cond"] = {}, ctx.sd.embed([""]), ctx.sd.embed([sc["prompt"]])
    return sc


@torch.no_grad()
def add_states(ctx, sc):
    sd = ctx.sd
    z = sd.init_latent(sc["seed"])
    for k in range(50):
        if k in (0, 17, 34):
            sc["z"][k] = z.clone()
        z = step_sb(sd, None, k, z, sc["uncond"], sc["cond"], None, set())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    L.stage = "B59"
    store = OUT / "blur59.json"
    res = json.loads(store.read_text()) if store.exists() else dict(arms={})
    th = json.loads((REPO / "outputs" / "ground56" / "ground56.json").read_text())["thresholds"]
    res["thresholds"] = th
    ctx = N.Ctx()
    sd = ctx.sd
    P = Pm.Pres(E.Asc(sd, ctx.M), ctx.M)
    hk = S7.VHook(sd, ctx.dirs["mid"].float().to(E.DEV))
    tiny, _, val = S7.split_train()
    scenes = [pack(ctx, c) for c in tiny]
    for sc in scenes:
        add_states(ctx, sc)
    vscenes = [pack(ctx, c) for c in val]
    res.update(train_scenes=tiny, transfer_scenes=val, gpu=torch.cuda.get_device_name(0))
    d0 = ctx.dirs["mid"].float().to(E.DEV)
    if "checks" not in res:
        sc = scenes[0]
        x0 = full_sample(ctx, hk, sc["prompt"], sc["seed"], torch.zeros_like(d0), SCHED["17-49"])
        xc = run(ctx, hk, sc, d0, set(SCHED["17-49"]), False)
        cu8 = (xc[0].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255)
        xf = full_sample(ctx, hk, sc["prompt"], sc["seed"], d0, SCHED["17-49"])
        pre = [p.detach().float().sum().item() for p in list(sd.unet.parameters())[::200]]
        _, g0 = loss_grad(ctx, hk, scenes[:1], torch.zeros_like(d0), SCHED["17-49"])
        post = [p.detach().float().sum().item() for p in list(sd.unet.parameters())[::200]]
        ch = dict(c1_zero_vs_ref_max=float(np.abs(x0 - sc["y"]).max()),
                  c2_continuation_vs_full_max=float(np.abs(cu8 - xf).max()),
                  c3_grad_at_zero_norm=float(g0.norm()), c3_grad_finite=bool(torch.isfinite(g0).all()),
                  c4_unet_frozen=bool(pre == post and not any(p.requires_grad for p in sd.unet.parameters())))
        ch["passed"] = bool(ch["c1_zero_vs_ref_max"] == 0 and ch["c2_continuation_vs_full_max"] <= 1
                            and ch["c3_grad_finite"] and ch["c3_grad_at_zero_norm"] > 0 and ch["c4_unet_frozen"])
        res["checks"] = ch
        # measurement controls on the training scenes: the exact target and doing nothing
        res["controls"] = {n: summ([dict(case=s["cid"], **evaluate(P, th, s, x)) for s, x in
                                    ((s, s["tw_u8"] if n == "target" else s["y"]) for s in scenes)])
                           for n in ("target", "reference")}
        save(store, res)
        log(f"checks {json.dumps(ch)}; controls {json.dumps(res['controls'])}")
        if not ch["passed"]:
            raise SystemExit("implementation checks failed")
    # phase 1: one fixed schedule, two initialisations
    for init in ("d0", "zero"):
        optimise(ctx, hk, P, th, scenes, init, "17-49", res, store, L)
    # phase 2 gate: descent established for the init with the lower final L / L_ref
    p1 = {i: res["arms"][f"{i}|17-49"] for i in ("d0", "zero")}
    best = min(p1, key=lambda i: p1[i]["L_final"] / p1[i]["L_ref"])
    r = p1[best]
    gate = bool(r["accepted"] >= 10 and r["L_final"] <= 0.95 * r["L_start"])
    res["phase2"] = dict(init=best, descent_established=gate)
    save(store, res)
    if gate:
        for sched in ("34-49", "0-49"):
            optimise(ctx, hk, P, th, scenes, best, sched, res, store, L)
    else:
        res["phase2"]["skipped"] = "descent not established in phase 1"
    # transfer: final intervention of every arm on the separate scenes (evaluation only)
    tr = res.setdefault("transfer", {})
    for tag, rec in res["arms"].items():
        if tag in tr or not rec.get("done"):
            continue
        if L.left("B59") <= 0:
            res["transfer_incomplete"] = True
            break
        v = torch.load(OUT / "img" / tag.replace("|", "_") / "v_final.pt").to(E.DEV)
        tr[tag] = eval_set(ctx, hk, P, th, vscenes, v, SCHED[rec["schedule"]])
        tr[tag]["meets_criterion"] = criterion(tr[tag]["summary"], len(vscenes))
        save(store, res)
        L.tick()
    if "start_d0" not in tr and L.left("B59") > 0:
        tr["start_d0"] = eval_set(ctx, hk, P, th, vscenes, d0, SCHED["17-49"])
    res["feasible_on_training_scenes"] = any(r.get("final_meets_criterion") for r in res["arms"].values())
    save(store, res)
    L.tick()
    log(f"done; feasible on training scenes: {res['feasible_on_training_scenes']}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
