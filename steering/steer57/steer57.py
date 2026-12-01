"""Study 7 overnight queue (README; frozen before any output). One driver, stages selected by STAGES (comma list):
  q0  setup and training-path checks (gates q2, q3)
  q1  study 6 + grounding during guidance only (steps 34-44); intermediate states for 5 fixed scenes
  q2  tiny training gate: one activation direction on 4 train scenes, whole-image vs background-only 3 px target
  q3  (if q2 passes) 24 train / 8 validation scenes: direction A (unmasked) vs B (background-masked intervention)
  q4  development evaluation on the 21 scenes of every intervention at validation-selected strengths, plus controls
Reuses: common48 SD arithmetic, ground55 grounding, ground56 guided sampling and A5000 thresholds (study 6 validation).
usage (repo root, A5000 pod):  STAGES=q0,q1,q2 P48_OUT=outputs/pareto48L python steering/steer57/steer57.py
"""
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("UPDATE", "tfg")
os.environ.setdefault("G55_STORE", "gpu")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "steering" / "ground56"))
sys.path.insert(0, str(REPO / "steering" / "ground55"))
sys.path.insert(0, str(REPO / "steering" / "steer51"))
import ground56 as G6  # noqa: E402
import numpy as np     # noqa: E402
import torch           # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

G5, T, Pm, E, N = G6.G5, G6.T, G6.Pm, G6.E, G6.N
C, Mx, O = N.C, G6.Mx, T.O
OUT = REPO / "outputs" / "steer57"
N.OUT = OUT
N.CAP = dict(Q0=0.5, Q1=1.5, Q2=1.0, Q3=3.0, Q4=1.5)
N.CAP_TOTAL, N.RESERVE = 8.0, 0.0
G55, G56 = REPO / "outputs" / "ground55", REPO / "outputs" / "ground56"
K0 = 17                                   # steered steps 17-49 (round 48's middle + late thirds) in training and eval
WIN = list(range(K0, 50))
S = C.S_BASE                              # x0-level strength, NA-RFM m = 1
W = C.W_HOOK                              # activation hook weight
LAM = 1e-4                                # magnitude penalty on ||v||^2
LR = 5e-5                                 # Adam on v (81,920 elements, unit norm at init)
LOSS_SCALE = 1024.0                       # static loss scaling for the fp16 UNet backward
CGRID = (0.25, 0.5, 1.0, 2.0, 4.0)        # strength multipliers screened on validation scenes
FIX5 = ("s02", "s06", "x04", "x07", "s10")
ETAS = G6.ETAS


def log(msg):
    C.log(f"[steer57] {msg}")


def save_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float))


# ---------------------------------------------------------------- intervention hook (mid_block, NA-RFM arithmetic)
class VHook:
    """h <- h + W * ||h|| * c * (v [* mask]) on rows [lo, hi) while armed. Unlike SteerHook, v is NOT renormalised, so
    its magnitude is a learned quantity; with v = the unit round-48 direction, c = 1 and no mask this equals SteerHook
    exactly (check q0.b): the denominator is SteerHook's ||d0|| + 1e-8, held fixed. Differentiable (no in-place writes)."""

    def __init__(self, sd, d0):
        self.v, self.mask, self.c, self.rows = None, None, 1.0, None
        self.den = d0.reshape(1, -1).norm() + 1e-8         # SteerHook's d / (d.norm() + 1e-8) at v = d0, held fixed
        self.handle = C.resolve(sd.unet, C.LAYERS["mid"]).register_forward_hook(self.fn)

    def fn(self, mod, inp, out):
        if self.v is None or self.rows is None:
            return out
        main = out
        lo, hi = self.rows
        h = main[lo:hi].float()
        norm = h.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        d = self.v.view(1, *h.shape[1:])
        if self.mask is not None:
            d = d * self.mask
        g = (h + W * self.c * norm * d / self.den).to(main.dtype)
        return torch.cat([main[:lo], g, main[hi:]], 0)


def mask8(R):
    """background weight per mid_block cell (8x8): mean of the background mask over each 64x64 pixel block."""
    bg = torch.from_numpy(R["background"].astype(np.float32))[None, None]
    return F.avg_pool2d(bg, 64).to(E.DEV)                                   # (1,1,8,8)


def step_fn(sd, hk, k, z, uncond, cond, v, mask, c, na, gamma, s=S):
    """One DDIM step of SD.sample's NA-RFM arithmetic with VHook (v None = plain step)."""
    t = sd.ts[k]
    out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
    eu, ec = out[:1].float(), out[1:2].float()
    e = eu + C.CFG * (ec - eu)
    a = sd.alpha_at(k)
    zf = z.float()
    x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
    if v is not None and k in WIN_ACTIVE[0]:
        hk.v, hk.mask, hk.c, hk.rows = v, mask, c, (0, 1)
        try:
            eh = sd.eps(z, t, cond).float()
        finally:
            hk.v, hk.rows = None, None
        x0h = (zf - (1 - a) ** 0.5 * eh) / a ** 0.5
        x0c = (zf - (1 - a) ** 0.5 * ec) / a ** 0.5
        x0 = x0 + s * (x0h - x0c)
        if na is not None and gamma != 0:
            cls, full = na
            sig, xe = sd.sigma_at(k), zf / a ** 0.5
            x0 = x0 + gamma * (cls.denoise(xe, sig) - full.denoise(xe, sig)).view_as(x0)
    e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
    return sd.sched.step(e, t, zf).prev_sample.to(sd.dt)


WIN_ACTIVE = [set(WIN)]                   # steps where the intervention is applied (eval of round-48 NA-RFM: all)


@torch.no_grad()
def sample(ctx, hk, prompt, seed, v=None, mask=None, c=1.0, na=None, gamma=0.0, steps=None, s=S):
    sd = ctx.sd
    WIN_ACTIVE[0] = set(steps if steps is not None else WIN)
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    for k in range(50):
        z = step_fn(sd, hk, k, z, uncond, cond, v, mask, c, na, gamma, s)
    WIN_ACTIVE[0] = set(WIN)
    return sd.to_uint8(z).astype(np.float64)


@torch.no_grad()
def z_at(ctx, prompt, seed, k0=K0):
    sd = ctx.sd
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    for k in range(k0):
        z = step_fn(sd, None, k, z, uncond, cond, None, None, 1.0, None, 0.0)
    return z, uncond, cond


def continuation(ctx, hk, sc, v, mask):
    """Differentiable sampling continuation from the reference trajectory at K0 (gradient checkpointing per step);
    returns the decoded final image in [0,1], (1,3,512,512) fp32."""
    sd = ctx.sd
    z = sc["zk0"]
    WIN_ACTIVE[0] = set(WIN)
    for k in WIN:
        z = checkpoint(lambda zz, kk=k: step_fn(sd, hk, kk, zz, sc["uncond"], sc["cond"], v, mask, 1.0, None, 0.0),
                       z, use_reentrant=False)
    return (sd.decode32(z).clamp(-1, 1) + 1) / 2


def loss_of(x01, sc, task):
    if task == "whole":
        return ((x01 - sc["t_whole"]) ** 2).mean()
    al = sc["al"][None, None]
    lb = (((x01 - sc["t_bg"]) ** 2) * (1 - al)).sum() / ((1 - al).sum() * 3)
    ls = (((x01 - sc["ref01"]) ** 2) * al).sum() / (al.sum() * 3 + 1e-8)
    return lb + ls


# ---------------------------------------------------------------- scenes
def train_ids():
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]
    return man, sorted(c for c, v in man.items() if v["subj_area"] >= 0.005 and v["bg_area"] >= 0.02)


def split_train():
    """Scene-disjoint and prompt-disjoint: prompts t01/t02 (check scenes) excluded; the last prompts give 8 validation
    scenes, the remaining first prompts 24 training scenes; the tiny q2 set is t03a-t06a (or the next eligible 'a')."""
    _, ids = train_ids()
    groups = {}
    for c in ids:
        groups.setdefault(c[:3], []).append(c)
    keys = sorted(k for k in groups if k not in ("t01", "t02"))
    val, tr = [], []
    for k in reversed(keys):
        if len(val) + len(groups[k]) <= 8:
            val += groups[k]
        if len(val) >= 8:
            break
    vk = {c[:3] for c in val}
    for k in keys:
        if k in vk:
            continue
        for c in groups[k]:
            if len(tr) < 24:
                tr.append(c)
    tiny = [c for c in tr if c.endswith("a")][:4]
    return tiny, sorted(tr), sorted(val)


def load_train_scene(ctx, cid, need_z=True):
    man, _ = train_ids()
    m = man[cid]
    y = np.asarray(Image.open(G56 / "val" / f"{cid}.png").convert("RGB")).astype(np.float64)
    R = Mx.load_regions(G56 / "val" / f"{cid}_regions.npz")
    return scene_pack(ctx, m, y, R, need_z)


def scene_pack(ctx, m, y, R, need_z=True):
    al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
    yt = torch.from_numpy(y).permute(2, 0, 1).float().to(E.DEV)
    sc = dict(prompt=m["prompt"], seed=m["seed"], y=y, R=R, al=al, mask=mask8(R), ref01=(yt / 255)[None],
              t_bg=(O.q8(E.comp(al, yt, O.disk_sub(yt, 3.0))) / 255)[None],
              t_whole=(O.q8(O.disk_sub(yt, 3.0)) / 255)[None])
    if need_z:
        sc["zk0"], sc["uncond"], sc["cond"] = z_at(ctx, m["prompt"], m["seed"])
    return sc


def dev_scene(ctx, split, cid, need_z=False):
    m = json.loads((E.D / split / "manifest.json").read_text())["scenes"][cid]
    R = Mx.load_regions(G55 / "img" / cid / "regions.npz")
    y = np.asarray(Image.open(G56 / "img" / cid / "reference.png").convert("RGB")).astype(np.float64)
    return scene_pack(ctx, m, y, R, need_z)


def score(P, th, sc, x):
    s = G6.verdict(P.score(sc["y"], x, sc["R"], sc["al"]), th)
    s["measurable"] = bool(np.isfinite(s["r"]))
    s["on_target"] = bool(s["measurable"] and abs(s["r"] - T.T_BLUR) <= T.TOL)
    s["success"] = bool(s["on_target"] and s["subject_ok"] and s["bg_ok"])
    s["mean_abs_vs_ref"] = float(np.abs(x - sc["y"]).mean())
    return s


def summ(ss):
    rm = [s["r"] for s in ss if s["measurable"]]
    return dict(n=len(ss), success=sum(s["success"] for s in ss), coverage=sum(s["measurable"] for s in ss),
                on_target=sum(s["on_target"] for s in ss), subject_ok=sum(s["subject_ok"] for s in ss),
                bg_ok=sum(s["bg_ok"] for s in ss), r_median=float(np.median(rm)) if rm else None,
                r_mean_meas=float(np.mean(rm)) if rm else None,
                int_hf_median=float(np.nanmedian([s["int_hf"] for s in ss])),
                mean_abs_median=float(np.median([s["mean_abs_vs_ref"] for s in ss])))


# ---------------------------------------------------------------- training
def train(ctx, hk, P, th, scenes, task, masked, n_iter, n_ckpt, eval_scenes, tag, res, store, L, stage):
    """Adam on v from the round-48 mid direction; checkpoints evaluated by full sampling on eval_scenes."""
    rec = res.setdefault(tag, dict(task=task, masked=masked, n_iter=n_iter, log=[], ckpt={}))
    od = OUT / tag
    od.mkdir(parents=True, exist_ok=True)
    v = ctx.dirs["mid"].clone().float().to(E.DEV).requires_grad_(True)
    opt = torch.optim.Adam([v], lr=LR)
    every = max(1, n_iter // n_ckpt)
    rng = random.Random(0)
    order = []
    skipped = 0

    def evaluate(it):
        ss = []
        for sc in eval_scenes:
            x = sample(ctx, hk, sc["prompt"], sc["seed"], v.detach(), sc["mask"] if masked else None)
            ss.append(score(P, th, sc, x))
        rec["ckpt"][str(it)] = dict(norm=float(v.detach().norm()), summary=summ(ss), per_scene=ss)
        torch.save(v.detach().cpu(), od / f"v_{it:04d}.pt")
        save_json(store, res)
        log(f"{tag} it {it}: {json.dumps(rec['ckpt'][str(it)]['summary'])}")
    evaluate(0)
    t0 = time.time()
    for it in range(1, n_iter + 1):
        if not order:
            order = list(range(len(scenes)))
            rng.shuffle(order)
        sc = scenes[order.pop()]
        opt.zero_grad(set_to_none=True)
        x01 = continuation(ctx, hk, sc, v, sc["mask"] if masked else None)
        lo = loss_of(x01, sc, task)
        tot = lo + LAM * (v ** 2).sum()
        (tot * LOSS_SCALE).backward()
        g = v.grad
        if g is None or not torch.isfinite(g).all():
            skipped += 1
            opt.zero_grad(set_to_none=True)
        else:
            g.div_(LOSS_SCALE)
            opt.step()
        rec["log"].append(dict(it=it, loss=float(lo), norm=float(v.detach().norm()),
                               gnorm=float(g.norm()) if g is not None and torch.isfinite(g).all() else None))
        if it % every == 0 or it == n_iter:
            L.tick()
            evaluate(it)
            if L.left(stage) <= 0:
                rec["stopped_budget_at"] = it
                break
    rec.update(skipped_nonfinite=skipped, seconds=time.time() - t0)
    save_json(store, res)
    return v.detach()


# ---------------------------------------------------------------- q0
def q0(ctx, hk, P, th, res, store, L):
    sd = ctx.sd
    out = {}
    man, _ = train_ids()
    m = man["t01a"]
    ref = G5.gen(ctx, G5_CTL[0], m["prompt"], m["seed"])
    zero = sample(ctx, hk, m["prompt"], m["seed"], ctx.dirs["mid"].float().to(E.DEV), s=0.0)   # strength 0
    out["a_zero_vs_ref_max"] = float(np.abs(zero - ref).max())
    d = ctx.dirs["mid"].float().to(E.DEV)
    mine = sample(ctx, hk, m["prompt"], m["seed"], d, steps=WIN)
    nf = dict(layer="mid", d=d, w=W, s=S, gamma=0.0, steps=WIN, na=None)
    plain, _ = sd.sample(m["prompt"], m["seed"], nf)
    out["b_vhook_vs_steerhook_max"] = float(np.abs(mine - plain.astype(np.float64)).max())
    mine_na = sample(ctx, hk, m["prompt"], m["seed"], d, na=ctx.na, gamma=ctx.g0, steps=list(range(50)))
    nf = dict(layer="mid", d=d, w=W, s=S, gamma=ctx.g0, steps=list(range(50)), na=ctx.na)
    plain_na, _ = sd.sample(m["prompt"], m["seed"], nf)
    out["b2_vhook_vs_narfm_full_max"] = float(np.abs(mine_na - plain_na.astype(np.float64)).max())
    val = res.get("study6_validation") or {}
    out["c_controls"] = dict(thresholds_used=val.get("thresholds_used"), failed=val.get("a30_failed"))
    x03 = json.loads((G55 / "ground55.json").read_text())["scenes"]["x03"]["regions"]
    out["d_x03"] = x03
    # training path
    tiny, _, _ = split_train()
    sc = load_train_scene(ctx, tiny[0])
    pre = {n: p.detach().float().sum().item() for n, p in list(sd.unet.named_parameters())[::200]}
    pre_vae = sum(p.detach().float().sum().item() for p in list(sd.vae32.parameters())[::50])
    v = ctx.dirs["mid"].clone().float().to(E.DEV).requires_grad_(True)
    v0 = v.detach().clone()
    opt = torch.optim.Adam([v], lr=LR)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(3):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        x01 = continuation(ctx, hk, sc, v, sc["mask"])
        lo = loss_of(x01, sc, "bg")
        ((lo + LAM * (v ** 2).sum()) * LOSS_SCALE).backward()
        g = v.grad / LOSS_SCALE
        if i == 0:
            out["f_grad_finite"] = bool(torch.isfinite(g).all())
            out["f_grad_norm"] = float(g.norm())
            out["f_grad_nonzero_frac"] = float((g != 0).float().mean())
        v.grad = g
        opt.step()
        torch.cuda.synchronize()
        times.append(time.time() - t0)
    out["g_v_changed"] = float((v.detach() - v0).norm())
    post = {n: p.detach().float().sum().item() for n, p in list(sd.unet.named_parameters())[::200]}
    out["e_unet_frozen"] = bool(all(pre[n] == post[n] for n in pre) and
                                not any(p.requires_grad for p in sd.unet.parameters()))
    out["e_vae_frozen"] = bool(pre_vae == sum(p.detach().float().sum().item() for p in list(sd.vae32.parameters())[::50])
                               and not any(p.requires_grad for p in sd.vae32.parameters()))
    out["h_sec_per_iter"] = float(np.median(times[1:]))
    out["h_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    ok = (out["a_zero_vs_ref_max"] == 0 and out["b_vhook_vs_steerhook_max"] == 0 and out["b2_vhook_vs_narfm_full_max"] == 0
          and out["f_grad_finite"] and out["f_grad_norm"] > 0 and out["g_v_changed"] > 0 and out["e_unet_frozen"]
          and out["e_vae_frozen"] and out["c_controls"]["thresholds_used"] in ("A30", "A5000"))
    out["passed"] = bool(ok)
    res["q0"] = out
    save_json(store, res)
    log(f"q0 {json.dumps(out)}")
    return ok


# ---------------------------------------------------------------- q1
def q1(ctx, P, th, res, store, L):
    """study 6 arms are reused (same references, masks, hardware, code); adds AGw (grounding during guidance only)."""
    ctl, sd = G5_CTL[0], ctx.sd
    A = E.Asc(sd, ctx.M)
    r6 = json.loads((G56 / "ground56.json").read_text())
    rec = res.setdefault("q1", dict(scenes={}))
    cases = [(s, c) for s in ("select", "test") for c in E.scenes(s)[0]]
    win = set(T.WINDOW)
    for split, cid in cases:
        r = rec["scenes"].setdefault(cid, dict(scores={}))
        if all(f"AGw|{e:g}" in r["scores"] for e in ETAS):
            continue
        if L.left("Q1") <= 0:
            rec["incomplete"] = True
            break
        sc = dev_scene(ctx, split, cid)
        man = json.loads((E.D / split / "manifest.json").read_text())["scenes"][cid]
        ref = G5.gen(ctx, ctl, man["prompt"], man["seed"], mode="record")
        r["ref_vs_study6_max"] = float(np.abs(ref - sc["y"]).max())
        _, tgt01 = G6.target(ref, sc["al"])
        od = OUT / "q1" / cid
        od.mkdir(parents=True, exist_ok=True)
        for e in ETAS:
            ctl.mode, ctl.window = "ground", win
            try:
                if cid in FIX5:
                    x, st = sample_states(sd, A, man, tgt01, e)
                    np.savez_compressed(od / f"AGw_{e:g}_states.npz", **st)
                else:
                    x, _ = T.sample(sd, A, man["prompt"], man["seed"], tgt01, e)
            finally:
                ctl.mode, ctl.window = None, set()
            x = np.asarray(x).astype(np.float64)
            Image.fromarray(x.astype(np.uint8)).save(od / f"AGw_{e:g}.jpg", quality=90)
            s = score(P, th, sc, x)
            r["scores"][f"AGw|{e:g}"] = s
            if cid in FIX5:
                for arm, gr in (("A0", None), ("AG", set(range(50)))):
                    ctl.mode, ctl.window = ("ground", gr) if gr else (None, set())
                    try:
                        _, st = sample_states(sd, A, man, tgt01, e)
                    finally:
                        ctl.mode, ctl.window = None, set()
                    np.savez_compressed(od / f"{arm}_{e:g}_states.npz", **st)
        for k, v in r6["scenes"][cid]["scores"].items():
            r["scores"].setdefault(k, v)
        vb = r6["scenes"][cid]["scores"]["C_vae"]["band_mae"]               # study 6's boundary-flag control
        for e in ETAS:
            r["scores"][f"AGw|{e:g}"]["boundary_flag"] = bool(r["scores"][f"AGw|{e:g}"]["band_mae"] > vb)
        ctl.store = {}
        save_json(store, res)
        L.tick()
        log(f"q1 {cid} AGw r {[round(r['scores'][f'AGw|{e:g}']['r'], 2) for e in ETAS]}")
    rec["thresholds"] = th
    save_json(store, res)


def sample_states(sd, A, man, tgt01, eta, keep=(34, 39, 44)):
    """target51.sample with the decoded x0 saved (uint8) at fixed steps; same arithmetic."""
    states = {}
    orig = T.step

    def step(sd_, k, t, zf, e, x0, x0_new, update):
        if k in keep:
            states[f"x0_{k}"] = A.u8(A.dec01(x0_new)).astype(np.uint8)
        return orig(sd_, k, t, zf, e, x0, x0_new, update)
    T.step = step
    try:
        x, _ = T.sample(sd, A, man["prompt"], man["seed"], tgt01, eta)
    finally:
        T.step = orig
    return x, states


# ---------------------------------------------------------------- q2
def q2(ctx, hk, P, th, res, store, L):
    tiny, _, _ = split_train()
    scenes = [load_train_scene(ctx, c) for c in tiny]
    spi = res["q0"]["h_sec_per_iter"]
    eval_s = 6 * 4 * 25 / 3600                                   # 6 checkpoints x 4 scenes x ~25 s (sample + score)
    n = int(min(200, max(10, (0.45 - eval_s) * 3600 / spi)))
    res.setdefault("q2_meta", dict(scenes=tiny, n_iter=n, sec_per_iter=spi))
    out = {}
    for task in ("whole", "bg"):
        tag = f"q2_{task}"
        if tag in res and "seconds" in res[tag]:
            pass
        else:
            train(ctx, hk, P, th, scenes, task, False, n, 5, scenes, tag, res, store, L, "Q2")
        ck = res[tag]["ckpt"]
        base = ck["0"]["summary"]
        best = max((k for k in ck if k != "0"), key=lambda k: ((ck[k]["summary"]["r_median"] or 0), -int(k)), default=None)
        b = ck[best]["summary"] if best else None
        passed = bool(b and b["coverage"] >= 3 and base["r_median"] is not None and b["r_median"] is not None
                      and b["r_median"] >= base["r_median"] + 1.0) or bool(b and b["coverage"] >= 3 and
                                                                         base["r_median"] is None and b["r_median"] >= 1.0)
        out[task] = dict(start=base, best_ckpt=best, best=b, passed=passed)
    res["q2_gate"] = dict(out, any_passed=any(v["passed"] for v in out.values()))
    save_json(store, res)
    log(f"q2 gate {json.dumps(res['q2_gate'])}")


# ---------------------------------------------------------------- q3
def q3(ctx, hk, P, th, res, store, L):
    _, tr, va = split_train()
    scenes = [load_train_scene(ctx, c) for c in tr]
    vscenes = [load_train_scene(ctx, c, need_z=False) for c in va]
    spi = res["q0"]["h_sec_per_iter"]
    eval_s = 9 * 8 * 25 / 3600
    n = int(min(1000, max(20, (1.25 - eval_s) * 3600 / spi)))
    res.setdefault("q3_meta", dict(train=tr, val=va, n_iter=n))
    for name, masked in (("A", False), ("B", True)):
        tag = f"q3_{name}"
        if not (tag in res and "seconds" in res[tag]):
            train(ctx, hk, P, th, scenes, "bg", masked, n, 8, vscenes, tag, res, store, L, "Q3")
        ck = res[tag]["ckpt"]
        sel = max((k for k in ck if k != "0"), key=lambda k: (ck[k]["summary"]["success"],
                                                              -abs((ck[k]["summary"]["r_median"] or 99) - 3), -int(k)))
        res[tag]["selected_ckpt"] = sel
    save_json(store, res)


# ---------------------------------------------------------------- q4
def select_c(ctx, hk, P, th, vscenes, v, masked, na=None, gamma=0.0, steps=None):
    rows = {}
    for c in CGRID:
        ss = [score(P, th, sc, sample(ctx, hk, sc["prompt"], sc["seed"], v, sc["mask"] if masked else None, c, na,
                                      gamma * c, steps)) for sc in vscenes]
        rows[str(c)] = summ(ss)
    best = max(CGRID, key=lambda c: (rows[str(c)]["success"], -abs((rows[str(c)]["r_median"] or 99) - 3), -abs(math.log(c))))
    return best, rows


def q4(ctx, hk, P, th, res, store, L):
    _, _, va = split_train()
    vscenes = [load_train_scene(ctx, c, need_z=False) for c in va]
    d = ctx.dirs["mid"].float().to(E.DEV)
    ivs = {"E": (d, False), "EM": (d, True)}
    for name in ("A", "B"):
        tag = f"q3_{name}"
        if tag in res and res[tag].get("selected_ckpt"):
            ivs[name] = (torch.load(OUT / tag / f"v_{int(res[tag]['selected_ckpt']):04d}.pt").to(E.DEV), name == "B")
    for name in list(ivs):
        v, mk = ivs[name]
        rnd = C.seeded_random_direction(v.numel(), 777).float().to(E.DEV)
        ivs[f"R{name}"] = (rnd / rnd.norm() * v.norm(), mk)
    rec = res.setdefault("q4", dict(selected_c={}, val_rows={}, scenes={}))
    for name, (v, mk) in ivs.items():
        if name in rec["selected_c"]:
            continue
        if name.startswith("R"):
            rec["selected_c"][name] = None                       # random controls use their counterpart's grid
            continue
        c, rows = select_c(ctx, hk, P, th, vscenes, v, mk)
        rec["selected_c"][name], rec["val_rows"][name] = c, rows
        save_json(store, res)
        log(f"q4 {name} validation-selected c {c}")
    for name in ("NARFM", "NARFM_M"):                              # round-48 configuration, all steps, NA term
        if name not in rec["selected_c"]:
            rec["selected_c"][name] = 1.0
    arms = []
    for name, (v, mk) in ivs.items():
        cs = rec["selected_c"][name] if not name.startswith("R") else rec["selected_c"][name[1:]]
        for f in (0.5, 1.0, 2.0):
            arms.append((f"{name}|c{cs * f:g}", v, mk, cs * f, None, 0.0, None))
    for name, mk in (("NARFM", False), ("NARFM_M", True)):
        for m in (1.0, 2.0):
            arms.append((f"{name}|m{m:g}", d, mk, 1.0, ctx.na, ctx.g0 * m, list(range(50))))
    rec["arms"] = [a[0] for a in arms]
    cases = [(s, c) for s in ("select", "test") for c in E.scenes(s)[0]]
    for split, cid in cases:
        r = rec["scenes"].setdefault(cid, dict(scores={}))
        sc = dev_scene(ctx, split, cid)
        od = OUT / "q4" / cid
        od.mkdir(parents=True, exist_ok=True)
        for name, v, mk, c, na, gamma, steps in arms:
            if name in r["scores"]:
                continue
            if L.left("Q4") <= 0:
                rec["incomplete"] = True
                save_json(store, res)
                return
            s_ = S * (2.0 if name.startswith("NARFM") and name.endswith("m2") else 1.0)   # NA-RFM m: s and gamma scale
            x = sample(ctx, hk, sc["prompt"], sc["seed"], v, sc["mask"] if mk else None, c, na, gamma, steps, s_)
            Image.fromarray(x.astype(np.uint8)).save(od / f"{name.replace('|', '_')}.jpg", quality=90)
            r["scores"][name] = score(P, th, sc, x)
        save_json(store, res)
        L.tick()
        log(f"q4 {cid} done ({len(r['scores'])} arms)")
    rec["incomplete"] = False
    save_json(store, res)
    # optional: grounding (Wall) on the new intervention chosen on VALIDATION scenes (never on development results)
    new = [n for n in ("A", "B") if n in ivs]
    if not new or L.left("Q4") < 0.25:
        rec["grounded_new"] = dict(run=False, why="no learned intervention" if not new else "time")
        save_json(store, res)
        return
    best = max(new, key=lambda n: (rec["val_rows"][n][str(rec["selected_c"][n])]["success"],
                                   -abs((rec["val_rows"][n][str(rec["selected_c"][n])]["r_median"] or 99) - 3)))
    v, mk = ivs[best]
    c = rec["selected_c"][best]
    name = f"G+{best}|c{c:g}"
    rec["grounded_new"] = dict(run=True, arm=name, chosen_on="validation")
    ctl = G5_CTL[0]
    for split, cid in cases:
        r = rec["scenes"][cid]
        if name in r["scores"]:
            continue
        if L.left("Q4") <= 0:
            rec["grounded_new"]["incomplete"] = True
            break
        sc = dev_scene(ctx, split, cid)
        G5.gen(ctx, ctl, sc["prompt"], sc["seed"], mode="record")
        ctl.mode, ctl.window = "ground", set(range(50))
        try:
            x = sample(ctx, hk, sc["prompt"], sc["seed"], v, sc["mask"] if mk else None, c)
        finally:
            ctl.mode, ctl.window = None, set()
            ctl.store = {}
        Image.fromarray(x.astype(np.uint8)).save(OUT / "q4" / cid / f"{name.replace('|', '_')}.jpg", quality=90)
        r["scores"][name] = score(P, th, sc, x)
        save_json(store, res)
        L.tick()
    save_json(store, res)


G5_CTL = [None]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stages = os.environ.get("STAGES", "q0,q1,q2").split(",")
    L = N.Ledger()
    store = OUT / "steer57.json"
    res = json.loads(store.read_text()) if store.exists() else {}
    r6 = json.loads((G56 / "ground56.json").read_text())
    th = r6["thresholds"]
    res["study6_validation"] = {k: r6["validation"].get(k) for k in ("thresholds_used", "a30_failed", "a5000_failed")}
    res["thresholds"] = th
    ctx = N.Ctx()
    sd = ctx.sd
    P = Pm.Pres(E.Asc(sd, ctx.M), ctx.M)
    G5_CTL[0] = G5.install(sd)
    hk = VHook(sd, ctx.dirs["mid"].float().to(E.DEV))
    res.setdefault("skipped", [])
    for st in stages:
        L.stage = st.upper()
        t0 = time.time()
        if st != "q0" and not res.get("q0", {}).get("passed") and st in ("q2", "q3"):
            res["skipped"].append(dict(stage=st, why="q0 checks failed"))
            continue
        if st == "q3" and not res.get("q2_gate", {}).get("any_passed"):
            res["skipped"].append(dict(stage=st, why="q2 gate not passed"))
            save_json(store, res)
            continue
        try:
            if st == "q0":
                if "q0" not in res:
                    q0(ctx, hk, P, th, res, store, L)
            elif st == "q1":
                q1(ctx, P, th, res, store, L)
            elif st == "q2":
                if "q2_gate" not in res:
                    q2(ctx, hk, P, th, res, store, L)
            elif st == "q3":
                q3(ctx, hk, P, th, res, store, L)
            elif st == "q4":
                q4(ctx, hk, P, th, res, store, L)
        except Exception as ex:                                  # a failed stage is recorded; later stages still run
            traceback.print_exc()
            res["skipped"].append(dict(stage=st, why=f"crashed: {type(ex).__name__}: {ex}"))
        res.setdefault("timing", {})[st] = time.time() - t0
        res.setdefault("peak_gb", {})[st] = torch.cuda.max_memory_allocated() / 2 ** 30
        save_json(store, res)
        L.tick()
        log(f"stage {st} finished in {time.time() - t0:.0f} s")
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
