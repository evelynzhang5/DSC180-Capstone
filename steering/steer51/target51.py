"""Study 3 F: explicit-target guidance diagnostic (README F; plan frozen before any output of this script).

Question: when the objective explicitly specifies the desired image change, can diffusion follow it without redrawing
the scene?

Per scene (select split for the strength choice, test split for the report):
  reference y  = the stored unsteered SD final image (outputs/steer51/d/{split}/scenes/<id>/final.png) + its masks
  target       = q8( alpha * y + (1 - alpha) * disk_sub(y, 3) )        (known 3 px background blur, subject kept)
  guidance     = at each step k in WINDOW: x0 <- x0 - eta*||x0|| * g/||g||, ITERS times, g = grad of
                 mean((decode(x0) - target)^2) w.r.t. the x0 latent; then the usual DDIM update from the edited x0
  arms         = none (eta 0) and three strengths; steps after WINDOW are unguided (persistence)
  measured     = final image and the decoded x0 at the last guided step, both with eval51's measurement against y

MODE=smoke|select|test (default: smoke, then select, then test in one session).
UPDATE=recompute (F, first run: the DDIM step uses eps recomputed from the edited x0 and the unchanged latent; only
       5-13% of an x0 edit reaches z_{t-1}; kept for the record)
UPDATE=tfg       (F2, the correction: upstream TFG's x0-guidance form, x_prev = DDIM(z_t, eps) + sqrt(abar_prev) * Delta0,
       Training-Free-Guidance/methods/tfg.py line 129; outputs in d/target_tfg/, ledger stage Ftarget2)
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/steer51/target51.py
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval51 as E    # noqa: E402
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402
import ops51 as O     # noqa: E402

N, C = E.N, E.C
UPDATE = os.environ.get("UPDATE", "recompute")
assert UPDATE in ("recompute", "tfg"), UPDATE
N.CAP, N.CAP_TOTAL = dict(N.CAP, Ddiag=0.2, Ftarget=0.6, Ftarget2=0.5), N.CAP_TOTAL + 1.3
STAGE = "Ftarget" if UPDATE == "recompute" else "Ftarget2"
FO = E.D / ("target" if UPDATE == "recompute" else "target_tfg")
MODES = os.environ.get("MODE", "smoke,select,test").split(",")
T_BLUR = 3.0
WINDOW = list(range(34, 45))                     # guided steps 34-44; steps 45-49 unguided
ITERS = 5
ARMS = {"none": 0.0, "g1": 0.001, "g2": 0.003, "g3": 0.009}   # per-iteration step, fraction of ||x0 latent||
TOL = max(1.33, 0.2 * T_BLUR)


def log(msg):
    C.log(f"[target51] {msg}")


def u8(a):
    return np.asarray(a).astype(np.uint8)


def target_of(y_u8, al):
    y = torch.from_numpy(y_u8).permute(2, 0, 1).float().to(E.DEV)
    return O.q8(E.comp(al, y, O.disk_sub(y, T_BLUR)))          # (3,H,W) in [0,255]


def a_prev(sd, k):
    """abar at the DDIM step's previous timestep, exactly as diffusers' DDIMScheduler.step chooses it."""
    t = int(sd.ts[k])
    pt = t - sd.sched.config.num_train_timesteps // sd.sched.num_inference_steps
    return float(sd.sched.alphas_cumprod[pt]) if pt >= 0 else float(sd.sched.final_alpha_cumprod)


def step(sd, k, t, zf, e, x0, x0_new, update):
    """One DDIM (eta 0) step from z_t with the model eps e, clean estimate x0 and edited estimate x0_new (fp32 out)."""
    a = sd.alpha_at(k)
    if update == "recompute":
        e2 = (zf - a ** 0.5 * x0_new) / (1 - a) ** 0.5
        return sd.sched.step(e2, t, zf).prev_sample
    e0 = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5               # = eps up to round-off; the stored references' arithmetic
    base = sd.sched.step(e0, t, zf).prev_sample                # DDIM(z_t, eps) from the unedited x0 (bitwise reference)
    return base + a_prev(sd, k) ** 0.5 * (x0_new - x0)       # upstream TFG: x_prev += Delta_0 * sqrt(abar_prev)


@torch.no_grad()
def sample(sd, A, prompt, seed, tgt01, eta, update=None, stop_at=None, edit=None):
    """night-50 / gen51 sampling arithmetic; guidance edits x0 inside WINDOW. Returns final u8 and x0 at WINDOW end.
    stop_at=k: return (z_k, e_k, x0_k) before the step at k instead (propagation probe).
    edit=(k, x0_new): replace x0 by x0_new at step k only, no guidance (survival probe)."""
    update = update or UPDATE
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    xend = None
    for k, t in enumerate(sd.ts):
        out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + C.CFG * (ec - eu)
        a = sd.alpha_at(k)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        if stop_at == k:
            return zf, e, x0, t
        x0_orig = x0
        if edit is not None and k == edit[0]:
            x0 = edit[1]
        if eta > 0 and k in WINDOW:
            lr = eta * float(x0.norm())
            for _ in range(ITERS):
                with torch.enable_grad():
                    xx = x0.detach().requires_grad_(True)
                    loss = ((A.dec01(xx) - tgt01) ** 2).mean()
                    g, = torch.autograd.grad(loss, xx)
                x0 = x0 - lr * g / (g.norm() + 1e-20)
        if k == WINDOW[-1]:
            xend = A.u8(A.dec01(x0))
        z = step(sd, k, t, zf, e, x0_orig, x0, update).to(sd.dt)
    return sd.to_uint8(z), xend


def classify(f, x):
    ok = f["measurable"] and f["on_target"] and f["preserved"] and f["structure"]
    if ok:
        return "success"
    if not f["measurable"]:
        return "unmeasurable"
    if f["on_target"]:
        return "content_change"                  # blur reached but subject / background structure not preserved
    if x["measurable"] and x["on_target"]:
        return "transient"                       # on target at the end of guidance, lost by the final image
    return "not_reached"


def run_split(split, arms, L, A, sd, store):
    cids, bad = E.scenes(split)
    man = json.loads((E.D / split / "manifest.json").read_text())["scenes"]
    res = json.loads(store.read_text()) if store.exists() else dict(split=split, scenes=cids, excluded=bad, cases=[])
    done = {(c["case"], c["arm"]) for c in res["cases"]}
    for cid in cids:
        d, R, al, _ = E.load_scene(split, cid)
        y = np.asarray(Image.open(d / "final.png").convert("RGB"))
        tgt = target_of(y, al)
        tgt01 = (tgt / 255)[None]
        tgt_u8 = tgt.permute(1, 2, 0).cpu().numpy()
        od = FO / split / cid
        od.mkdir(parents=True, exist_ok=True)
        if not (od / "target.png").exists():
            Image.fromarray(u8(tgt_u8)).save(od / "target.png")
        bg, sj = R["background"].astype(bool), R["subject"].astype(bool)
        for arm in arms:
            if (cid, arm) in done:
                continue
            if L.left(STAGE) <= 0:
                log("budget reached; remaining cases recorded as incomplete")
                res["incomplete"] = True
                store.write_text(json.dumps(res, indent=1, default=float))
                return res
            t0 = time.time()
            fin, xend = sample(sd, A, man[cid]["prompt"], man[cid]["seed"], tgt01, ARMS[arm])
            Image.fromarray(u8(fin)).save(od / f"{arm}_final.png")
            Image.fromarray(u8(xend)).save(od / f"{arm}_xend.png")
            yf = y.astype(np.float64)
            f = A.measure(yf, np.asarray(fin).astype(np.float64), R, T_BLUR, float("nan"))
            x = A.measure(yf, np.asarray(xend).astype(np.float64), R, T_BLUR, float("nan"))
            fl, tl, yl = (np.asarray(v).astype(np.float64) for v in (fin, tgt_u8, y))
            c = dict(case=cid, arm=arm, eta=ARMS[arm], final=f, xend=x,
                     mae_to_target_bg=float(np.abs(fl - tl)[bg].mean()),
                     mae_to_target_subj=float(np.abs(fl - tl)[sj].mean()),
                     mae_ref_to_target_bg=float(np.abs(yl - tl)[bg].mean()),
                     mae_to_ref_subj=float(np.abs(fl - yl)[sj].mean()),
                     seconds=time.time() - t0)
            if arm == "none":
                c["none_vs_stored_mean_abs"] = float(np.abs(fl - yl).mean())
            c["outcome"] = classify(f, x)
            res["cases"].append(c)
            store.write_text(json.dumps(res, indent=1, default=float))
            L.tick()
            log(f"{split} {cid} {arm}: final r {f['r']:.2f} xend r {x['r']:.2f} dino {f['dino_subj']:.3f} "
                f"-> {c['outcome']} ({c['seconds']:.0f} s; {L.total():.2f} GPU-h)")
    res["incomplete"] = False
    store.write_text(json.dumps(res, indent=1, default=float))
    return res


def summarise(res):
    out = {}
    for arm in sorted({c["arm"] for c in res["cases"]}):
        cs = [c for c in res["cases"] if c["arm"] == arm]
        r = np.array([c["final"]["r"] for c in cs], float)
        xr = np.array([c["xend"]["r"] for c in cs], float)
        out[arm] = dict(n=len(cs), success=float(np.mean([c["outcome"] == "success" for c in cs])),
                        outcomes={k: sum(c["outcome"] == k for c in cs) for k in
                                  ("success", "transient", "content_change", "not_reached", "unmeasurable")},
                        final_r_median=float(np.nanmedian(r)) if np.isfinite(r).any() else None,
                        xend_r_median=float(np.nanmedian(xr)) if np.isfinite(xr).any() else None,
                        abs_err_median=float(np.nanmedian(np.abs(r - T_BLUR))) if np.isfinite(r).any() else None,
                        dino_subj_median=float(np.median([c["final"]["dino_subj"] for c in cs])),
                        mae_to_target_bg_median=float(np.median([c["mae_to_target_bg"] for c in cs])),
                        mae_ref_to_target_bg_median=float(np.median([c["mae_ref_to_target_bg"] for c in cs])))
    return out


PROBE_K = [34, 39, 44]


def propagation_checks(sd, A, L):
    """(1) algebra: DDIMScheduler.step == sqrt(abar_prev) x0 + sqrt(1 - abar_prev) eps, with a_prev() as used;
    (2) one-step propagation: a known latent edit delta (seeded random, 1% of ||x0||) at step k, coefficient
        <z_prev(edit) - z_prev(no edit), delta> / ||delta||^2, both update forms, vs the analytic value;
    (3) survival (diagnostic, reported only): x0 replaced by the VAE encoding of the target at step k only, then
        unguided to the end; final r and background MAE to the target, both forms.
    Train-split scenes only (t01a-t03a, the first three eligible)."""
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]
    cids = [c for c in sorted(man) if man[c]["subj_area"] >= 0.005 and man[c]["bg_area"] >= 0.02][:3]
    out = dict(algebra=[], propagation=[], survival=[])
    ok = True
    for cid in cids:
        m = man[cid]
        d = E.D / "scenes" / cid
        R = N.Mx.load_regions(d / "regions.npz")
        al = torch.from_numpy(N.Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
        y = np.asarray(Image.open(d / "final.png").convert("RGB"))
        tgt = target_of(y, al)
        tgt_lat = A.encode(tgt).float()
        tl = tgt.permute(1, 2, 0).cpu().numpy().astype(np.float64)
        bg = R["background"].astype(bool)
        for k in PROBE_K:
            zf, e, x0, t = sample(sd, A, m["prompt"], m["seed"], None, 0.0, stop_at=k)
            ap, a = a_prev(sd, k), sd.alpha_at(k)
            manual = ap ** 0.5 * x0 + (1 - ap) ** 0.5 * e
            err = float((sd.sched.step(e, t, zf).prev_sample - manual).abs().max())
            out["algebra"].append(dict(case=cid, k=k, max_abs=err, scale=float(manual.abs().max())))
            ok &= err <= 1e-3 * float(manual.abs().max())
            g = torch.Generator(device="cpu").manual_seed(k)
            delta = torch.randn(x0.shape, generator=g).to(x0.device)
            delta = delta / delta.norm() * 0.01 * x0.norm()
            for upd in ("recompute", "tfg"):
                dz = step(sd, k, t, zf, e, x0, x0 + delta, upd) - step(sd, k, t, zf, e, x0, x0, upd)
                c = float((dz * delta).sum() / (delta * delta).sum())
                ana = ap ** 0.5 - a ** 0.5 * ((1 - ap) / (1 - a)) ** 0.5 if upd == "recompute" else ap ** 0.5
                out["propagation"].append(dict(case=cid, k=k, update=upd, coef=c, analytic=ana))
                ok &= abs(c - ana) <= 0.01
                fin, _ = sample(sd, A, m["prompt"], m["seed"], None, 0.0, update=upd, edit=(k, tgt_lat))
                f = A.measure(y.astype(np.float64), fin.astype(np.float64), R, T_BLUR, float("nan"))
                out["survival"].append(dict(case=cid, k=k, update=upd, final_r=f["r"], dino_subj=f["dino_subj"],
                                            mae_to_target_bg=float(np.abs(fin.astype(np.float64) - tl)[bg].mean()),
                                            mae_ref_to_target_bg=float(np.abs(y.astype(np.float64) - tl)[bg].mean())))
        L.tick()
        log(f"probe {cid}: {json.dumps([p for p in out['propagation'] if p['case'] == cid])}")
    out["algebra_ok"] = bool(ok)
    log(f"probe survival {json.dumps(out['survival'])}")
    return out


def main():
    FO.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    L.stage = STAGE
    rn = N.RN.Ctx()
    sd = rn.sd
    A = E.Asc(sd, rn.M)
    if "smoke" in MODES and not (FO / "smoke.json").exists():
        # one train-split scene (never used for evaluation here): regression of the none arm + timing of one guided arm
        cid = sorted(json.loads((E.D / "manifest.json").read_text())["scenes"])[0]
        man = json.loads((E.D / "manifest.json").read_text())["scenes"][cid]
        d = E.D / "scenes" / cid
        R = N.Mx.load_regions(d / "regions.npz")
        al = torch.from_numpy(N.Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
        y = np.asarray(Image.open(d / "final.png").convert("RGB"))
        tgt01 = (target_of(y, al) / 255)[None]
        t0 = time.time()
        fin0, _ = sample(sd, A, man["prompt"], man["seed"], tgt01, 0.0)
        t1 = time.time()
        fin2, x2 = sample(sd, A, man["prompt"], man["seed"], tgt01, ARMS["g2"])
        t2 = time.time()
        sm = dict(case=cid, none_vs_stored_mean_abs=float(np.abs(fin0.astype(float) - y).mean()),
                  none_vs_stored_max=float(np.abs(fin0.astype(float) - y).max()), s_none=t1 - t0, s_g2=t2 - t1,
                  g2_changed_mean_abs=float(np.abs(fin2.astype(float) - y).mean()))
        (FO / "smoke.json").write_text(json.dumps(sm, indent=1))
        L.tick()
        log(f"smoke {json.dumps(sm)}")
        if sm["none_vs_stored_mean_abs"] > 0.5:
            raise SystemExit("smoke: the unguided arm does not reproduce the stored reference")
        if UPDATE == "tfg":
            pc = propagation_checks(sd, A, L)
            sm.update(pc)
            (FO / "smoke.json").write_text(json.dumps(sm, indent=1))
            if not pc["algebra_ok"]:
                (FO / "smoke.json").rename(FO / "smoke_failed.json")
                raise SystemExit("smoke: propagation / algebra check failed")
    if "select" in MODES:
        sel_p = FO / "selection.json"
        if not sel_p.exists():
            res = run_split("select", list(ARMS), L, A, sd, FO / "select.json")
            if res.get("incomplete"):
                return
            s = summarise(res)
            g = {k: v for k, v in s.items() if k != "none"}
            best = sorted(g, key=lambda k: (-g[k]["success"], g[k]["abs_err_median"]
                                            if g[k]["abs_err_median"] is not None else 1e9))[0]
            sel_p.write_text(json.dumps(dict(summary=s, selected=best, rule="max select success; tie -> min median "
                                             "|r - 3| of the final image"), indent=1))
            log(f"select summary {json.dumps(s)}; SELECTED {best}")
    if "test" in MODES:
        best = json.loads((FO / "selection.json").read_text())["selected"]
        res = run_split("test", ["none", best], L, A, sd, FO / "test.json")
        res["summary"] = summarise(res)
        res["selected"] = best
        (FO / "test.json").write_text(json.dumps(res, indent=1, default=float))
        log(f"test summary {json.dumps(res['summary'])}")
    L.tick()
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
