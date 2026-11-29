"""Study 3 section D, step 2 sources: train-split images, masks and guided states (README D, step 2 + amendment).
Resumable per scene; one ledger (outputs/steer51/d/ledger.json, cap 2.0 GPU-h). Train split only.

Per scene (prompts51.cases("train")):
  unsteered: decoded x0 at k in UNS_K and the final image (night-50 generate arithmetic, no edits)
  masks:     round-48 region pipeline (metrics48.regions) on the unsteered final image
  guided:    round-48 TFG configuration (current predictor P, absolute target, m = 1 x tfg_m0, late window 34-49,
             2 direct iterations); the pre-guidance x0 estimate at k in GUIDED_K is saved, with its misalignment to the
             unsteered estimate at the same step (1 - DINOv2 patch similarity)
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/steer51/gen51.py
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "steer50"))
sys.path.insert(0, str(HERE))
import night50 as N   # noqa: E402
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402
import prompts51       # noqa: E402

C, Mx, tfg48 = N.C, N.Mx, N.tfg48
OUT = N.P48L.parent / "steer51" / "d"
N.OUT = OUT
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(Ddata=2.0), 2.0, 0.0
UNS_K = [10, 20, 30, 37, 40, 43, 49]
SPLIT = os.environ.get("GEN_SPLIT", "train")            # train | select | test   (README E2)
NSTEP = int(os.environ.get("GEN_STEPS", "50"))          # 50, or 100 for the test transfer set (unsteered only)
GUIDED_K = [37, 43, 49] if SPLIT == "train" else [37, 40, 43, 49]
SUB = "" if (SPLIT == "train" and NSTEP == 50) else f"{SPLIT}{'' if NSTEP == 50 else '_100'}/"
LATE = C.SCHEDULES["late"]


def log(msg):
    C.log(f"[gen51] {msg}")


def save(a, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(a).astype(np.uint8)).save(p)


def snap_index(k):
    """100-step index with exactly the 50-step timestep of index k (leading spacing, offset 1): 2k + 1."""
    return k if NSTEP == 50 else 2 * k + 1


@torch.no_grad()
def unsteered(sd, prompt, seed, d, levels):
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    want = {snap_index(k): k for k in UNS_K}
    for k, t in enumerate(sd.ts):
        out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + C.CFG * (ec - eu)
        a = sd.alpha_at(k)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        if k in want:
            save(sd.to_uint8(x0.to(sd.dt)), d / f"u{want[k]:02d}.png")
            levels[want[k]] = dict(index=k, t=int(t), sigma=sd.sigma_at(k))
        e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
        z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
    fin = sd.to_uint8(z)
    save(fin, d / "final.png")
    return fin


def guided(sd, P, m0, prompt, seed, bg, d):
    g = tfg48.make_tfg(sd, P, m0, iter_steps=2)
    g.guider.set_mask(bg)
    st = dict(inputs=[])
    o_tilde, o_step = g.tilde_get_guidance, g.guide_step
    readings = {}

    def tilde(x0, mc_eps, return_logp=False, **kw):
        out = o_tilde(x0, mc_eps, return_logp=return_logp, **kw)
        if not return_logp:
            st["inputs"].append(x0.detach().clone())
        return out

    def guide_step(x, t, *a, **kw):
        st["inputs"] = []
        out = o_step(x, t, *a, **kw)
        k = int(t)
        if st["inputs"] and k in GUIDED_K:
            pre = st["inputs"][0]
            save(sd.to_uint8(pre.to(sd.dt)), d / f"g{k:02d}.png")
            readings[k] = float(g.guider.reading(pre)[0])
        return out

    g.tilde_get_guidance, g.guide_step = tilde, guide_step
    fin, _ = sd.sample_tfg(prompt, seed, g, set(LATE))
    save(fin, d / "g_final.png")
    return readings


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    L.stage = "Ddata"
    rn = N.RN.Ctx()
    sd, M = rn.sd, rn.M
    if NSTEP != 50:
        sd.sched.set_timesteps(NSTEP)
        sd.ts = list(sd.sched.timesteps)
    P = tfg48.load_P(N.P48)
    m0 = C.jload(N.P48 / "smoke.json")["tfg_m0"]
    man_p = OUT / SUB / "manifest.json"
    man_p.parent.mkdir(parents=True, exist_ok=True)
    man = json.loads(man_p.read_text()) if man_p.exists() else dict(m0=m0, guided_k=GUIDED_K if NSTEP == 50 else [],
                                                                     uns_k=UNS_K, steps=NSTEP, split=SPLIT, scenes={})
    cases = prompts51.cases(SPLIT)
    log(f"{len(cases)} {SPLIT} scenes at {NSTEP} steps; tfg_m0 {m0}")
    for cid, prompt, noun, seed in cases:
        if cid in man["scenes"]:
            continue
        if L.left("Ddata") <= 0:
            log("budget reached; data generation incomplete")
            break
        t0 = time.time()
        d = OUT / SUB / "scenes" / cid
        levels = {}
        fin = unsteered(sd, prompt, seed, d, levels)
        R = Mx.regions(M, Mx.arr(fin), noun)
        Mx.save_regions(d / "regions.npz", R)
        rd = guided(sd, P, m0, prompt, seed, R["background"], d) if NSTEP == 50 else {}
        mis = {}
        for k in GUIDED_K:
            if NSTEP == 50 and (d / f"g{k:02d}.png").exists():
                a = np.asarray(Image.open(d / f"u{k:02d}.png").convert("RGB")).astype(np.float64)
                b = np.asarray(Image.open(d / f"g{k:02d}.png").convert("RGB")).astype(np.float64)
                pa, pb = M.dino_tokens(a)[1], M.dino_tokens(b)[1]
                mis[k] = float(1 - (pa * pb).sum(-1).mean())
        man["scenes"][cid] = dict(prompt=prompt, noun=noun, seed=seed, subj_area=R["subj_area"], bg_area=R["bg_area"],
                                  thr=R["thr"], n_tiles=len(R["tiles"]), guided_P_pre=rd, misalignment=mis, levels=levels,
                                  seconds=time.time() - t0)
        man_p.write_text(json.dumps(man, indent=1, default=float))
        L.tick()
        log(f"{cid}: subj {R['subj_area']:.3f} bg {R['bg_area']:.3f} guided P_pre {rd} misalign {mis} "
            f"({time.time() - t0:.0f} s; {L.total():.2f} GPU-h)")
    L.tick()
    n = len(man["scenes"])
    if n == len(cases):
        (OUT / SUB / "DONE").write_text(f"{n} scenes; {L.total():.2f} GPU-h\n")
    log(f"finished: {n}/{len(cases)} scenes; {L.total():.2f} GPU-h")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
