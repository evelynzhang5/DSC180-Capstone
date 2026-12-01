"""Study 6: explicit-target guidance with and without grounded self-attention (README; frozen before any output).

Stages: 1 implementation checks (t01a, t01b, t02a); 2 threshold validation on A5000 controls (pres52's G1 suite on the
63 eligible train scenes); 3 main run on the 21 development scenes. Each stage must pass before the next.
Reuses ground55 (GroundProc, install, gen) and target51 (target_of, sample) unchanged.
usage (repo root, A5000 pod):  P48_OUT=outputs/pareto48L python steering/ground56/ground56.py
"""
import json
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
sys.path.insert(0, str(REPO / "steering" / "ground55"))
sys.path.insert(0, str(REPO / "steering" / "steer51"))
import ground55 as G5  # noqa: E402
import prompts51       # noqa: E402
import numpy as np     # noqa: E402
import torch           # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_dilation, binary_erosion  # noqa: E402

T, Pm, E, N = G5.T, G5.Pm, G5.E, G5.N
Mx = E.Mx
OUT = REPO / "outputs" / "ground56"
N.OUT = OUT
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(C56=0.5, G56=1.0), 1.5, 0.0
G55 = REPO / "outputs" / "ground55"
ETAS = (0.009, 0.018, 0.036)
ALL = set(range(50))
assert T.UPDATE == "tfg" and T.WINDOW == list(range(34, 45)) and T.ITERS == 5


def log(msg):
    N.C.log(f"[ground56] {msg}")


def u8(x):
    return np.asarray(x).astype(np.float64)


def guided(sd, A, ctl, man, tgt01, eta, ground):
    ctl.mode, ctl.window = ("ground", ALL) if ground else (None, set())
    try:
        x, _ = T.sample(sd, A, man["prompt"], man["seed"], tgt01, eta)
    finally:
        ctl.mode, ctl.window = None, set()
    return u8(x)


def target(y, al):
    tgt = T.target_of(np.ascontiguousarray(y.astype(np.uint8)), al)
    return tgt, (tgt / 255)[None]


def verdict(s, th):
    s["subject_ok"] = bool(s["int_dino"] >= th["int_dino"]["lo"] and th["int_hf"]["lo"] <= s["int_hf"] <= th["int_hf"]["hi"]
                           and s["int_ssim"] >= th["int_ssim"]["lo"])
    s["bg_ok"] = bool(s["bg_struct"] >= th["bg_struct"]["lo"])
    return s


# ---------------------------------------------------------------- stage 1
def checks(ctx, A, ctl):
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]
    out = []
    for cid in ("t01a", "t01b", "t02a"):
        m = man[cid]
        a = G5.gen(ctx, ctl, m["prompt"], m["seed"])
        b = G5.gen(ctx, ctl, m["prompt"], m["seed"], mode="record")
        R = Mx.load_regions(E.D / "scenes" / cid / "regions.npz")
        al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
        _, t01 = target(a, al)
        g0 = guided(ctx.sd, A, ctl, m, t01, 0.0, False)
        sg = guided(ctx.sd, A, ctl, m, t01, 0.0, True)
        gp = guided(ctx.sd, A, ctl, m, t01, ETAS[0], False)
        ctl_state = dict(ctx.sd.unet.attn_processors)
        ctx.sd.unet.set_attn_processor(dict(ctl.orig_procs))        # processors removed: plain guided sampler (copy: diffusers pops the dict)
        e0 = ctx.sd.eps
        ctx.sd.eps = ctl.orig_eps
        try:
            gn1 = guided(ctx.sd, A, ctl, m, t01, ETAS[0], False)
            gn2 = guided(ctx.sd, A, ctl, m, t01, ETAS[0], False)
        finally:
            ctx.sd.unet.set_attn_processor(dict(ctl_state))
            ctx.sd.eps = e0
        out.append(dict(case=cid, record_vs_off_max=float(np.abs(b - a).max()),
                        eta0_vs_ref_max=float(np.abs(g0 - a).max()),
                        selfground_mean=float(np.abs(sg - a).mean()), selfground_max=float(np.abs(sg - a).max()),
                        procs_vs_plain_guided_mean=float(np.abs(gp - gn1).mean()),
                        procs_vs_plain_guided_max=float(np.abs(gp - gn1).max()),
                        guided_noise_mean=float(np.abs(gn1 - gn2).mean()), guided_noise_max=float(np.abs(gn1 - gn2).max())))
    ok = all(c["record_vs_off_max"] == 0 and c["eta0_vs_ref_max"] == 0 and c["selfground_mean"] <= 0.5
             and c["procs_vs_plain_guided_mean"] <= 0.5 for c in out)
    return out, ok


# ---------------------------------------------------------------- stage 2
def validate(ctx, A, P, ctl, res, store, L):
    """pres52 G1 suite on A5000 regenerations of the 63 eligible train scenes; frozen comparison rule (README)."""
    V = res.setdefault("validation", dict(cases=[]))
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]
    ids = sorted(c for c, v in man.items() if v["subj_area"] >= 0.005 and v["bg_area"] >= 0.02)
    calib, check = ids[:31], ids[31:]
    nouns = {c: n for c, _, n, _ in prompts51.cases("train")}
    vd = OUT / "val"
    vd.mkdir(parents=True, exist_ok=True)
    refs = {}
    for cid in sorted(set(ids) | {c[:-1] + ("b" if c.endswith("a") else "a") for c in ids}):
        p = vd / f"{cid}.png"
        if not p.exists():
            Image.fromarray(G5.gen(ctx, ctl, man[cid]["prompt"], man[cid]["seed"]).astype(np.uint8)).save(p)
        refs[cid] = np.asarray(Image.open(p).convert("RGB")).astype(np.float64)
    L.tick()
    done = {(c["case"], c["kind"]) for c in V["cases"]}
    rng = random.Random(0)
    for i, cid in enumerate(ids):
        y = refs[cid]
        rp = vd / f"{cid}_regions.npz"
        if rp.exists():
            R = Mx.load_regions(rp)
        else:
            R = Mx.regions(ctx.M, y, nouns[cid])
            Mx.save_regions(rp, R)
        al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
        yo = refs[cid[:-1] + ("b" if cid.endswith("a") else "a")]
        yd = refs[ids[(i + 7) % len(ids)]]
        s = R["subject"].astype(bool)
        inner = binary_erosion(s, iterations=8)
        n2 = Pm.post(P, y, al, 3.0)
        variants = {"N1_identity": y, "N2_blur1.5": Pm.post(P, y, al, 1.5), "N2_blur3": n2,
                    "N2_blur4.5": Pm.post(P, y, al, 4.5), "N3_jpeg85": Pm.jpeg(n2), "N4_vae_ref": Pm.vae_rt(A, y),
                    "N4_vae_blur3": Pm.vae_rt(A, n2)}
        for rs in (1.0, 2.0):
            sb = Pm.post(P, y, torch.zeros_like(al), rs)
            v = y.copy()
            v[inner] = sb[inner]
            variants[f"P1_soften{rs:g}"] = v
        v = y.copy()
        v[s] = yo[s]
        variants["P2_subject_swap"] = v
        bg = R["background"].astype(bool) & ~binary_dilation(s, iterations=8)
        cand = [(yy, xx) for yy in range(0, 448, 32) for xx in range(0, 448, 32) if bg[yy:yy + 64, xx:xx + 64].all()]
        if len(cand) >= 4:
            v = n2.copy()
            for (yy, xx) in rng.sample(cand, 4):
                v[yy:yy + 64, xx:xx + 64] = yd[yy:yy + 64, xx:xx + 64]
            variants["P3_bg_tiles"] = v
        for kind, x in variants.items():
            if (cid, kind) in done:
                continue
            V["cases"].append(dict(case=cid, kind=kind, split="calib" if cid in calib else "check", **P.score(y, x, R, al)))
        store.write_text(json.dumps(res, indent=1, default=float))
        if L.left("C56") <= 0:
            raise SystemExit("validation budget reached before completion")
    L.tick()
    g1 = json.loads((E.D / "pres" / "pres.json").read_text())
    th30, g1sum = g1["thresholds"], g1["check_summary"]

    def compare(th):
        rates, bad = {}, []
        for kind in sorted({c["kind"] for c in V["cases"]}):
            cs = [verdict(dict(c), th) for c in V["cases"] if c["kind"] == kind and c["split"] == "check"]
            r = dict(n=len(cs), subject_ok=float(np.mean([c["subject_ok"] for c in cs])),
                     bg_ok=float(np.mean([c["bg_ok"] for c in cs])))
            rates[kind] = r
            g = g1sum.get(kind)
            if g is None:
                continue
            if kind[0] == "N" and (r["subject_ok"] < g["subject_ok"] - 0.10 or r["bg_ok"] < g["bg_ok"] - 0.10):
                bad.append(kind)
            if kind[:2] in ("P1", "P2") and r["subject_ok"] > g["subject_ok"] + 0.10:
                bad.append(kind)
            if kind[:2] == "P3" and r["bg_ok"] > g["bg_ok"] + 0.10:
                bad.append(kind)
        return rates, bad

    rates, bad = compare(th30)
    V.update(a30_rates=rates, a30_failed=bad, g1_rates=g1sum)
    if not bad:
        V.update(thresholds_used="A30", thresholds=th30)
        return th30
    cal = [c for c in V["cases"] if c["split"] == "calib" and c["kind"][0] == "N"]
    th = {}
    for m in Pm.METRICS:
        v = np.array([c[m] for c in cal], float)
        th[m] = dict(lo=float(np.percentile(v[np.isfinite(v)], 1)))
    hv = np.array([c["int_hf"] for c in cal], float)
    th["int_hf"]["hi"] = float(np.percentile(hv[np.isfinite(hv)], 99))
    rates5, bad5 = compare(th)
    V.update(a5000_thresholds=th, a5000_rates=rates5, a5000_failed=bad5)
    if bad5:
        V.update(thresholds_used=None)
        store.write_text(json.dumps(res, indent=1, default=float))
        raise SystemExit(f"threshold validation failed with A30 ({bad}) and recalibrated A5000 ({bad5}) thresholds")
    V.update(thresholds_used="A5000", thresholds=th)
    return th


# ---------------------------------------------------------------- stage 3
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    store = OUT / "ground56.json"
    res = json.loads(store.read_text()) if store.exists() else dict(scenes={})
    ctx = N.Ctx()
    sd = ctx.sd
    A = E.Asc(sd, ctx.M)
    P = Pm.Pres(A, ctx.M)
    procs0, eps0 = dict(sd.unet.attn_processors), sd.eps
    ctl = G5.install(sd)
    ctl.orig_procs, ctl.orig_eps = procs0, eps0
    res["gpu"] = torch.cuda.get_device_name(0)
    L.stage = "C56"
    if "checks" not in res:
        ch, ok = checks(ctx, A, ctl)
        res["checks"], res["checks_passed"] = ch, ok
        store.write_text(json.dumps(res, indent=1, default=float))
        L.tick()
        log(f"checks {json.dumps(ch)} passed={ok}")
        if not ok:
            raise SystemExit("implementation checks failed")
    if "thresholds" not in res:
        th = validate(ctx, A, P, ctl, res, store, L)
        res["thresholds"] = th
        store.write_text(json.dumps(res, indent=1, default=float))
        log(f"validation: thresholds {res['validation']['thresholds_used']}; A30 failed kinds "
            f"{res['validation']['a30_failed']}")
    th = res["thresholds"]
    L.stage = "G56"
    cases = [(s, c) for s in ("select", "test") for c in E.scenes(s)[0]]
    assert len(cases) == 21
    names = ["G|Wall"] + [f"{a}|{e:g}" for e in ETAS for a in ("A0", "AG", "A2")] + ["A3", "C_vae"]
    for i, (split, cid) in enumerate(cases):
        rec = res["scenes"].setdefault(cid, dict(split=split, scores={}))
        if all(n in rec["scores"] for n in names):
            continue
        if L.left("G56") <= 0:
            log("budget reached; remaining scenes recorded as incomplete")
            res["incomplete"] = True
            break
        t0 = time.time()
        man = json.loads((E.D / split / "manifest.json").read_text())["scenes"][cid]
        R = Mx.load_regions(G55 / "img" / cid / "regions.npz")      # study 5's A5000 regions, shared by all arms
        al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
        ref = G5.gen(ctx, ctl, man["prompt"], man["seed"], mode="record")
        s5 = np.asarray(Image.open(G55 / "img" / cid / "reference.jpg").convert("RGB")).astype(np.float64)
        rec["ref_vs_study5_jpg_mean"] = float(np.abs(ref - s5).mean())
        od = OUT / "img" / cid
        od.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ref.astype(np.uint8)).save(od / "reference.png")
        tgt, tgt01 = target(ref, al)
        outs, secs = {}, {}
        t1 = time.time()
        outs["G|Wall"] = G5.gen(ctx, ctl, man["prompt"], man["seed"], mode="ground", window=ALL)
        secs["G|Wall"] = time.time() - t1
        for e in ETAS:
            for a, gr in (("A0", False), ("AG", True)):
                t1 = time.time()
                outs[f"{a}|{e:g}"] = guided(sd, A, ctl, man, tgt01, e, gr)
                secs[f"{a}|{e:g}"] = time.time() - t1
            a = al.cpu().numpy()[..., None].astype(np.float64)              # anchor52.restore
            outs[f"A2|{e:g}"] = np.round(a * ref + (1 - a) * outs[f"A0|{e:g}"]).clip(0, 255)
        outs["A3"] = tgt.permute(1, 2, 0).cpu().numpy().astype(np.float64)
        outs["C_vae"] = Pm.vae_rt(A, outs["A3"])
        for name in names:
            x = outs[name]
            Image.fromarray(x.astype(np.uint8)).save(od / f"{name.replace('|', '_')}.jpg", quality=90)
            s = verdict(P.score(ref, x, R, al), th)
            s["measurable"] = bool(np.isfinite(s["r"]))
            s["on_target"] = bool(s["measurable"] and abs(s["r"] - T.T_BLUR) <= T.TOL)
            s["success"] = bool(s["on_target"] and s["subject_ok"] and s["bg_ok"])
            s["mean_abs_vs_ref"] = float(np.abs(x - ref).mean())
            s["seconds_gen"] = secs.get(name)
            rec["scores"][name] = s
        vae_band = rec["scores"]["C_vae"]["band_mae"]
        for name in names:
            rec["scores"][name]["boundary_flag"] = bool(rec["scores"][name]["band_mae"] > vae_band)
        ctl.store = {}
        torch.cuda.empty_cache()
        rec["seconds"] = time.time() - t0
        store.write_text(json.dumps(res, indent=1, default=float))
        L.tick()
        log(f"{i + 1}/21 {cid} ({rec['seconds']:.0f} s; {L.d['stage_h'].get('G56', 0):.2f} GPU-h)")
    else:
        res["incomplete"] = False
    store.write_text(json.dumps(res, indent=1, default=float))
    L.tick()
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
