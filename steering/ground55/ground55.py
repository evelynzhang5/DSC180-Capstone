"""Study 5: NA-RFM with grounded self-attention (README; frozen before any output). Untrained adaptation of Bokeh
Diffusion's Eq. 11 on frozen SD 1.5.

Mechanism: every UNet attn1 gets GroundProc (a subclass of diffusers' AttnProcessor2_0 that calls the parent
unchanged, then optionally records or replaces conditional rows). The sampler is round 48's SD.sample, unchanged;
only SD.eps is wrapped to tell the processors the step (from t) and which batch rows are conditional (row 1 of
the CFG batch of 2; row 0 of NA-RFM's batch-1 conditional calls).
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/ground55/ground55.py
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("UPDATE", "tfg")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "steering" / "steer51"))
import target51 as T  # noqa: E402
import pres52 as Pm    # noqa: E402
import prompts51       # noqa: E402
import numpy as np     # noqa: E402
import torch           # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from diffusers.models.attention_processor import AttnProcessor2_0  # noqa: E402

E, N = T.E, T.N
C = N.C
OUT = REPO / "outputs" / "ground55"
N.OUT = OUT
# amendment 2: A30 defaults are the frozen plan (cap 1.0, Q/K on GPU, exact check 1); amendment 1's 1080 Ti
# settings were G55_CAP=2.0 G55_STORE=cpu G55_CHECK1_MEAN=2.0
CAP = float(os.environ.get("G55_CAP", "1.0"))
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(G55=CAP), CAP, 0.0
STORE = os.environ.get("G55_STORE", "gpu")
CHECK1_MEAN = float(os.environ.get("G55_CHECK1_MEAN", "0"))
# amendment 3 (A5000): regions recomputed on the same-run reference with the round-48 pipeline (metrics48.regions)
REGEN = os.environ.get("G55_REGIONS", "stored") == "regen"
WIN = {"W60": set(range(0, 30)), "Wall": set(range(0, 50))}
MS = (1.0, 2.0)
ALL = list(range(50))


def log(msg):
    C.log(f"[ground55] {msg}")


class Ctl:
    def __init__(self, sd):
        self.mode, self.k, self.rows, self.window = None, None, (), set()
        self.store = {}
        self.t2k = {int(t): k for k, t in enumerate(sd.ts)}


class GroundProc(AttnProcessor2_0):
    def __init__(self, name, ctl):
        super().__init__()
        self.name, self.ctl = name, ctl

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *a, **kw):
        out = super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, temb, *a, **kw)
        c = self.ctl
        if c.mode == "record" and hidden_states.shape[0] == 2:
            h = hidden_states[1:2]
            q, k = attn.to_q(h), attn.to_k(h)
            if STORE == "cpu":
                q, k = q.cpu().pin_memory(), k.cpu().pin_memory()
            c.store[(c.k, self.name)] = (q, k)
        elif c.mode == "ground" and c.k in c.window:
            out = out.clone()
            for r in c.rows:
                h = hidden_states[r:r + 1]
                q, kref = (x.to(h.device, non_blocking=True) for x in c.store[(c.k, self.name)])
                ke, ve = attn.to_k(h), attn.to_v(h)
                kk, vv = torch.cat([ke, kref], 1), torch.cat([ve, ve], 1)
                hd = kk.shape[-1] // attn.heads
                sp = lambda x: x.view(1, -1, attn.heads, hd).transpose(1, 2)
                o = F.scaled_dot_product_attention(sp(q), sp(kk), sp(vv), dropout_p=0.0, is_causal=False)
                o = o.transpose(1, 2).reshape(1, -1, attn.heads * hd).to(q.dtype)
                o = attn.to_out[1](attn.to_out[0](o))
                if attn.residual_connection:
                    o = o + h
                out[r:r + 1] = o / attn.rescale_output_factor
        return out


def install(sd):
    ctl = Ctl(sd)
    procs = {n: (GroundProc(n, ctl) if ".attn1." in n else p) for n, p in sd.unet.attn_processors.items()}
    sd.unet.set_attn_processor(procs)
    n1 = sum(isinstance(p, GroundProc) for p in sd.unet.attn_processors.values())
    assert n1 == 16, n1
    orig = sd.eps

    def eps(z, t, emb):
        ctl.k = ctl.t2k[int(t)]
        ctl.rows = (1,) if z.shape[0] == 2 else (0,)
        return orig(z, t, emb)
    sd.eps = eps
    return ctl


def gen(ctx, ctl, prompt, seed, narfm=None, mode=None, window=()):
    ctl.mode, ctl.window = mode, set(window)
    if mode == "record":
        ctl.store = {}
    try:
        img, _ = ctx.sd.sample(prompt, seed, narfm)
    finally:
        ctl.mode, ctl.window = None, set()
    return np.asarray(img).astype(np.float64)


def narfm_cfg(ctx, m, kind):
    d = ctx.dirs["mid"] if kind == "learned" else C.seeded_random_direction(ctx.dirs["mid"].numel(), 777)
    return dict(layer="mid", d=d.cuda(), w=C.W_HOOK, s=C.S_BASE * m, gamma=ctx.g0 * m, steps=ALL, na=ctx.na)


def checks(ctx, ctl):
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]
    out = []
    for cid in ("t01a", "t01b", "t02a"):
        m = man[cid]
        y = np.asarray(Image.open(E.D / "scenes" / cid / "final.png").convert("RGB")).astype(np.float64)
        a = gen(ctx, ctl, m["prompt"], m["seed"])
        b = gen(ctx, ctl, m["prompt"], m["seed"], mode="record")
        c = gen(ctx, ctl, m["prompt"], m["seed"], mode="ground", window=ALL)
        nf = narfm_cfg(ctx, 1.0, "learned")
        n1 = gen(ctx, ctl, m["prompt"], m["seed"], nf)
        out.append(dict(case=cid, off_vs_stored_max=float(np.abs(a - y).max()), off_vs_stored_mean=float(np.abs(a - y).mean()), record_vs_off_max=float(np.abs(b - a).max()),
                        self_ground_mean=float(np.abs(c - a).mean()), self_ground_max=float(np.abs(c - a).max()),
                        narfm_with_procs=n1))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    L.stage = "G55"
    ctx = N.Ctx()
    sd = ctx.sd
    store = OUT / "ground55.json"
    res = json.loads(store.read_text()) if store.exists() else dict(scenes={})
    th = json.loads((E.D / "pres" / "pres.json").read_text())["thresholds"]
    P = Pm.Pres(E.Asc(None, ctx.M), ctx.M)
    if "checks" not in res:
        # check 4 first, without processors: round 48's SD.sample as-is
        man = json.loads((E.D / "manifest.json").read_text())["scenes"]
        ref_n = {}
        for cid in ("t01a", "t01b", "t02a"):
            img, _ = sd.sample(man[cid]["prompt"], man[cid]["seed"], narfm_cfg(ctx, 1.0, "learned"))
            ref_n[cid] = np.asarray(img).astype(np.float64)
        ctl = install(sd)
        ch = checks(ctx, ctl)
        for c in ch:
            c["narfm_procs_vs_plain_max"] = float(np.abs(c.pop("narfm_with_procs") - ref_n[c["case"]]).max())
        c1 = (lambda c: c["off_vs_stored_max"] == 0) if CHECK1_MEAN == 0 else (lambda c: c["off_vs_stored_mean"] <= CHECK1_MEAN)
        ok = all(c1(c) and c["record_vs_off_max"] == 0 and c["self_ground_mean"] <= 0.5
                 and c["narfm_procs_vs_plain_max"] == 0 for c in ch)
        res["checks"], res["checks_passed"] = ch, ok
        store.write_text(json.dumps(res, indent=1, default=float))
        L.tick()
        log(f"checks {json.dumps(ch)} passed={ok}")
        if not ok:
            raise SystemExit("implementation checks failed")
    else:
        ctl = install(sd)
    cases = [(s, c) for s in ("select", "test") for c in E.scenes(s)[0]]
    assert len(cases) == 21
    arms = [("G", None, w) for w in WIN] + [("N", m, None) for m in MS] + \
           [(k, m, w) for k in ("NG", "RG") for m in MS for w in WIN]
    for i, (split, cid) in enumerate(cases):
        rec = res["scenes"].setdefault(cid, dict(split=split, scores={}))
        names = [f"{a}|m{m:g}|{w}" if m else f"{a}|{w}" if w else a for a, m, w in arms]
        if all(n in rec["scores"] for n in names):
            continue
        if L.left("G55") <= 0:
            log("budget reached; remaining scenes recorded as incomplete")
            res["incomplete"] = True
            break
        t0 = time.time()
        man = json.loads((E.D / split / "manifest.json").read_text())["scenes"][cid]
        d, R, al, _ = E.load_scene(split, cid)
        y = np.asarray(Image.open(d / "final.png").convert("RGB")).astype(np.float64)
        ref = gen(ctx, ctl, man["prompt"], man["seed"], mode="record")
        rec["ref_vs_stored_max"] = float(np.abs(ref - y).max())
        rec["ref_vs_stored_mean"] = float(np.abs(ref - y).mean())
        rec["gpu"] = torch.cuda.get_device_name(0)
        y = ref  # amendment 1: score against the same-GPU reference (equal to the stored one on the planned A30)
        od = OUT / "img" / cid
        od.mkdir(parents=True, exist_ok=True)
        if REGEN:
            noun = {c: n for c, _, n, _ in prompts51.cases(split)}[cid]
            Ro = R
            R = E.Mx.regions(ctx.M, ref, noun)
            E.Mx.save_regions(od / "regions.npz", R)
            al = torch.from_numpy(E.Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
            a, b = Ro["subject"].astype(bool), R["subject"].astype(bool)
            rec["regions"] = dict(noun=noun, subj_area=float(R["subj_area"]), bg_area=float(R["bg_area"]),
                                  subj_iou_vs_stored=float((a & b).sum() / max((a | b).sum(), 1)),
                                  n_tiles=len(R["tiles"]), thr=R["thr"])
        Image.fromarray(ref.astype(np.uint8)).save(od / "reference.jpg", quality=90)
        for (a, m, w), name in zip(arms, names):
            if name in rec["scores"]:
                continue
            t1 = time.time()
            nf = None if a == "G" else narfm_cfg(ctx, m, "random" if a == "RG" else "learned")
            x = gen(ctx, ctl, man["prompt"], man["seed"], nf, mode="ground" if w else None,
                    window=WIN[w] if w else ())
            Image.fromarray(x.astype(np.uint8)).save(od / f"{name.replace('|', '_')}.jpg", quality=90)
            s = P.score(y, x, R, al)
            s["subject_ok"] = bool(s["int_dino"] >= th["int_dino"]["lo"] and
                                   th["int_hf"]["lo"] <= s["int_hf"] <= th["int_hf"]["hi"] and
                                   s["int_ssim"] >= th["int_ssim"]["lo"])
            s["bg_ok"] = bool(s["bg_struct"] >= th["bg_struct"]["lo"])
            s["measurable"] = bool(np.isfinite(s["r"]))
            s["on_target"] = bool(s["measurable"] and abs(s["r"] - T.T_BLUR) <= T.TOL)
            s["success"] = bool(s["on_target"] and s["subject_ok"] and s["bg_ok"])
            s["mean_abs_vs_ref"] = float(np.abs(x - y).mean())
            s["seconds_gen"] = time.time() - t1
            rec["scores"][name] = s
        ctl.store = {}
        torch.cuda.empty_cache()
        rec["seconds"] = time.time() - t0
        store.write_text(json.dumps(res, indent=1, default=float))
        L.tick()
        log(f"{i + 1}/21 {cid} ({rec['seconds']:.0f} s; {L.d['stage_h'].get('G55', 0):.2f} GPU-h)")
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
