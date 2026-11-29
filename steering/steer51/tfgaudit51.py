"""Step 1b: CPU parity and derivative audit of the TFG blur predictor P (README section A2). CPU pod, course workspace.

Parts (each writes into outputs/steer51/tfgaudit/audit.json):
  checkpoint  sha256 of P.pt (pareto48/tfg, the file night 50 loaded) and of any other copy
  parity      old reading (round-48 audit48.reading / run48.p_reading formula) vs night-50 BlurGuider.reading formula
              on exactly the same saved images (dev references; round-48 trace images d01/d04/d05 k34_pre, k49_pre)
  image       per image: reading, pre-softplus statistics on the background mask, d(reading)/d(image) norm,
              mean softplus derivative, clipping fraction, and the reading after known added disk blur r = 1,2,3,4,6
  latent      d01 and d05 (fp32 CPU): the unguided trajectory to step 35 exactly as night-50 E7 (same seed, CFG,
              DDIM, x0 formula); decode; reading, pre-activation, clipping before the clamp, d(reading)/d(x0 latent)
              (the mu route's signal) and d(reading)/d(z_t) through the UNet (the rho route's signal); known blur on
              the decoded step-35 image; the decoded image is saved.
usage: python tfgaudit51.py   (from the repo root; P48_OUT=outputs/pareto48L)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "steering" / "pareto48"))
import common48 as C   # noqa: E402
import metrics48 as Mx  # noqa: E402
import run48 as RN     # noqa: E402
import tfg48           # noqa: E402

P48L = C.OUT
P48 = P48L.parent / "pareto48"
OUT = P48L.parent / "steer51" / "tfgaudit"
OUT.mkdir(parents=True, exist_ok=True)
TRACE = P48 / "audit" / "trace" / "tfg_m1_late_it2"
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
RES = {}


def save():
    (OUT / "audit.json").write_text(json.dumps(RES, indent=1, default=float))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- the two reading formulas
def old_reading(P, a, bg):
    """audit48.reading / run48.p_reading, on CPU (uint8-range array in, mask pooled by 8, > 0.5)."""
    x = torch.from_numpy(np.asarray(a, np.float32) / 255).permute(2, 0, 1)[None]
    with torch.no_grad():
        rm = tfg48.predict(P, x)[0]
    m = F.avg_pool2d(torch.from_numpy(bg.astype(np.float32))[None, None], 8)[0, 0] > 0.5
    return float(rm[m].mean()) if m.any() else float(rm.mean())


class FakeSD:
    dev = "cpu"


def new_guider(P, bg):
    g = tfg48.BlurGuider(FakeSD(), P, C.T_BLUR)
    g.set_mask(bg)
    return g


def new_reading_img(g, img01):
    """BlurGuider.reading after the decode: predict on img01 (B,3,512,512) in [0,1], mean over m64."""
    rm = tfg48.predict(g.P, img01)
    return rm[:, g.m64].mean(1)


class PreHook:
    def __init__(self, P):
        self.v = None
        P.head.register_forward_hook(lambda m, i, o: setattr(self, "v", o))


def probe(P, hook, g, img01):
    """reading, pre-activation stats on the mask, d reading / d image, mean softplus derivative."""
    x = img01.clone().requires_grad_(True)
    r = new_reading_img(g, x)
    (gx,) = torch.autograd.grad(r.sum(), x)
    pre = hook.v.detach()[0, 0][g.m64]
    return dict(reading=float(r), pre_med=float(pre.median()), pre_p05=float(pre.quantile(0.05)),
                pre_p95=float(pre.quantile(0.95)), frac_pre_lt_m5=float((pre < -5).float().mean()),
                softplus_deriv_mean=float(torch.sigmoid(pre).mean()), grad_img_l2=float(gx.norm()),
                grad_img_maxabs=float(gx.abs().max()))


def known_blur(P, a, R):
    rows = {}
    for r in (1, 2, 3, 4, 6):
        b = np.clip(Mx.posthoc(np.asarray(a, np.float64), R["subject"], r), 0, 255).round()
        rows[r] = old_reading(P, b, R["background"])
    return rows


def image_part(P, hook, cid, a, R, tag):
    bg = R["background"]
    g = new_guider(P, bg)
    img01 = torch.from_numpy(np.asarray(a, np.float32) / 255).permute(2, 0, 1)[None]
    old = old_reading(P, a, bg)
    pr = probe(P, hook, g, img01)
    kb = known_blur(P, a, R)
    clip = float(np.mean((np.asarray(a) == 0) | (np.asarray(a) == 255)))
    row = dict(case=cid, image=tag, old=old, new=pr["reading"], parity_abs=abs(old - pr["reading"]), clip_frac=clip,
               **{k: v for k, v in pr.items() if k != "reading"},
               known_blur={str(k): v for k, v in kb.items()}, known_blur_delta3=kb[3] - old)
    log(f"{cid} {tag}: old {old:.5f} new {pr['reading']:.5f} pre_med {pr['pre_med']:.2f} "
        f"sp' {pr['softplus_deriv_mean']:.2e} grad {pr['grad_img_l2']:.2e} kb3 {kb[3]:.3f}")
    return row


# ---------------------------------------------------------------- latent part (E7 state, CPU fp32)
def latent_part(P, hook, sd, cid, R, k=35):
    _, prompt, _, seed = RN.cases("dev")[cid]
    g = new_guider(P, R["background"])
    with torch.no_grad():
        uncond, cond = sd.embed([""]), sd.embed([prompt])
    emb = torch.cat([uncond, cond]).float()
    z = sd.init_latent(seed).float()

    def eps_cfg(zz, t):
        out = sd.unet(torch.cat([zz, zz]), t, encoder_hidden_states=emb).sample.float()
        eu, ec = out.chunk(2)
        return eu + C.CFG * (ec - eu)

    with torch.no_grad():
        for kk, t in enumerate(sd.ts[:k]):
            e = eps_cfg(z, t)
            z = sd.sched.step(e, t, z).prev_sample.float()
    t = sd.ts[k]
    a = sd.alpha_at(k)
    # mu-route signal: d reading / d x0 latent
    with torch.no_grad():
        e = eps_cfg(z, t)
    x0 = ((z - (1 - a) ** 0.5 * e) / a ** 0.5).detach().requires_grad_(True)
    raw = sd.decode32(x0)
    clip_pre = float(((raw < -1) | (raw > 1)).float().mean())
    img = (raw.clamp(-1, 1) + 1) / 2
    r = new_reading_img(g, img)
    (gx0,) = torch.autograd.grad(r.sum(), x0)
    pre = hook.v.detach()[0, 0][g.m64]
    u8 = (img[0].detach().permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(u8).save(OUT / f"{cid}_k{k}_x0.png")
    old = old_reading(P, u8, R["background"])
    kb = known_blur(P, u8, R)
    # rho-route signal: d reading / d z_t through the UNet and the x0 formula
    zt = z.detach().clone().requires_grad_(True)
    e2 = eps_cfg(zt, t)
    x0b = (zt - (1 - a) ** 0.5 * e2) / a ** 0.5
    r2 = new_reading_img(g, (sd.decode32(x0b).clamp(-1, 1) + 1) / 2)
    (gzt,) = torch.autograd.grad(r2.sum(), zt)
    row = dict(case=cid, step=k, reading=float(r), reading_uint8_old=old, pre_med=float(pre.median()),
               pre_p05=float(pre.quantile(0.05)), pre_p95=float(pre.quantile(0.95)),
               frac_pre_lt_m5=float((pre < -5).float().mean()), softplus_deriv_mean=float(torch.sigmoid(pre).mean()),
               clip_frac_before_clamp=clip_pre, grad_x0_l2=float(gx0.norm()), grad_zt_l2=float(gzt.norm()),
               x0_l2=float(x0.detach().norm()), known_blur={str(kk): v for kk, v in kb.items()},
               known_blur_delta3=kb[3] - old)
    log(f"latent {cid} k{k}: reading {float(r):.2e} pre_med {row['pre_med']:.2f} sp' {row['softplus_deriv_mean']:.2e} "
        f"|d/dx0| {row['grad_x0_l2']:.2e} |d/dzt| {row['grad_zt_l2']:.2e} kb3 {kb[3]:.3f} clip {clip_pre:.4f}")
    return row


def main():
    P = tfg48.load_P(P48, device="cpu")
    hook = PreHook(P)
    RES["checkpoint"] = {str(p.relative_to(ROOT)): sha(p) for p in sorted(ROOT.glob("outputs/pareto48*/tfg/P*.pt"))}
    RES["night50_loads"] = "outputs/pareto48/tfg/P.pt"
    log("checkpoints", RES["checkpoint"])
    cids = RN.eligible_cases("dev")
    RES["cases"] = cids
    # region parity between the two output trees (night 50 used pareto48L; round-48 audit used pareto48)
    RES["region_match"] = {}
    for cid in cids:
        a, b = Mx.load_regions(RN.reg_path("dev", cid)), None
        pb = P48 / "regions" / "dev" / f"{cid}.npz"
        if pb.exists():
            b = Mx.load_regions(pb)
            RES["region_match"][cid] = bool(np.array_equal(a["background"], b["background"]))
    rows = []
    for cid in cids:
        R = Mx.load_regions(RN.reg_path("dev", cid))
        ref = np.asarray(Image.open(RN.ref_path("dev", cid)).convert("RGB"))
        rows.append(image_part(P, hook, cid, ref, R, "reference"))
        d = TRACE / cid
        for name in ("k34_pre", "k49_pre"):
            if (d / f"{name}.png").exists():
                rows.append(image_part(P, hook, cid, np.asarray(Image.open(d / f"{name}.png").convert("RGB")), R,
                                       f"trace_{name}"))
        RES["image"] = rows
        save()
    sd = C.SD(device="cpu")
    sd.unet.to(torch.float32)
    sd.pipe.text_encoder.to(torch.float32)
    sd.dt = torch.float32
    lat = []
    for cid in ("d01", "d05"):
        lat.append(latent_part(P, hook, sd, cid, Mx.load_regions(RN.reg_path("dev", cid))))
        RES["latent"] = lat
        save()
    log("done")


if __name__ == "__main__":
    main()
