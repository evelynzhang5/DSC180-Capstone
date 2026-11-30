"""Study 3 G2: source anchoring vs output restoration (README G2; frozen before any output of this script).

Question: does preserving the subject during sampling work better than restoring it afterward?

Development data: the 21 eligible select + test scenes (s01-s10, x01-x05, x07-x12), already used in F2 (reused; not a
confirmation). Reference y = the stored unsteered final image; masks = the stored regions; al = feather(subject) (the
target's own mask).

Arms (guidance = F3 configuration unchanged: UPDATE=tfg, g3, window 34-44, 5 iterations, target_of(y, al)):
  A0 none         guided sample, no anchoring (must reproduce F2's stored g3_final.png)
  A1 latent       guided sample with latent anchoring at every step k = 34..49 after the DDIM update:
                    z_{k+1} <- lam*m * zref_{k+1} + (1 - lam*m) * z_{k+1},  lam = 1
                  zref = the unsteered trajectory's latent at the same timestep (recorded from the reference run);
                  m = al (feathered subject, sigma 3, 512) area-averaged to 64 x 64 (8 x 8 mean pool); no dilation.
                  Before step 34 guidance is off, so anchoring there would be a no-op and is not applied.
  A2 restore      paired: round(al * y + (1 - al) * A0) on A0's exact output, same mask
  A3 post         the post-processing target itself, target_of(y, al)
  C  vae control  VAE round trip of A3 (the floor every generated image passes through); scored, not an arm
Smoke (train scene t01a, not evaluated): unsteered + recording reproduces the stored reference; lam = 1 with eta 0
reproduces the unsteered image (anchoring to itself is a no-op); lam = 0 with g3 matches target51.sample(g3) within mean
|delta| <= 0.5 (amended: guided sampling is not bitwise reproducible, see README G2 amendment and det52.py).
Control C_f2: F2's stored g3 output scored like the arms (run-to-run noise reference for A0).
Main run: A0 vs F2's stored g3 output on every scene (mean |delta| <= 0.5 required, else stop).
Scoring: pres52.Pres (G1's repaired criterion, thresholds frozen in d/pres/pres.json): r, interior DINO / HF / SSIM /
MAE, band MAE, background structure. The log prints progress only; metrics go to d/anchor/anchor.json.
Visual review: per scene one sheet, reference + the four arms in a seeded random order (letters A-D; key in
d/anchor/visual_key.json), full images at 512 and the subject crop at 1:1, labelled before any metric is read.
Ledger stage G2 (cap 0.5 GPU-h).
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/steer51/anchor52.py
"""
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

os.environ["UPDATE"] = "tfg"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import target51 as T  # noqa: E402
import pres52 as Pm    # noqa: E402
import numpy as np     # noqa: E402
import torch           # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

E, N, C = T.E, T.N, T.C
Mx = N.Mx
N.CAP, N.CAP_TOTAL = dict(N.CAP, G2=0.5), N.CAP_TOTAL + 0.5
AO = E.D / "anchor"
ETA = T.ARMS["g3"]
ANCHOR = list(range(34, 50))
LAM = 1.0
ARMS = ("A0_none", "A1_latent", "A2_restore", "A3_post")
assert T.UPDATE == "tfg" and T.WINDOW == list(range(34, 45)) and T.ITERS == 5 and ETA == 0.009


def log(msg):
    C.log(f"[anchor52] {msg}")


def m64_of(al):
    return torch.nn.functional.avg_pool2d(al[None, None], 8)          # (1,1,64,64), broadcasts over channels


@torch.no_grad()
def sample(sd, A, prompt, seed, tgt01, eta, lam=0.0, m64=None, zref=None, record=False):
    """target51.sample's arithmetic (identical when lam == 0) plus latent anchoring after each update in ANCHOR."""
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    traj = []
    for k, t in enumerate(sd.ts):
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
        zn = T.step(sd, k, t, zf, e, x0_orig, x0, T.UPDATE)
        if lam > 0 and k in ANCHOR:
            w = lam * m64
            zn = w * zref[k].float() + (1 - w) * zn
        z = zn.to(sd.dt)
        if record:
            traj.append(z.clone())
    return sd.to_uint8(z), traj


def restore(y, x, al):
    a = al.cpu().numpy()[..., None].astype(np.float64)
    return np.round(a * y + (1 - a) * x).clip(0, 255)


def sheet(y, arms, R, order, path):
    """Reference + arms (in `order`, lettered A-D): row 1 full 512, row 2 the subject crop at 1:1 (<= 256 px)."""
    s = R["subject"].astype(bool)
    ys, xs = np.nonzero(s)
    cy, cx = int((ys.min() + ys.max()) / 2), int((xs.min() + xs.max()) / 2)
    h = min(256, max(ys.max() - ys.min(), xs.max() - xs.min()) + 32)
    y0, x0 = int(np.clip(cy - h // 2, 0, 512 - h)), int(np.clip(cx - h // 2, 0, 512 - h))
    panels = [("ref", y)] + [(chr(65 + i), arms[a]) for i, a in enumerate(order)]
    W = Image.new("RGB", (512 * len(panels), 512 + 256 + 24), "white")
    d = ImageDraw.Draw(W)
    for i, (lab, im) in enumerate(panels):
        u = Image.fromarray(np.asarray(im).astype(np.uint8))
        W.paste(u, (512 * i, 24))
        W.paste(u.crop((x0, y0, x0 + h, y0 + h)), (512 * i, 536))
        d.text((512 * i + 6, 4), lab, fill="black")
    W.save(path, quality=95)


def smoke(sd, A, L):
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]
    cid = "t01a"
    m = man[cid]
    d = E.D / "scenes" / cid
    R = Mx.load_regions(d / "regions.npz")
    al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
    y = np.asarray(Image.open(d / "final.png").convert("RGB")).astype(np.float64)
    tgt01 = (T.target_of(np.ascontiguousarray(y.astype(np.uint8)), al) / 255)[None]
    ref, zref = sample(sd, A, m["prompt"], m["seed"], None, 0.0, record=True)
    self_anchor, _ = sample(sd, A, m["prompt"], m["seed"], None, 0.0, lam=LAM, m64=m64_of(al), zref=zref)
    g_new, _ = sample(sd, A, m["prompt"], m["seed"], tgt01, ETA)
    g_old, _ = T.sample(sd, A, m["prompt"], m["seed"], tgt01, ETA)
    sm = dict(case=cid, ref_vs_stored=float(np.abs(ref - y).mean()),
              self_anchor_vs_ref=float(np.abs(self_anchor.astype(float) - ref).mean()),
              lam0_vs_target51_mean=float(np.abs(g_new.astype(float) - g_old.astype(float)).mean()),
              lam0_vs_target51_max=float(np.abs(g_new.astype(float) - g_old.astype(float)).max()))
    (AO / "smoke.json").write_text(json.dumps(sm, indent=1))
    L.tick()
    log(f"smoke {json.dumps(sm)}")
    ok = sm["ref_vs_stored"] <= 0.5 and sm["self_anchor_vs_ref"] <= 0.5 and sm["lam0_vs_target51_mean"] <= 0.5
    if not ok:
        (AO / "smoke.json").rename(AO / "smoke_failed.json")
        raise SystemExit("smoke failed")


def main():
    AO.mkdir(parents=True, exist_ok=True)
    (AO / "sheets").mkdir(exist_ok=True)
    L = N.Ledger()
    L.stage = "G2"
    rn = N.RN.Ctx()
    sd = rn.sd
    A = E.Asc(sd, rn.M)
    P = Pm.Pres(A, rn.M)
    th = json.loads((E.D / "pres" / "pres.json").read_text())["thresholds"]
    if not (AO / "smoke.json").exists():
        smoke(sd, A, L)
    store = AO / "anchor.json"
    res = json.loads(store.read_text()) if store.exists() else dict(
        config=dict(update=T.UPDATE, eta=ETA, window=T.WINDOW, iters=T.ITERS, anchor_steps=ANCHOR, lam=LAM,
                    mask="feather(subject, sigma 3) mean-pooled 8x8 to 64x64"), thresholds=th, scenes={})
    keyp = AO / "visual_key.json"
    key = json.loads(keyp.read_text()) if keyp.exists() else {}
    cases = [(s, c) for s in ("select", "test") for c in E.scenes(s)[0]]
    assert len(cases) == 21, len(cases)
    for i, (split, cid) in enumerate(cases):
        if "scores" in res["scenes"].get(cid, {}):
            continue
        if L.left("G2") <= 0:
            log("budget reached; remaining scenes recorded as incomplete")
            res["incomplete"] = True
            break
        t0 = time.time()
        man = json.loads((E.D / split / "manifest.json").read_text())["scenes"][cid]
        d, R, al, _ = E.load_scene(split, cid)
        y = np.asarray(Image.open(d / "final.png").convert("RGB")).astype(np.float64)
        tgt = T.target_of(np.ascontiguousarray(y.astype(np.uint8)), al)
        tgt01 = (tgt / 255)[None]
        ref, zref = sample(sd, A, man["prompt"], man["seed"], None, 0.0, record=True)
        a0, _ = sample(sd, A, man["prompt"], man["seed"], tgt01, ETA)
        a1, _ = sample(sd, A, man["prompt"], man["seed"], tgt01, ETA, lam=LAM, m64=m64_of(al), zref=zref)
        a0, a1 = a0.astype(np.float64), a1.astype(np.float64)
        f2 = np.asarray(Image.open(E.D / "target_tfg" / split / cid / "g3_final.png").convert("RGB")).astype(np.float64)
        arms = {"A0_none": a0, "A1_latent": a1, "A2_restore": restore(y, a0, al),
                "A3_post": tgt.permute(1, 2, 0).cpu().numpy().astype(np.float64)}
        ctrl = Pm.vae_rt(A, arms["A3_post"])
        od = AO / "scenes" / cid
        od.mkdir(parents=True, exist_ok=True)
        for a, x in list(arms.items()) + [("C_vae", ctrl)]:
            Image.fromarray(x.astype(np.uint8)).save(od / f"{a}.png")
        rec = dict(split=split, prompt=man["prompt"], seed=man["seed"],
                   checks=dict(ref_vs_stored=float(np.abs(ref - y).mean()), a0_vs_f2=float(np.abs(a0 - f2).mean()),
                               a0_vs_f2_max=float(np.abs(a0 - f2).max())))
        if rec["checks"]["ref_vs_stored"] > 0.5:          # amendment 2: a0_vs_f2 is reported, not a stop rule
            res["scenes"][cid] = rec
            store.write_text(json.dumps(res, indent=1, default=float))
            raise SystemExit(f"{cid}: the unsteered run does not reproduce the stored reference")
        rec["scores"] = {}
        for a, x in list(arms.items()) + [("C_vae", ctrl), ("C_f2", f2)]:
            s = P.score(y, x, R, al)
            s["subject_ok"] = bool(s["int_dino"] >= th["int_dino"]["lo"] and
                                   th["int_hf"]["lo"] <= s["int_hf"] <= th["int_hf"]["hi"] and
                                   s["int_ssim"] >= th["int_ssim"]["lo"])
            s["bg_ok"] = bool(s["bg_struct"] >= th["bg_struct"]["lo"])
            s["on_target"] = bool(np.isfinite(s["r"]) and abs(s["r"] - T.T_BLUR) <= T.TOL)
            s["success"] = bool(s["on_target"] and s["subject_ok"] and s["bg_ok"])
            rec["scores"][a] = s
        order = list(ARMS)
        random.Random(f"g2-{cid}").shuffle(order)
        key[cid] = {chr(65 + j): a for j, a in enumerate(order)}
        sheet(y, arms, R, order, AO / "sheets" / f"{cid}.jpg")
        rec["seconds"] = time.time() - t0
        res["scenes"][cid] = rec
        store.write_text(json.dumps(res, indent=1, default=float))
        keyp.write_text(json.dumps(key, indent=1))
        L.tick()
        log(f"{i + 1}/{len(cases)} {cid} ({rec['seconds']:.0f} s; G2 {L.d['stage_h'].get('G2', 0):.2f} GPU-h)")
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
