"""Study 3 G1: repaired preservation evaluation, validated before use (README G1; frozen before any output).

Regions (from the scene's frozen masks): interior I = subject eroded 8 px; band = subject dilated 8 px minus I;
background bg = background mask minus the dilated subject.

Metrics, candidate x vs reference y (both uint8 RGB at 512):
  int_dino   DINOv2 CLS cosine on the subject box (+8 px) with every pixel outside I set to the reference's mean colour
             in both images (background and band cannot influence it)
  int_hf     log DoG-energy ratio (sigma 1 - 3) on I: < 0 softening, > 0 sharpening
  int_ssim   mean grey-level SSIM (Gaussian window sigma 1.5) over I
  int_mae    mean |delta| on I (reported; compared with the VAE round-trip floor)
  band_mae   mean |delta| on the band (reported separately)
  bg_struct  mean DINOv2 patch-token cosine over background patches between x and the blur-matched target
             target_of(y, r_hat), r_hat = x's measured added blur (3 if unmeasurable, 0 if negative): legitimate blur of
             any amount does not lower it; changed background content does

Validation cases per train-split scene (eligible, 63; never used for any method choice in F/G):
  should pass   N1 identity; N2 post-processing blur r = 1.5, 3, 4.5; N3 JPEG q85 of N2(3); N4 VAE round trip of y
                and of N2(3)
  subject fail  P1 subject interior softened (disk r = 1, 2, inside the subject only); P2 subject region replaced by the
                same prompt's other-seed image (tNNa <-> tNNb)
  bg fail       P3 N2(3) with four 64 px background tiles replaced by tiles from another scene
Calibration = first 31 eligible scenes (sorted ids); check = remaining 32.
Frozen threshold rule: each threshold = the 1st percentile of that metric over all calibration should-pass cases
  (int_dino, int_hf, int_ssim, bg_struct; lower = worse); int_hf also gets an upper threshold (99th percentile) against
  sharpening.
Subject preserved v2 = int_dino, int_hf (both sides), int_ssim all within thresholds; background preserved v2 =
  bg_struct >= threshold.
Reported on the check scenes: pass rate of every should-pass case, detection rate of every should-fail case; then on
F3's 32 eligible scenes: v2 verdicts vs the pre-recorded visual labels (V1 vs V0; borderline reported separately) and
F3 re-scored with v2 (secondary analysis, F3's primary result is unchanged).
Ledger stage G1 (cap 0.2 GPU-h). Output: outputs/steer51/d/pres/pres.json.
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/steer51/pres52.py
"""
import io
import json
import os
import random
import sys
import traceback
from pathlib import Path

os.environ.setdefault("UPDATE", "tfg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import target51 as T  # noqa: E402
import numpy as np     # noqa: E402
import torch           # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter  # noqa: E402

E, N = T.E, T.N
Mx = N.Mx
N.CAP, N.CAP_TOTAL = dict(N.CAP, F3=0.8, G1=0.4), N.CAP_TOTAL + 1.2
PO = E.D / "pres"
METRICS = ("int_dino", "int_hf", "int_ssim", "bg_struct")


def log(msg):
    E.C.log(f"[pres52] {msg}")


def regions(R):
    s = R["subject"].astype(bool)
    inner = binary_erosion(s, iterations=8)
    dil = binary_dilation(s, iterations=8)
    return inner, dil & ~inner, R["background"].astype(bool) & ~dil


def ssim_map(a, b):
    a, b = Mx.gray(a), Mx.gray(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = gaussian_filter(a, 1.5), gaussian_filter(b, 1.5)
    va = gaussian_filter(a * a, 1.5) - mu_a ** 2
    vb = gaussian_filter(b * b, 1.5) - mu_b ** 2
    cov = gaussian_filter(a * b, 1.5) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))


class Pres:
    def __init__(self, A, M):
        self.A, self.M = A, M

    def subject(self, y, x, inner, band):
        out = dict(int_mae=float(np.abs(x - y)[inner].mean()) if inner.any() else float("nan"),
                   band_mae=float(np.abs(x - y)[band].mean()) if band.any() else float("nan"))
        if not inner.any():
            return dict(out, int_dino=float("nan"), int_hf=float("nan"), int_ssim=float("nan"))
        ys_, xs_ = np.nonzero(inner)
        b = (max(ys_.min() - 8, 0), min(ys_.max() + 9, 512), max(xs_.min() - 8, 0), min(xs_.max() + 9, 512))
        fill = y[inner].mean(0)
        ya, xa = y.copy(), x.copy()
        ya[~inner], xa[~inner] = fill, fill
        c0 = self.M.dino_tokens(ya[b[0]:b[1], b[2]:b[3]])[0]
        c1 = self.M.dino_tokens(xa[b[0]:b[1], b[2]:b[3]])[0]
        out["int_dino"] = float((c0 * c1).sum())
        out["int_hf"] = float(np.log(max(Mx.dog_energy(x, inner), 1e-9) / max(Mx.dog_energy(y, inner), 1e-9)))
        out["int_ssim"] = float(ssim_map(y, x)[inner].mean())
        return out

    def background(self, y, x, R, al, bg):
        st = Mx.blur40.TileStack(y, R["tiles"]) if len(R["tiles"]) >= 2 else None
        r = st.measure(x)["r"] if st is not None else float("nan")
        rh = 3.0 if not np.isfinite(r) else max(float(r), 0.0)
        t = T.target_of(np.ascontiguousarray(y.astype(np.uint8)), al).permute(1, 2, 0).cpu().numpy().astype(np.float64) \
            if abs(rh - 3.0) < 1e-6 else self._target(y, al, rh)
        pt, px = self.M.dino_tokens(t)[1], self.M.dino_tokens(x)[1]
        g = int(round(len(pt) ** 0.5))                          # 32 x 32 patches over the 448 resize of 512
        m = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(bg.astype(np.float32))[None, None], g)[0, 0]
        sel = (m.numpy() > 0.99).reshape(-1)
        return dict(r=float(r), r_hat=rh, bg_struct=float((pt[sel] * px[sel]).sum(-1).mean()) if sel.any()
                    else float("nan"))

    def _target(self, y, al, r):
        yt = torch.from_numpy(np.ascontiguousarray(y)).permute(2, 0, 1).float().to(E.DEV)
        return T.O.q8(E.comp(al, yt, T.O.disk_sub(yt, r))).permute(1, 2, 0).cpu().numpy().astype(np.float64)

    def score(self, y, x, R, al):
        inner, band, bg = regions(R)
        return dict(**self.subject(y, x, inner, band), **self.background(y, x, R, al, bg))


def vae_rt(A, a):
    z = A.encode(torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().to(E.DEV))
    return A.u8(A.dec01(z)).astype(np.float64)


def jpeg(a, q=85):
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, "JPEG", quality=q)
    return np.asarray(Image.open(buf).convert("RGB")).astype(np.float64)


def load(d):
    R = Mx.load_regions(d / "regions.npz")
    y = np.asarray(Image.open(d / "final.png").convert("RGB")).astype(np.float64)
    al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
    return y, R, al


def post(P, y, al, r):
    return P._target(y, al, r)


def main():
    PO.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    L.stage = "G1"
    rn = N.RN.Ctx()
    A = E.Asc(rn.sd, rn.M)
    P = Pres(A, rn.M)
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]
    ids = sorted(c for c, v in man.items() if v["subj_area"] >= 0.005 and v["bg_area"] >= 0.02)
    calib, check = ids[:31], ids[31:]
    store = PO / "pres.json"
    res = json.loads(store.read_text()) if store.exists() else dict(calib=calib, check=check, cases=[], f3=[])
    done = {(c["case"], c["kind"]) for c in res["cases"]}
    rng = random.Random(0)
    for i, cid in enumerate(ids):
        d = E.D / "scenes" / cid
        y, R, al = load(d)
        other = cid[:-1] + ("b" if cid.endswith("a") else "a")
        od = E.D / "scenes" / other
        yo = np.asarray(Image.open(od / "final.png").convert("RGB")).astype(np.float64)
        donor = E.D / "scenes" / ids[(i + 7) % len(ids)] / "final.png"
        yd = np.asarray(Image.open(donor).convert("RGB")).astype(np.float64)
        s = R["subject"].astype(bool)
        inner = binary_erosion(s, iterations=8)
        n2 = post(P, y, al, 3.0)
        variants = {"N1_identity": y, "N2_blur1.5": post(P, y, al, 1.5), "N2_blur3": n2,
                    "N2_blur4.5": post(P, y, al, 4.5), "N3_jpeg85": jpeg(n2), "N4_vae_ref": vae_rt(A, y),
                    "N4_vae_blur3": vae_rt(A, n2)}
        for rs in (1.0, 2.0):
            sb = post(P, y, torch.zeros_like(al), rs)            # whole image blurred by rs ...
            v = y.copy()
            v[inner] = sb[inner]                                 # ... kept only inside the subject interior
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
            m = P.score(y, x, R, al)
            res["cases"].append(dict(case=cid, kind=kind, split="calib" if cid in calib else "check", **m))
        store.write_text(json.dumps(res, indent=1, default=float))
        L.tick()
        if L.left("G1") <= 0:
            log("budget reached")
            return
        log(f"{i + 1}/{len(ids)} {cid}")
    # thresholds from calibration should-pass cases
    cal = [c for c in res["cases"] if c["split"] == "calib" and c["kind"][0] == "N"]
    th = {}
    for m in METRICS:
        v = np.array([c[m] for c in cal], float)
        v = v[np.isfinite(v)]
        th[m] = dict(lo=float(np.percentile(v, 1)))
    hv = np.array([c["int_hf"] for c in cal], float)
    th["int_hf"]["hi"] = float(np.percentile(hv[np.isfinite(hv)], 99))
    res["thresholds"] = th

    def verdict(c):
        subj = (c["int_dino"] >= th["int_dino"]["lo"] and th["int_hf"]["lo"] <= c["int_hf"] <= th["int_hf"]["hi"]
                and c["int_ssim"] >= th["int_ssim"]["lo"])
        return dict(subject_ok=bool(subj), bg_ok=bool(c["bg_struct"] >= th["bg_struct"]["lo"]))

    for c in res["cases"]:
        c.update(verdict(c))
    summ = {}
    for kind in sorted({c["kind"] for c in res["cases"]}):
        cs = [c for c in res["cases"] if c["kind"] == kind and c["split"] == "check"]
        summ[kind] = dict(n=len(cs), subject_ok=float(np.mean([c["subject_ok"] for c in cs])),
                          bg_ok=float(np.mean([c["bg_ok"] for c in cs])),
                          int_mae=float(np.nanmedian([c["int_mae"] for c in cs])),
                          band_mae=float(np.nanmedian([c["band_mae"] for c in cs])))
    res["check_summary"] = summ
    # F3 re-scoring against the pre-recorded visual labels
    vis = json.loads((E.D / "f3" / "visual.json").read_text())
    f3 = json.loads((E.D / "f3" / "f3.json").read_text())["scenes"]
    res["f3"] = []
    for cid, sc in sorted(f3.items()):
        if not sc.get("eligible"):
            continue
        d = E.D / "f3" / "scenes" / cid
        y, R, al = load(d)
        for arm, fn in (("guided", "g3_final.png"), ("baseline", "target.png")):
            x = np.asarray(Image.open(d / fn).convert("RGB")).astype(np.float64)
            m = P.score(y, x, R, al)
            m.update(verdict(m))
            on = bool(np.isfinite(m["r"]) and abs(m["r"] - 3) <= T.TOL)
            res["f3"].append(dict(case=cid, arm=arm, visual=vis[cid]["labels"][0], borderline=vis[cid]["borderline"],
                                  on_target=on, success_v2=bool(on and m["subject_ok"] and m["bg_ok"]),
                                  success_v1=sc["outcome"] == "success" if arm == "guided" else sc["baseline_success"],
                                  **m))
    store.write_text(json.dumps(res, indent=1, default=float))
    L.tick()
    log(f"thresholds {json.dumps(th)}")
    log(f"check summary {json.dumps(summ)}")
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
