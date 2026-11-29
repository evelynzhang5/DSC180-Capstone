"""Steering study 2, night 50 driver (README.md in this folder). Resumable; one ledger; dev data only.

usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/steer50/night50.py
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pareto48"))
sys.path.insert(0, str(HERE.parent / "night49"))
import numpy as np   # noqa: E402
import torch         # noqa: E402
from PIL import Image  # noqa: E402

import common48 as C   # noqa: E402
import metrics48 as Mx  # noqa: E402
import run48 as RN     # noqa: E402
import narfm48         # noqa: E402
import tfg48           # noqa: E402
import night49 as N9   # noqa: E402  (pair helpers: pair_regions, PairMeter, load_pair, diag_pairs, scene_seed)

C.LAYERS["enc"] = "down_blocks.3.resnets.1"
P48L = C.OUT                                   # outputs/pareto48L (refs, regions, rules, directions, NA filters)
P48 = P48L.parent / "pareto48"                 # CamEdit pairs, stored activations, TFG predictor
OUT = P48L.parent / "steer50"
CAP_TOTAL, RESERVE = 8.0, 0.5
CAP = dict(A=1.0, E5=2.0, E6=2.0, TFG=2.0, E9=0.5)
WS = [(0.7, 4.0), (1.4, 12.0), (0.7, 12.0), (1.4, 4.0)]      # frozen priority order
K0, NA_C, ACT_C = 25, list(range(25, 37)), list(range(31, 50))  # E5 windows (continuation)
NA_G, ACT_G = list(range(0, 15)), list(range(20, 50))         # E6 windows (generation)
TFG_W = list(range(20, 50))
RAND_SEEDS = (777, 778)
SHEET_CASES = ["d01", "d03", "d04", "d05"]


# ================================================================ bookkeeping
class Ledger:
    def __init__(self):
        self.path = OUT / "ledger.json"
        self.d = json.loads(self.path.read_text()) if self.path.exists() else dict(sessions=[], stage_h={})
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.strip()
        self.sess = dict(gpu=gpu, start=time.time(), h=0.0)
        self.d["sessions"].append(self.sess)
        self.t, self.stage = time.time(), None
        self.save()

    def tick(self):
        now = time.time()
        dh = (now - self.t) / 3600
        self.t = now
        self.sess["h"] += dh
        if self.stage:
            self.d["stage_h"][self.stage] = self.d["stage_h"].get(self.stage, 0.0) + dh
        self.save()

    def total(self):
        return sum(s["h"] for s in self.d["sessions"])

    def left(self, part):
        self.tick()
        return min(CAP[part] - self.d["stage_h"].get(part, 0.0),
                   CAP_TOTAL - (0 if part == "E9" else RESERVE) - self.total())

    def save(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.d, indent=1))


def log(msg):
    C.log(f"[night50] {msg}")


def sfile(s):
    return OUT / "stages" / f"{s}.json"


def done(s):
    return sfile(s).exists()


def finish(s, **kw):
    sfile(s).parent.mkdir(parents=True, exist_ok=True)
    sfile(s).write_text(json.dumps(kw, indent=1, default=float))
    log(f"stage {s}: {json.dumps({k: v for k, v in kw.items() if not isinstance(v, (list, dict))}, default=float)}")


def jload(p, d=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else d


class Records:
    def __init__(self, name):
        self.path = OUT / f"{name}.jsonl"
        self.r = {}
        if self.path.exists():
            for ln in self.path.open():
                x = json.loads(ln)
                self.r[x["key"]] = x

    def has(self, k):
        return k in self.r

    def add(self, rec):
        self.r[rec["key"]] = rec
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=float) + "\n")


def unit(v):
    v = v.float().flatten()
    return v / (v.norm() + 1e-12)


def rand_dir(dim, seed):
    return C.seeded_random_direction(dim, seed)


# ================================================================ context
class Ctx:
    def __init__(self):
        self.rn = RN.Ctx()
        self.sd = self.rn.sd
        self.empty = self.sd.embed([""])
        self.g0 = C.jload(P48L / "smoke.json")["narfm_gamma0"]
        self.dirs = {k: v.float() for k, v in torch.load(P48L / "narfm" / "directions.pt").items()}
        enc = OUT / "enc_direction.pt"
        if enc.exists():
            self.dirs["enc"] = torch.load(enc).float()
        self.na = narfm48.load_na(P48L)
        self._shuf = None
        self._P = None

    @property
    def M(self):
        return self.rn.M

    @property
    def P(self):
        if self._P is None:
            self._P = tfg48.load_P(P48)
        return self._P

    def na_shuf(self, seed):
        if self._shuf is None:
            f = torch.load(OUT / "na_shuffled.pt")
            sys.path.insert(0, str(C.NARFM))
            from pca.gaussian_denoiser import GaussianDenoiser
            mk = lambda d: GaussianDenoiser({k: (v.cuda() if torch.is_tensor(v) else v) for k, v in d.items()},
                                            num_components=None, denoising_mode="wiener").cuda()
            self._shuf = {s: (mk(f[s]), self.na[1]) for s in f}
        return self._shuf[seed]

    def direction(self, layer, kind):
        d = self.dirs[layer]
        if kind == "learned":
            return unit(d).cuda()
        return rand_dir(d.numel(), kind).cuda()


# ================================================================ revised sampler (generation and continuation)
class Steer:
    """act: dict(layer, d, w, s, steps); na: dict(filters, gamma, steps, match=None|filters).
    The activation edit runs in a separate batch-1 conditional call; x0c comes from an unhooked batch-1 conditional
    call of the same shape, so w = 0 or s = 0 is exact. Noise alignment and activation use separate step lists."""

    def __init__(self, sd):
        self.sd = sd

    def _act(self, z, t, emb, a_cum, act, info, k):
        sd = self.sd
        zf = z.float()
        h = sd.hook(act["layer"])
        ec = sd.eps(z, t, emb).float()
        h.d, h.w, h.rows = act["d"], act["w"], (0, 1)
        try:
            eh = sd.eps(z, t, emb).float()
        finally:
            h.d, h.rows = None, None
        x0c = (zf - (1 - a_cum) ** 0.5 * ec) / a_cum ** 0.5
        x0h = (zf - (1 - a_cum) ** 0.5 * eh) / a_cum ** 0.5
        term = act["s"] * (x0h - x0c)
        info["act_steps"].append(k)
        info["eps_rel"].append(float((eh - ec).norm() / (ec.norm() + 1e-12)))
        return term

    def _na(self, z, k, na, info):
        sd = self.sd
        a = sd.alpha_at(k)
        sig, xe = sd.sigma_at(k), z.float() / a ** 0.5
        cls, full = na["filters"]
        term = na["gamma"] * (cls.denoise(xe, sig) - full.denoise(xe, sig))
        if na.get("match") is not None:
            mc, mf = na["match"]
            ref = na["gamma"] * (mc.denoise(xe, sig) - mf.denoise(xe, sig))
            ratio = float(term.norm() / (ref.norm() + 1e-12))
            info["na_native_ratio"].append(ratio)
            term = term * (ref.norm() / (term.norm() + 1e-12))
        info["na_steps"].append(k)
        return term

    @staticmethod
    def _info():
        return dict(act_steps=[], na_steps=[], eps_rel=[], x0_rel=[], na_rel=[], na_native_ratio=[])

    @torch.no_grad()
    def generate(self, prompt, seed, act=None, na=None):
        sd = self.sd
        uncond, cond = sd.embed([""]), sd.embed([prompt])
        z = sd.init_latent(seed)
        info = self._info()
        for k, t in enumerate(sd.ts):
            out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
            eu, ec = out[:1].float(), out[1:2].float()
            e = eu + C.CFG * (ec - eu)
            a = sd.alpha_at(k)
            zf = z.float()
            x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
            if act and k in act["steps"]:
                term = self._act(z, t, cond, a, act, info, k)
                info["x0_rel"].append(float(term.norm() / (x0.norm() + 1e-12)))
                x0 = x0 + term
            if na and k in na["steps"]:
                term = self._na(z, k, na, info).view_as(x0)
                info["na_rel"].append(float(term.norm() / (x0.norm() + 1e-12)))
                x0 = x0 + term
            e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
            z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
        return sd.to_uint8(z), info

    @torch.no_grad()
    def continue_(self, zt, k0, empty, act=None, na=None, keep=()):
        """Empty-prompt continuation from zt at k0 to step 49 (single conditional call, as night 49).
        Returns final image, {k: decoded x0 at k} for k in keep, info."""
        sd = self.sd
        z = zt
        info = self._info()
        snaps = {}
        for k in range(k0, len(sd.ts)):
            t = sd.ts[k]
            a = sd.alpha_at(k)
            zf = z.float()
            e = sd.eps(z, t, empty).float()
            x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
            if act and k in act["steps"]:
                term = self._act(z, t, empty, a, act, info, k)
                info["x0_rel"].append(float(term.norm() / (x0.norm() + 1e-12)))
                x0 = x0 + term
            if na and k in na["steps"]:
                term = self._na(z, k, na, info).view_as(x0)
                info["na_rel"].append(float(term.norm() / (x0.norm() + 1e-12)))
                x0 = x0 + term
            if k in keep:
                snaps[k] = sd.to_uint8(x0.to(sd.dt)).astype(np.float64)
            e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
            z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
        return sd.to_uint8(z).astype(np.float64), snaps, info


def summ_info(info):
    f = lambda v: float(np.median(v)) if v else None
    return dict(act_steps=info["act_steps"], na_steps=info["na_steps"], eps_rel_med=f(info["eps_rel"]),
                x0_rel_med=f(info["x0_rel"]), na_rel_med=f(info["na_rel"]),
                na_native_ratio_med=f(info["na_native_ratio"]))


# ================================================================ E1: direction audit
def load_acts():
    """Stored CamEdit activations: the full acts.pt if present, else the slim file from slim50.py (home quota)."""
    f = P48 / "narfm" / "acts.pt"
    if f.exists():
        return torch.load(f), False
    return torch.load(P48 / "narfm" / "acts_slim.pt"), True


def e1(ctx, layers):
    acts, slim = load_acts()
    y = acts["y"].numpy()
    sp = np.array(acts["splits"])
    sids = np.array(acts["sids"])
    res = {}
    for l in layers:
        d = ctx.dirs[l].float().flatten()
        if l != "enc" and slim:
            S = acts["layers"][l]
            assert torch.equal(S["d"].float().flatten(), d), f"slim file direction differs for {l}"
            std, hook_dim = S["std"], S["hook_dim"]
            d_raw = unit(std * d)
            proj = {"d": S["proj_d"], "d_raw": S["proj_draw"]}
        else:
            H = torch.load(OUT / "acts_enc.pt")["H"] if l == "enc" else acts[f"H_{l}"]
            tr = np.flatnonzero(sp == "train")
            std = H[tr].float().std(0) + 1e-8
            d_raw = unit(std * d)
            hook_dim = int(H.shape[1])
            X = H.float()
            proj = {"d": X @ unit(d), "d_raw": X @ d_raw}
            del H, X
        r = dict(dim=int(d.numel()), hook_dim=hook_dim, finite=bool(torch.isfinite(d).all()),
                 cos_d_draw=float(torch.dot(unit(d), d_raw)), from_slim=bool(l != "enc" and slim))
        for s in ("val", "test"):
            ix = np.flatnonzero(sp == s)
            for name in ("d", "d_raw"):
                pr = proj[name][ix].numpy()
                r[f"{s}_auc_{name}"] = narfm48.auc(pr, y[ix])
                r[f"{s}_pacc_{name}"] = narfm48.paired_acc(pr, y[ix], sids[ix])
        r["sign_ok"] = bool(r["test_pacc_d"] > 0.5)
        r["ok"] = bool(r["finite"] and r["dim"] == r["hook_dim"] and r["sign_ok"])
        res[l] = r
        log(f"E1 {l}: {json.dumps(r)}")
    return res


# ================================================================ E3: encoder direction + controls
@torch.no_grad()
def collect_enc(ctx):
    sd = ctx.sd
    pairs = N9.camedit_pairs()
    t_c = int((sd.sig_all - C.SIG_COLLECT).abs().argmin())
    h = sd.hook("enc")
    h.capture = True
    H, y, sids, splits = [], [], [], []
    for p in pairs:
        ims = [np.asarray(Image.open(P48 / "camedit" / "pairs" / f"{p['id']}_{s}.png").convert("RGB"))
               for s in ("s", "b")]
        x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float().cuda() / 127.5 - 1
        z0 = sd.vae32.encode(x).latent_dist.mean * sd.sf
        eps = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(narfm48.scene_seed(p["id"])))
        eps = eps.cuda().expand(2, -1, -1, -1)
        tt = torch.full((2,), t_c, device="cuda", dtype=torch.long)
        zt = sd.sched.add_noise(z0, eps, tt)
        sd.unet(zt.to(sd.dt), tt, encoder_hidden_states=ctx.empty.expand(2, -1, -1))
        H.append(h.last.float().flatten(1).half().cpu())
        y += [0, 1]
        sids += [p["id"]] * 2
        splits += [p["split"]] * 2
    h.capture, h.last = False, None
    res = dict(t=t_c, sigma=float(sd.sig_all[t_c]), H=torch.cat(H), y=torch.tensor(y), sids=sids, splits=splits)
    torch.save(res, OUT / "acts_enc.pt")
    return res


def fit_dir(H, y, tr, va):
    sys.path.insert(0, str(C.NARFM))
    from na_rfm.dual_rfm import DualRFM
    from na_rfm.rfm_training import get_direction
    D = H.shape[1]
    rfm = DualRFM(bandwidth=5000.0 * (D / 327680) ** 0.5, reg=1e-3, center_grads=False, center_data=True,
                  normalize=True, device="cuda", verbose=False)
    fit = rfm.fit(H[tr].float(), torch.from_numpy(y[tr]).float(), H[va].float(), torch.from_numpy(y[va]).float(),
                  n_iters=5, top_k=5, early_stop=True, early_stop_threshold=1.1)
    return get_direction(fit, topk=1).float().cpu(), float(fit.best_auc)


def e3(ctx):
    acts = torch.load(OUT / "acts_enc.pt") if (OUT / "acts_enc.pt").exists() else collect_enc(ctx)
    H, y = acts["H"], acts["y"].numpy()
    sp, sids = np.array(acts["splits"]), np.array(acts["sids"])
    tr, va, te = (np.flatnonzero(sp == s) for s in ("train", "val", "test"))
    d, vauc = fit_dir(H, y, tr, va)
    torch.save(d, OUT / "enc_direction.pt")
    ctx.dirs["enc"] = d
    half = np.array([int(hashlib.sha1(s.encode()).hexdigest(), 16) % 2 for s in sids])
    hd = [fit_dir(H, y, np.flatnonzero((sp == "train") & (half == hv)), va)[0] for hv in (0, 1)]
    pr = (H[te].float() @ unit(d)).numpy()
    r = dict(n=dict(train=len(tr) // 2, val=len(va) // 2, test=len(te) // 2), sigma=acts["sigma"], dim=int(d.numel()),
             upstream_val_auc=vauc, test_auc_raw=narfm48.auc(pr, y[te]),
             test_pacc=narfm48.paired_acc(pr, y[te], sids[te]),
             split_half_cos=float(torch.dot(unit(hd[0]), unit(hd[1]))),
             cos_half_orig=[float(torch.dot(unit(h_), unit(d))) for h_ in hd])
    r["ok"] = bool(np.isfinite(r["test_auc_raw"]) and r["test_auc_raw"] >= 0.75 and r["test_pacc"] >= 0.70)
    # shuffled-label noise-alignment controls (within-pair label swap; class filter refitted; full unchanged)
    la, _ = load_acts()
    L = la["lat"].float()
    ly, lsp, lsid = la["y"].numpy(), np.array(la["splits"]), np.array(la["sids"])
    ltr = np.flatnonzero(lsp == "train")
    out = {}
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        lab = ly.copy()
        for s in sorted(set(lsid[ltr])):
            ix = ltr[lsid[ltr] == s]
            if len(ix) == 2 and rng.random() < 0.5:
                lab[ix] = lab[ix[::-1]]
        rows = ltr[lab[ltr] == 1]
        X = L[rows]
        mu = X.mean(0)
        _, S, Vh = torch.linalg.svd(X - mu, full_matrices=False)
        k = min(len(rows) - 1, 512)
        out[seed] = dict(mean_patch=mu, eigenvectors=Vh[:k].T.contiguous(), eigenvalues=(S[:k] ** 2) / (len(rows) - 1),
                         img_resolution=64)
        r[f"shuf{seed}_frac_true_blur"] = float(np.mean(ly[rows] == 1))
    real = torch.load(P48L / "narfm" / "na_filters.pt")["class"]
    for seed in out:
        for kk, v in real.items():
            out[seed].setdefault(kk, v)
    torch.save(out, OUT / "na_shuffled.pt")
    return r


# ================================================================ E4: smoke
def e4(ctx):
    S = Steer(ctx.sd)
    res = {}
    lay = "enc" if "enc" in ctx.dirs else "mid"
    d = ctx.direction(lay, "learned")
    _, prompt, _, seed = RN.cases("dev")["d01"]
    base, _ = S.generate(prompt, seed)
    w0, i0 = S.generate(prompt, seed, act=dict(layer=lay, d=d, w=0.0, s=4.0, steps=ACT_G))
    s0, _ = S.generate(prompt, seed, act=dict(layer=lay, d=d, w=0.7, s=0.0, steps=ACT_G))
    res["w0_exact"] = bool(np.array_equal(w0, base))
    res["s0_exact"] = bool(np.array_equal(s0, base))
    a1, ia = S.generate(prompt, seed, act=dict(layer=lay, d=d, w=0.7, s=4.0, steps=ACT_G))
    a1b, _ = S.generate(prompt, seed, act=dict(layer=lay, d=d, w=0.7, s=4.0, steps=ACT_G))
    aw, _ = S.generate(prompt, seed, act=dict(layer=lay, d=d, w=1.4, s=4.0, steps=ACT_G))
    as_, _ = S.generate(prompt, seed, act=dict(layer=lay, d=d, w=0.7, s=12.0, steps=ACT_G))
    n1, inn = S.generate(prompt, seed, na=dict(filters=ctx.na, gamma=ctx.g0, steps=NA_G))
    both, ib = S.generate(prompt, seed, act=dict(layer=lay, d=d, w=0.7, s=4.0, steps=ACT_G),
                          na=dict(filters=ctx.na, gamma=ctx.g0, steps=NA_G))
    sh, ish = S.generate(prompt, seed, na=dict(filters=ctx.na_shuf(1), gamma=ctx.g0, steps=NA_G, match=ctx.na))
    res["reproducible"] = bool(np.array_equal(a1, a1b))
    res["w_changes_output"] = bool(not np.array_equal(aw, a1))
    res["s_changes_output"] = bool(not np.array_equal(as_, a1))
    res["act_steps_ok"] = bool(ia["act_steps"] == ACT_G and ia["na_steps"] == [])
    res["na_steps_ok"] = bool(inn["na_steps"] == NA_G and inn["act_steps"] == [])
    res["both_steps_ok"] = bool(ib["act_steps"] == ACT_G and ib["na_steps"] == NA_G)
    res["shuf_matched"] = bool(len(ish["na_native_ratio"]) == len(NA_G))
    res["finite"] = bool(all(np.isfinite(x).all() for x in (a1, n1, both, sh)))
    res["edit_sizes"] = dict(layer=lay, w=0.7, s=4.0, **summ_info(ia))
    res["na_sizes"] = summ_info(inn)
    res["shuf_native_ratio_med"] = summ_info(ish)["na_native_ratio_med"]
    # continuation path
    p = N9.diag_pairs()[1]
    sh_img, _ = N9.load_pair(p["id"])
    zt = N9.Diag.noised(type("D", (), {"sd": ctx.sd})(), sh_img, p["id"], K0)
    f0, _, _ = S.continue_(zt, K0, ctx.empty)
    fw0, _, _ = S.continue_(zt, K0, ctx.empty, act=dict(layer=lay, d=d, w=0.0, s=4.0, steps=ACT_C))
    res["cont_w0_exact"] = bool(np.array_equal(f0, fw0))
    res["ok"] = all(res[k] for k in ("w0_exact", "s0_exact", "reproducible", "w_changes_output", "s_changes_output",
                                     "act_steps_ok", "na_steps_ok", "both_steps_ok", "shuf_matched", "finite",
                                     "cont_w0_exact"))
    return res


# ================================================================ E5: CamEdit component test
def e5_arms(layers_ok):
    arms = [("none", None), ("na", None), ("na_shuf1", None), ("na_shuf2", None)]
    for w, s in WS:
        for a in ("act", "rand1", "rand2", "both", "rand_both"):
            if "enc" in layers_ok:
                arms.append((a, dict(layer="enc", w=w, s=s)))
    if "mid" in layers_ok:
        for a in ("act", "rand1", "both"):
            arms.append((a, dict(layer="mid", w=0.7, s=4.0)))
    return arms


def arm_key(a, cfg):
    return a if cfg is None else f"{a}|{cfg['layer']}|w{cfg['w']:g}|s{cfg['s']:g}"


def edit_spec(ctx, a, cfg, act_steps, na_steps):
    act = na = None
    if a in ("na", "both", "rand_both"):
        na = dict(filters=ctx.na, gamma=ctx.g0, steps=na_steps)
    if a.startswith("na_shuf"):
        na = dict(filters=ctx.na_shuf(int(a[-1])), gamma=ctx.g0, steps=na_steps, match=ctx.na)
    if a in ("act", "both"):
        act = dict(layer=cfg["layer"], d=ctx.direction(cfg["layer"], "learned"), w=cfg["w"], s=cfg["s"],
                   steps=act_steps)
    if a in ("rand1", "rand2", "rand_both"):
        sd_ = RAND_SEEDS[1] if a == "rand2" else RAND_SEEDS[0]
        act = dict(layer=cfg["layer"], d=ctx.direction(cfg["layer"], sd_), w=cfg["w"], s=cfg["s"], steps=act_steps)
    return act, na


def e5_pair(ctx, S, p, arms, R):
    sh, bl = N9.load_pair(p["id"])
    blur, focus = N9.pair_regions(sh, bl)
    D = type("D", (), {"sd": ctx.sd})()
    zt = N9.Diag.noised(D, sh, p["id"], K0)
    zb = N9.Diag.noised(D, bl, p["id"], K0)
    f0, snaps0, _ = S.continue_(zt, K0, ctx.empty, keep=(NA_C[0], ACT_C[0]))
    fb, _, _ = S.continue_(zb, K0, ctx.empty)
    mf = N9.PairMeter(ctx.M, f0, blur, focus)
    mi = {k: N9.PairMeter(ctx.M, snaps0[k], blur, focus) for k in snaps0}
    tgt = mf(fb)
    rec_vs_src = N9.PairMeter(ctx.M, sh.astype(np.float64), blur, focus)(f0)
    for a, cfg in arms:
        key = f"{p['id']}|{arm_key(a, cfg)}"
        if R.has(key):
            continue
        if a == "none":
            rec = dict(key=key, pair=p["id"], arm=a, final=mf(f0), r_target=tgt["r"], recon_vs_source=rec_vs_src)
        else:
            act, na = edit_spec(ctx, a, cfg, ACT_C, NA_C)
            k_first = min((na["steps"] if na else [99]) + (act["steps"] if act else [99]))
            fin, snaps, info = S.continue_(zt, K0, ctx.empty, act=act, na=na, keep=(k_first,))
            rec = dict(key=key, pair=p["id"], arm=a, cfg=cfg, k_first=k_first, final=mf(fin),
                       immediate=mi[k_first](snaps[k_first]), r_target=tgt["r"], **summ_info(info))
            if p["id"] in SHEET_PAIRS(ctx) and (cfg is None or cfg == dict(layer="enc", w=0.7, s=4.0)):
                (OUT / "e5img").mkdir(exist_ok=True)
                Image.fromarray(fin.astype(np.uint8)).save(OUT / "e5img" / f"{p['id']}_{arm_key(a, cfg).replace('|', '_')}.jpg", quality=90)
        if a == "none":
            (OUT / "e5img").mkdir(exist_ok=True)
            Image.fromarray(f0.astype(np.uint8)).save(OUT / "e5img" / f"{p['id']}_none.jpg", quality=90)
            Image.fromarray(fb.astype(np.uint8)).save(OUT / "e5img" / f"{p['id']}_camedit.jpg", quality=90)
        R.add(rec)


_SP = None


def SHEET_PAIRS(ctx):
    global _SP
    if _SP is None:
        el = jload(P48L.parent / "night49" / "elig" / "elig.json") or jload(HERE.parent / "night49" / "results" / "elig.json")
        meas = [r["pair"] for r in el["rows"] if r["planned"] and r["measurable"]]
        _SP = set(meas[:4])
    return _SP


def run_comparison(name, L, part, units, run_unit, ordered_groups):
    """units grouped by strength setting (ordered_groups: list of (group_id, [unit, ...]), controls in group None
    always first). Benchmark the first unit, then trim groups from the end until the estimate fits."""
    left = L.left(part)
    if left <= 0:
        return dict(status="incomplete", why="no budget left")
    t0 = time.time()
    first = ordered_groups[0][1][0]
    run_unit(first)
    L.tick()
    per = max(time.time() - t0, 1.0) / 3600
    keep = list(ordered_groups)
    est = lambda gs: per * sum(len(u) for _, u in gs)
    trimmed = []
    while len(keep) > 1 and est(keep) > L.left(part):
        trimmed.append(keep.pop()[0])
    log(f"{name}: benchmark {per * 3600:.1f} s/unit, est {est(keep):.2f} h, left {L.left(part):.2f} h, "
        f"trimmed {trimmed}")
    status = "complete"
    for gid, us in keep:
        for u in us:
            if L.left(part) <= 0:
                return dict(status="incomplete", why="budget", trimmed=trimmed, per_unit_s=per * 3600)
            run_unit(u)
    L.tick()
    return dict(status=status, trimmed=trimmed, per_unit_s=per * 3600)


def e5(ctx, L, layers_ok):
    S = Steer(ctx.sd)
    R = Records("e5")
    arms = e5_arms(layers_ok)
    pairs = N9.diag_pairs()
    # group = strength setting; controls (cfg None) and mid reference form group 0
    groups = {}
    for a, cfg in arms:
        g = "controls" if cfg is None or cfg["layer"] == "mid" else f"w{cfg['w']:g}s{cfg['s']:g}"
        groups.setdefault(g, []).append((a, cfg))
    order = ["controls"] + [f"w{w:g}s{s:g}" for w, s in WS if f"w{w:g}s{s:g}" in groups]
    # unit = (pair, group): all arms of a group on one pair
    og = [(g, [(p, g) for p in pairs]) for g in order]

    def run_unit(u):
        p, g = u
        e5_pair(ctx, S, p, [x for x in arms if (x[1] is None or x[1]["layer"] == "mid") == (g == "controls")
                            and (g == "controls" or (x[1] and f"w{x[1]['w']:g}s{x[1]['s']:g}" == g))] +
                ([("none", None)] if g != "controls" else []), R)
        L.tick()

    return run_comparison("E5", L, "E5", None, run_unit, og)


# ================================================================ E6: generation screen
def e6_configs(layer):
    base = [("none", None), ("na", None)]
    out = [("controls", base)]
    for w, s in WS:
        cfg = dict(layer=layer, w=w, s=s)
        out.append((f"w{w:g}s{s:g}", [(a, cfg) for a in ("act", "rand1", "rand2", "na+act", "na+rand1")]))
    return out


def gen_spec(ctx, a, cfg):
    m = {"na+act": "both", "na+rand1": "rand_both"}.get(a, a)
    return edit_spec(ctx, m, cfg, ACT_G, NA_G)


def score_gen(ctx, cid, img):
    s = RN.scorer(ctx.rn, "dev", cid).score(img.astype(np.float64))
    s["redraw"] = bool((not s["measurable"]) and s["scene"] > Mx.RULES["scene"])
    return s


def e6(ctx, L, layer):
    S = Steer(ctx.sd)
    R = Records("e6")
    cases = RN.cases("dev")
    el = RN.eligible_cases("dev")
    groups = e6_configs(layer)

    def run_unit(u):
        cid, a, cfg = u
        key = f"{cid}|{arm_key(a, cfg)}"
        if R.has(key):
            return
        _, prompt, _, seed = cases[cid]
        act, na = gen_spec(ctx, a, cfg) if a != "none" else (None, None)
        img, info = S.generate(prompt, seed, act=act, na=na)
        rec = dict(key=key, case=cid, arm=a, cfg=cfg, **score_gen(ctx, cid, img), **summ_info(info))
        if cid in SHEET_CASES:
            (OUT / "e6img").mkdir(exist_ok=True)
            Image.fromarray(img).save(OUT / "e6img" / f"{cid}_{arm_key(a, cfg).replace('|', '_')}.jpg", quality=90)
        R.add(rec)
        L.tick()

    og = [(g, [(cid, a, cfg) for (a, cfg) in arms for cid in el]) for g, arms in groups]
    return run_comparison("E6", L, "E6", None, run_unit, og)


# ================================================================ E7/E8: repaired TFG
@torch.no_grad()
def ref_readings(ctx, prompt, seed, guider):
    sd = ctx.sd
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    b, zs = [], {}
    for k, t in enumerate(sd.ts):
        zs[k] = z.clone()
        out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + C.CFG * (ec - eu)
        a = sd.alpha_at(k)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        b.append(float(guider.reading(x0)))
        z = sd.sched.step(e, t, zf).prev_sample.to(sd.dt)
    return b, zs


def make_g(ctx, rho, mu, sigma, bg):
    g = tfg48.make_tfg(ctx.sd, ctx.P, 1.0)
    g.args.rho, g.args.mu, g.args.sigma = rho, mu, sigma
    g.guider.set_mask(bg)
    return g


def sample_tfg50(ctx, prompt, seed, g, steps, targets=None):
    """common48.SD.sample_tfg with an optional per-step target (repaired objective)."""
    sd = ctx.sd
    if targets is None:
        return sd.sample_tfg(prompt, seed, g, set(steps))
    orig = g.guide_step

    def gs(x, k, *a, **kw):                     # repaired target: b_k + 3 at step k

        g.guider.T = targets[k] + C.T_BLUR
        return orig(x, k, *a, **kw)
    g.guide_step = gs
    try:
        return sd.sample_tfg(prompt, seed, g, set(steps))
    finally:
        g.guide_step = orig


def e7(ctx):
    res = {}
    cid = "d01"
    _, prompt, _, seed = RN.cases("dev")[cid]
    bg = RN.scorer(ctx.rn, "dev", cid).R["background"]
    g0 = make_g(ctx, 0.0, 0.0, 0.1, bg)
    b, zs = ref_readings(ctx, prompt, seed, g0.guider)
    a0, _ = sample_tfg50(ctx, prompt, seed, g0, TFG_W, targets=b)
    s = score_gen(ctx, cid, a0)
    res["rho_mu_0_scene"] = s["scene"]
    res["rho_mu_0_ok"] = bool(s["scene"] <= 0.01)
    res["ref_readings_first_last"] = [b[0], b[-1]]
    k = 35
    sd = ctx.sd
    ts = torch.stack([torch.as_tensor(t) for t in sd.ts]).cuda()
    apt = sd.sched.alphas_cumprod[torch.as_tensor([int(t) for t in sd.ts])].cuda()
    app = torch.cat([apt[1:], torch.ones(1, device="cuda") * sd.sched.final_alpha_cumprod.cuda()])
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    emb = torch.cat([uncond, cond])

    def unet_cfg(x, t):
        out = sd.unet(torch.cat([x, x]).to(sd.dt), t, encoder_hidden_states=emb).sample.float()
        eu, ec = out.chunk(2)
        return eu + C.CFG * (ec - eu)

    def next_reading(rho, mu):
        g = make_g(ctx, rho, mu, 0.0, bg)
        g.guider.T = b[k] + C.T_BLUR
        g.generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            z1 = g.guide_step(zs[k].float(), k, unet_cfg, ts, apt.float(), app.float(), 0.0).detach()
            e = unet_cfg(z1, ts[k + 1])
            a = float(apt[k + 1])
            x0 = (z1 - (1 - a) ** 0.5 * e) / a ** 0.5
            return float(g.guider.reading(x0)), bool(torch.isfinite(z1).all())
    r0, _ = next_reading(0.0, 0.0)
    rr, fr = next_reading(0.25, 0.0)
    rm, fm = next_reading(0.0, 2.0)
    res.update(reading_unguided=r0, reading_rho=rr, reading_mu=rm, target=b[k] + C.T_BLUR,
               rho_ok=bool(fr and rr > r0), mu_ok=bool(fm and rm > r0))
    res["ok"] = bool(res["rho_mu_0_ok"])
    return res


def e8_configs(e7r):
    cfgs = [("historical", dict(rho=0.25, mu=2.0, sigma=0.1, repaired=False)),
            ("rep_both_.25_2", dict(rho=0.25, mu=2.0, sigma=0.1, repaired=True)),
            ("rep_rho_.25", dict(rho=0.25, mu=0.0, sigma=0.1, repaired=True)),
            ("rep_mu_2", dict(rho=0.0, mu=2.0, sigma=0.1, repaired=True)),
            ("rep_rho_1", dict(rho=1.0, mu=0.0, sigma=0.1, repaired=True)),
            ("rep_mu_8", dict(rho=0.0, mu=8.0, sigma=0.1, repaired=True)),
            ("rep_both_1_8", dict(rho=1.0, mu=8.0, sigma=0.1, repaired=True)),
            ("rep_both_.25_2_nosmooth", dict(rho=0.25, mu=2.0, sigma=0.0, repaired=True))]
    out = []
    for name, c in cfgs:
        if c["repaired"] and c["rho"] > 0 and not e7r.get("rho_ok"):
            continue
        if c["repaired"] and c["mu"] > 0 and not e7r.get("mu_ok"):
            continue
        out.append((name, c))
    return out


def e8(ctx, L, e7r):
    R = Records("e8")
    cases = RN.cases("dev")
    el = RN.eligible_cases("dev")
    refs = {}

    def run_unit(u):
        cid, name, c = u
        key = f"{cid}|{name}"
        if R.has(key):
            return
        _, prompt, _, seed = cases[cid]
        bg = RN.scorer(ctx.rn, "dev", cid).R["background"]
        g = make_g(ctx, c["rho"], c["mu"], c["sigma"], bg)
        if c["repaired"] and cid not in refs:
            refs[cid] = ref_readings(ctx, prompt, seed, g.guider)[0]
        img, info = sample_tfg50(ctx, prompt, seed, g, TFG_W, targets=refs[cid] if c["repaired"] else None)
        rec = dict(key=key, case=cid, cfg=name, **c, **score_gen(ctx, cid, img),
                   steps_steered=info.get("steps_steered"))
        if cid in SHEET_CASES:
            (OUT / "e8img").mkdir(exist_ok=True)
            Image.fromarray(img).save(OUT / "e8img" / f"{cid}_{name}.jpg", quality=90)
        R.add(rec)
        L.tick()

    groups = [(name, [(cid, name, c) for cid in el]) for name, c in e8_configs(e7r)]
    return run_comparison("E8", L, "TFG", None, run_unit, groups)


# ================================================================ main
def stage(name, L, part, fn, *a):
    if done(name):
        return jload(sfile(name))
    L.stage = part
    try:
        r = fn(*a)
    except Exception as e:
        r = dict(ok=False, status="error", error=repr(e), tb=traceback.format_exc()[-3000:])
    L.tick()
    finish(name, **r)
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = Ledger()
    log(f"session on {L.sess['gpu']}; ledger {L.total():.2f} h")
    ctx = Ctx()
    r3 = stage("E3_encoder", L, "A", e3, ctx)
    if (OUT / "enc_direction.pt").exists():
        ctx.dirs["enc"] = torch.load(OUT / "enc_direction.pt").float()
    r1 = stage("E1_audit", L, "A", e1, ctx, [l for l in ("mid", "attn", "late", "enc") if l in ctx.dirs])
    r4 = stage("E4_smoke", L, "A", e4, ctx)
    layers_ok = [l for l in ("enc", "mid") if r1.get(l, {}).get("ok") and (l != "enc" or r3.get("ok"))]
    if r4.get("ok"):
        stage("E5_camedit", L, "E5", e5, ctx, L, layers_ok)
        stage("E6_generation", L, "E6", e6, ctx, L, "enc" if "enc" in layers_ok else "mid")
    else:
        for s in ("E5_camedit", "E6_generation"):
            if not done(s):
                finish(s, status="skipped", why="E4 smoke failed")
    r7 = stage("E7_tfg_smoke", L, "TFG", e7, ctx)
    if r7.get("ok"):
        stage("E8_tfg_screen", L, "TFG", e8, ctx, L, r7)
    elif not done("E8_tfg_screen"):
        finish("E8_tfg_screen", status="skipped", why="E7 failed")
    L.stage = "E9"
    try:
        import summarize50
        summarize50.main(OUT)
    except Exception as e:
        (OUT / "summary_error.txt").write_text(traceback.format_exc())
    L.stage = None
    L.tick()
    (OUT / "DONE").write_text(json.dumps(dict(total_h=L.total(), stage_h=L.d["stage_h"]), default=float))
    log(f"##### PROGRAM DONE, {L.total():.2f} GPU h")


if __name__ == "__main__":
    main()
