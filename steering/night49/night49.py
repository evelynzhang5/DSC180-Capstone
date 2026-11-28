"""Night-49 program driver (README.md in this folder). Resumable; every stage writes outputs/night49/stages/<s>.json.

usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/night49/night49.py
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pareto48"))
import numpy as np   # noqa: E402
import torch         # noqa: E402
from PIL import Image  # noqa: E402

import common48 as C   # noqa: E402
import metrics48 as Mx  # noqa: E402
import run48 as RN     # noqa: E402
import analyze48b as AZ  # noqa: E402
import blur40          # noqa: E402
import common40        # noqa: E402

OUT1 = C.OUT                                            # outputs/pareto48L
P48 = OUT1.parent / "pareto48"                          # pilot assets (CamEdit pairs, stored activations)
OUTN = OUT1.parent / "night49"
CAP_TOTAL = 8.0
CAP = dict(s1=3.0, s2=1.0, s3=1.5, s4=2.0)
GRID48 = [0.5, 1.0, 2.0]
SIGN_M = [(0.5, 1), (1.0, 1), (0.5, -1), (1.0, -1)]
K_STAGE3 = [8, 25, 38, 48]                              # plus k_c


# ================================================================ ledger (GPU hours, excluding queue time)
class Ledger:
    def __init__(self):
        self.path = OUTN / "ledger.json"
        self.d = json.loads(self.path.read_text()) if self.path.exists() else dict(sessions=[], stage_h={})
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.strip()
        self.sess = dict(gpu=gpu, start=time.time(), h=0.0, stage_h={})
        self.d["sessions"].append(self.sess)
        self.t_last, self.stage = time.time(), None
        self.save()

    def tick(self):
        now = time.time()
        dh = (now - self.t_last) / 3600
        self.t_last = now
        self.sess["h"] += dh
        if self.stage:
            self.d["stage_h"][self.stage] = self.d["stage_h"].get(self.stage, 0.0) + dh
        self.save()

    def total(self):
        return sum(s["h"] for s in self.d["sessions"])

    def stage_h(self, s):
        return self.d["stage_h"].get(s, 0.0)

    def ok(self, s):
        self.tick()
        return self.total() < CAP_TOTAL and self.stage_h(s) < CAP[s]

    def save(self):
        OUTN.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.d, indent=1))


def log(msg):
    C.log(f"[night49] {msg}")


def stage_file(s):
    return OUTN / "stages" / f"{s}.json"


def done(s):
    return stage_file(s).exists()


def finish(s, **kw):
    stage_file(s).parent.mkdir(parents=True, exist_ok=True)
    stage_file(s).write_text(json.dumps(kw, indent=1, default=float))
    log(f"stage {s} finished: {json.dumps({k: v for k, v in kw.items() if not isinstance(v, (list, dict))}, default=float)}")


def jload(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


# ================================================================ masked hook (Stage 4); identical when mask is None
_orig_fn = C.SteerHook.fn


def _masked_fn(self, mod, inp, out):
    if getattr(self, "mask", None) is None or self.d is None or self.rows is None:
        return _orig_fn(self, mod, inp, out)
    main = out[0] if isinstance(out, tuple) else out
    if hasattr(main, "sample"):
        main = main.sample
    self.calls += 1
    lo, hi = self.rows
    h = main[lo:hi].float()
    flat = h.flatten(1)
    norm = flat.norm(dim=1, keepdim=True)
    d = self.d.reshape(1, -1)
    edit = (self.w * norm * d / (d.norm() + 1e-8)).reshape_as(h)
    m = self.mask.to(h.device, h.dtype)                  # (H, W) soft mask on this layer's grid, no renormalisation
    em = edit * m[None, None]
    self.mask_ratio.append(float(em.norm() / (edit.norm() + 1e-12)))
    new = main.clone()
    new[lo:hi] = (h + em).to(main.dtype)
    self.applied += 1
    if isinstance(out, tuple):
        return (new,) + tuple(out[1:])
    if hasattr(out, "sample"):
        out.sample = new
        return out
    return new


C.SteerHook.fn = _masked_fn                              # patched before any hook is created


# ================================================================ Stage 1
def s1(ctx, L):
    if done("s1"):
        return jload(stage_file("s1"))
    L.stage = "s1"
    cids = list(RN.cases("dev"))
    capped = False
    for cid in cids:
        RN.run_one(ctx, "dev", cid, "narfm", dict(layer="mid", m=0.0, sched="all"), phase="floor")
    for layer in ("attn", "late", "mid"):
        for sched in ("late", "middle", "all", "early"):
            for m in GRID48:
                if not L.ok("s1"):
                    capped = True
                    break
                for method in ("narfm", "random"):
                    for cid in cids:
                        RN.run_one(ctx, "dev", cid, method, dict(layer=layer, m=m, sched=sched), phase="layers_full")
                log(f"s1 {layer} {sched} m{m:g} done ({L.total():.2f} h total)")
            if capped:
                break
        if capped:
            break
    L.tick()
    res = analyze_s1()
    finish("s1", capped=capped, **res)
    return jload(stage_file("s1"))


def analyze_s1():
    od = OUTN / "s1"
    od.mkdir(parents=True, exist_ok=True)
    sys.argv = ["analyze48b", str(OUT1 / "records.jsonl"), str(od), "--phase", "layers_full", "--pilot", str(P48 / "records.jsonl")]
    AZ.main()
    o = json.loads((od / "layers48b.json").read_text())
    rank = []
    for layer in ("attn", "late", "mid"):
        cf = [c for c in o["configs"] if c["method"] == "narfm" and c["layer"] == layer]
        if len(cf) < 6:
            continue
        good = [c["err_med"] for c in cf if c["measurable"] >= 5 and np.isfinite(c["err_med"])]
        rank.append((layer, max(c["ont_pres"] for c in cf), max(c["resp_pres"] for c in cf),
                     min(good) if good else 1e9, len(cf)))
    rank.sort(key=lambda t: (-t[1], -t[2], t[3]))
    top = [t[0] for t in rank[:2]]
    if len(top) < 2 and "mid" not in top:
        top.append("mid")
    return dict(rank=rank, top_layers=top[:2], gate=o["gate"], coverage={t[0]: t[4] for t in rank})


# ================================================================ Stage 2 / 3 helpers
def camedit_pairs():
    j = json.loads((P48 / "camedit" / "pairs.json").read_text())
    return j["pairs"]


def diag_pairs():
    val = [p for p in camedit_pairs() if p["split"] == "val"]
    val.sort(key=lambda p: hashlib.sha1(p["id"].encode()).hexdigest())
    return val[:12]


def load_pair(pid):
    d = P48 / "camedit" / "pairs"
    return [Mx.arr(Image.open(d / f"{pid}_{s}.png")) for s in ("s", "b")]


def scene_seed(sid):
    return int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16)


def dog_local(a):
    from scipy.ndimage import gaussian_filter
    g = Mx.gray(a)
    b = gaussian_filter(g, 1.0) - gaussian_filter(g, 3.0)
    return gaussian_filter(b ** 2, 15.0)


def pair_regions(sh, bl):
    es, eb = dog_local(sh), dog_local(bl)
    ratio = eb / np.maximum(es, 1e-6)
    tex = es > np.quantile(es, 0.2)
    from scipy.ndimage import binary_erosion
    blur = binary_erosion((ratio <= 0.6) & tex, iterations=8)
    focus = binary_erosion((ratio >= 0.9) & tex, iterations=8)
    return blur, focus


def tiles_in(ref, mask):
    gy, gx = np.gradient(Mx.gray(ref))
    grad = np.sqrt(gx ** 2 + gy ** 2)
    T, S = Mx.TILE, Mx.STRIDE
    cands = []
    for y in range(0, ref.shape[0] - T + 1, S):
        for x in range(0, ref.shape[1] - T + 1, S):
            if mask[y:y + T, x:x + T].all():
                tex = float(grad[y:y + T, x:x + T].mean())
                if tex >= Mx.TEX:
                    cands.append((tex, y, x))
    tiles = []
    for tex, y, x in sorted(cands, reverse=True):
        if all(abs(y - t["y"]) >= T or abs(x - t["x"]) >= T for t in tiles):
            tiles.append(dict(y=int(y), x=int(x), tex=tex))
        if len(tiles) >= Mx.MAXT:
            break
    return tiles


class PairMeter:
    """Blur (disk-fit on blur-region tiles of `ref`) and preservation measures of an output against `ref`."""

    def __init__(self, M, ref, blur, focus):
        self.M, self.ref, self.blur, self.focus = M, ref, blur, focus
        self.tiles = tiles_in(ref, blur)
        self.stack = blur40.TileStack(ref, self.tiles) if len(self.tiles) >= common40.MIN_TILES else None
        self.pat = M.dino_tokens(ref)[1]

    def __call__(self, out):
        r, n_good = float("nan"), 0
        if self.stack is not None:
            m = self.stack.measure(out)
            r, n_good = m["r"], m["n_good"]
        pat = self.M.dino_tokens(out)[1]
        return dict(r=r, measurable=bool(np.isfinite(r)), n_good=n_good, n_tiles=len(self.tiles),
                    dog_blur=float(Mx.dog_ratio(self.ref, out, self.blur)) if self.blur.any() else float("nan"),
                    log_dog_focus=float(np.log(max(Mx.dog_ratio(self.ref, out, self.focus), 1e-9)))
                    if self.focus.any() else float("nan"),
                    dino_change=float(1 - (self.pat * pat).sum(-1).mean()), de=float(Mx.delta_e(self.ref, out)),
                    finite=bool(np.isfinite(out).all()))


class Diag:
    """One-step edit at schedule index k (sampler arithmetic, empty prompt, conditional call only) and DDIM
    continuation to step 49."""

    def __init__(self, ctx):
        self.sd = ctx.sd
        self.empty = self.sd.embed([""])
        self.na = ctx.na
        self.g0 = C.jload(OUT1 / "smoke.json")["narfm_gamma0"]
        self.dirs = ctx.dirs
        self.rand = {}

    def direction(self, layer, kind):
        if kind == "learned":
            return self.dirs[layer].cuda()
        if layer not in self.rand:
            self.rand[layer] = C.seeded_random_direction(self.dirs[layer].numel(), 777).cuda()
        return self.rand[layer]

    @torch.no_grad()
    def x0_step(self, z, k, edit):
        sd = self.sd
        t = sd.ts[k]
        a = sd.alpha_at(k)
        zf = z.float()
        ec = sd.eps(z, t, self.empty).float()
        x0c = (zf - (1 - a) ** 0.5 * ec) / a ** 0.5
        x0 = x0c
        info = {}
        if edit and edit.get("act"):
            h = sd.hook(edit["layer"])
            h.d, h.w, h.rows = edit["d"], edit["w"], (0, 1)
            try:
                eh = sd.eps(z, t, self.empty).float()
            finally:
                h.d, h.rows = None, None
            x0h = (zf - (1 - a) ** 0.5 * eh) / a ** 0.5
            term = edit["s"] * (x0h - x0c)
            info["act_rel"] = float(term.norm() / (x0c.norm() + 1e-12))
            x0 = x0 + term
        if edit and edit.get("gamma", 0) != 0:
            cls, full = self.na
            sig, xe = sd.sigma_at(k), zf / a ** 0.5
            term = edit["gamma"] * (cls.denoise(xe, sig) - full.denoise(xe, sig)).view_as(x0)
            info["na_rel"] = float(term.norm() / (x0c.norm() + 1e-12))
            x0 = x0 + term
        return x0, info

    @torch.no_grad()
    def decode(self, x0):
        return self.sd.to_uint8(x0.to(self.sd.dt)).astype(np.float64)

    @torch.no_grad()
    def ddim(self, z, k, x0):
        sd = self.sd
        a = sd.alpha_at(k)
        zf = z.float()
        e = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
        return sd.sched.step(e, sd.ts[k], zf).prev_sample.to(sd.dt)

    @torch.no_grad()
    def run(self, zt, k0, edit, persist):
        """Immediate x0 image at k0 and final image after continuing to step 49 (edit at k0 only, or at all)."""
        x0, info = self.x0_step(zt, k0, edit)
        imm = self.decode(x0)
        z = self.ddim(zt, k0, x0)
        for k in range(k0 + 1, len(self.sd.ts)):
            x0k, _ = self.x0_step(z, k, edit if persist else None)
            z = self.ddim(z, k, x0k)
        return imm, self.sd.to_uint8(z).astype(np.float64), info

    @torch.no_grad()
    def noised(self, img, pid, k):
        sd = self.sd
        x = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)[None].cuda() / 127.5 - 1
        z0 = sd.vae32.encode(x).latent_dist.mean * sd.sf
        eps = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(scene_seed(pid))).cuda()
        t = torch.as_tensor([int(sd.ts[k])], device="cuda")
        return sd.sched.add_noise(z0.float(), eps, t).to(sd.dt)


def k_collect(sd):
    sig = [sd.sigma_at(k) for k in range(len(sd.ts))]
    return int(np.argmin([abs(s - C.SIG_COLLECT) for s in sig])), sig


def edit_cfg(D, layer, comp, m, sign):
    act = comp in ("act", "full", "rand_act", "rand_full")
    kind = "random" if comp.startswith("rand") else "learned"
    gam = sign * D.g0 * m if comp in ("na", "full", "rand_full") else 0.0
    e = dict(act=act, gamma=gam)
    if act:
        e.update(layer=layer, d=sign * D.direction(layer, kind), w=C.W_HOOK, s=C.S_BASE * m)
    return e


def s2_pair(ctx, D, kc, p, layers, keep_grid=False):
    """One Stage-2 pair: references, zero-edit checks, controls and every predefined condition."""
    rows, checks = [], []
    sh, bl = load_pair(p["id"])
    blur, focus = pair_regions(sh, bl)
    zt = D.noised(sh, p["id"], kc)
    zb = D.noised(bl, p["id"], kc)
    imm0, fin0, _ = D.run(zt, kc, None, persist=False)
    mi = PairMeter(ctx.M, imm0, blur, focus)
    mf = PairMeter(ctx.M, fin0, blur, focus)
    # checks: zero edit through the edit code path
    for persist in (False, True):
        zi, zf_, _ = D.run(zt, kc, dict(act=True, gamma=0.0, layer=layers[0], d=D.direction(layers[0], "learned"),
                                         w=0.0, s=C.S_BASE), persist)
        checks.append(dict(pair=p["id"], persist=persist, imm_exact=bool(np.array_equal(zi, imm0)),
                           fin_exact=bool(np.array_equal(zf_, fin0))))
    # controls on the immediate reference
    c = dict(pair=p["id"], n_tiles=len(mi.tiles))
    for rk in (1.0, 3.0):
        c[f"disk{rk:g}"] = mi(Mx.disk_blur(imm0, rk))["r"]
    immb, _, _ = D.run(zb, kc, None, persist=False)
    c["camedit_blurred"] = mi(immb)["r"]
    conds = [("na", None, m, sg) for m, sg in SIGN_M]
    conds += [(comp, layer, m, sg) for layer in layers for comp in ("act", "full", "rand_act", "rand_full")
              for m, sg in SIGN_M]
    ex = {}
    for comp, layer, m, sg in conds:
        e = edit_cfg(D, layer or layers[0], comp, m, sg)
        imm, fone, info = D.run(zt, kc, e, persist=False)
        _, fall, _ = D.run(zt, kc, e, persist=True)
        r = dict(pair=p["id"], comp=comp, layer=layer, m=m, sign=sg, **info)
        for lvl, img, meter in (("imm", imm, mi), ("final_one", fone, mf), ("final_all", fall, mf)):
            r[lvl] = meter(img)
        rows.append(r)
        if m == 1.0 and sg == 1 and keep_grid:
            ex[(comp, layer)] = (imm, fall)
    return rows, checks, c, ((p["id"], imm0, fin0, immb, ex) if keep_grid else None)


# ================================================================ Stage 2
def s2(ctx, L, layers):
    if done("s2"):
        return jload(stage_file("s2"))
    L.stage = "s2"
    D = Diag(ctx)
    kc, sig = k_collect(ctx.sd)
    rows, checks, ctrl = [], [], []
    grid = []
    for i, p in enumerate(diag_pairs()):
        if not L.ok("s2"):
            finish("s2", status="capped", n_pairs=i)
            return jload(stage_file("s2"))
        r_, k_, c_, g_ = s2_pair(ctx, D, kc, p, layers, keep_grid=i < 6)
        rows += r_
        checks += k_
        ctrl.append(c_)
        if g_:
            grid.append(g_)
        log(f"s2 pair {i + 1}/12 {p['id']}: tiles {c_['n_tiles']}, controls {c_}")
        (OUTN / "s2").mkdir(parents=True, exist_ok=True)
        (OUTN / "s2" / "rows.json").write_text(json.dumps(dict(rows=rows, checks=checks, controls=ctrl), default=float))
    L.tick()
    res = decide_s2(rows, checks, ctrl, layers)
    res.update(k_c=kc, sigma_kc=sig[kc], sigma_collect=C.SIG_COLLECT)
    s2_grid(grid, layers)
    finish("s2", status="done", **res)
    return jload(stage_file("s2"))


def decide_s2(rows, checks, ctrl, layers):
    zero_ok = all(c["imm_exact"] and c["fin_exact"] for c in checks)
    fin_ok = all(r[l]["finite"] for r in rows for l in ("imm", "final_one", "final_all"))
    cm = [c for c in ctrl if np.isfinite(c["disk1"]) and np.isfinite(c["disk3"])]
    d1 = sum(abs(c["disk1"] - 1) <= 0.5 for c in cm)
    d3 = sum(abs(c["disk3"] - 3) <= 1.0 for c in cm)
    ce = sum(np.isfinite(c["camedit_blurred"]) and c["camedit_blurred"] >= 0.5 for c in ctrl)
    ctrl_ok = len(cm) >= 10 and d1 >= 9 and d3 >= 9 and ce >= 8
    valid = zero_ok and fin_ok and ctrl_ok
    idx = {(r["pair"], r["comp"], r["layer"], r["m"], r["sign"]): r for r in rows}
    pairs = sorted({r["pair"] for r in rows})
    table, credible = [], []
    for layer in layers:
        for comp, rnd in (("act", "rand_act"), ("full", "rand_full")):
            for m in (0.5, 1.0):
                for sg in (1, -1):
                    for lvl in ("imm", "final_one", "final_all"):
                        R = [idx.get((p, comp, layer, m, sg)) for p in pairs]
                        Q = [idx.get((p, rnd, layer, m, sg)) for p in pairs]
                        R = [x for x in R if x]
                        Q = [x for x in Q if x]
                        rs = [x[lvl]["r"] for x in R if x[lvl]["measurable"]]
                        both = [(a[lvl]["r"], b[lvl]["r"]) for a, b in zip(R, Q)
                                if a[lvl]["measurable"] and b[lvl]["measurable"]]
                        wins = sum(a > b for a, b in both)
                        loss = sum(a < b for a, b in both)
                        n = wins + loss
                        p_s = min(1.0, 2 * sum(__import__("math").comb(n, j) for j in range(min(wins, loss) + 1)) / 2 ** n) \
                            if n else 1.0
                        row = dict(layer=layer, comp=comp, m=m, sign=sg, level=lvl, n=len(R), measurable=len(rs),
                                   r_med=float(np.median(rs)) if rs else float("nan"),
                                   r_med_random=float(np.median([b for _, b in both])) if both else float("nan"),
                                   wins=wins, losses=loss, n_both=len(both), p_sign=p_s,
                                   dino_med=float(np.median([x[lvl]["dino_change"] for x in R])),
                                   de_med=float(np.median([x[lvl]["de"] for x in R])),
                                   dog_blur_med=float(np.nanmedian([x[lvl]["dog_blur"] for x in R])),
                                   act_rel_med=float(np.median([x.get("act_rel", np.nan) for x in R])))
                        row["blur"] = bool(row["measurable"] >= 8 and np.isfinite(row["r_med"]) and row["r_med"] >= 0.25)
                        row["beyond_random"] = bool(wins >= 10)
                        row["preserved"] = bool(row["dino_med"] <= 0.05 and row["de_med"] <= 4)
                        table.append(row)
                        if sg == 1 and lvl in ("imm", "final_all") and row["blur"] and row["beyond_random"] \
                                and row["preserved"]:
                            credible.append(dict(layer=layer, comp=comp, m=m, level=lvl, r_med=row["r_med"]))
    na = []
    for m, sg in SIGN_M:
        for lvl in ("imm", "final_one", "final_all"):
            R = [idx.get((p, "na", None, m, sg)) for p in pairs]
            R = [x for x in R if x]
            rs = [x[lvl]["r"] for x in R if x[lvl]["measurable"]]
            na.append(dict(m=m, sign=sg, level=lvl, measurable=len(rs), r_med=float(np.median(rs)) if rs else float("nan"),
                           dino_med=float(np.median([x[lvl]["dino_change"] for x in R])),
                           dog_blur_med=float(np.nanmedian([x[lvl]["dog_blur"] for x in R]))))
    return dict(valid=valid, zero_edit_exact=zero_ok, finite=fin_ok, controls_ok=ctrl_ok,
                controls=dict(measurable=len(cm), disk1_ok=d1, disk3_ok=d3, camedit_blur_ok=ce),
                credible=credible if valid else [], table=table, na_only=na)


def s2_grid(grid, layers):
    if not grid:
        return
    cols = ["sharp x0", "real CamEdit blur x0"] + [f"{c} {l or ''}".strip() for c, l in
                                                    [("na", None)] + [(c, l) for l in layers for c in ("act", "rand_act", "full")]]
    W = 160
    rows = []
    for pid, imm0, fin0, immb, ex in grid:
        ims = [imm0, immb] + [ex[(c, l)][0] if (c, l) in ex else np.zeros_like(imm0)
                              for c, l in [("na", None)] + [(c, l) for l in layers for c in ("act", "rand_act", "full")]]
        rows.append(np.concatenate([np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((W, W)))
                                    for a in ims], 1))
    g = np.concatenate(rows, 0)
    Image.fromarray(g).save(OUTN / "s2" / "grid_immediate_m1.jpg", quality=88)
    (OUTN / "s2" / "grid_columns.json").write_text(json.dumps(cols))


# ================================================================ Stage 3
def s3(ctx, L, layers, s2res):
    if done("s3"):
        return jload(stage_file("s3"))
    L.stage = "s3"
    sd = ctx.sd
    D = Diag(ctx)
    kc, sig = k_collect(sd)
    ks = sorted(set(K_STAGE3 + [kc]))
    pairs = camedit_pairs()
    out = dict(k=ks, sigma={k: sig[k] for k in ks}, layers=layers, auc={}, norms={}, immediate={})
    prev = jload(OUTN / "s3" / "s3.json")             # resume after a pod limit: keep finished noise levels
    if prev and prev.get("layers") == layers:
        for key in ("auc", "norms", "immediate"):
            out[key] = {l: {int(k): v for k, v in d.items()} for l, d in prev.get(key, {}).items()}
        if "split_half" in prev and "error" not in prev["split_half"]:
            out["split_half"] = prev["split_half"]
    hooks = {l: sd.hook(l) for l in layers}
    for l in layers:
        hooks[l].capture = True
    dirs = {l: ctx.dirs[l].float() for l in layers}
    for k in ks:
        if all(k in out["immediate"].get(l, {}) for l in layers):
            continue
        if not L.ok("s3"):
            out["capped_at_k"] = k
            break
        proj = {l: [] for l in layers}
        nrm = {l: [] for l in layers}
        y, sids, splits = [], [], []
        for p in pairs:
            sh, bl = load_pair(p["id"])
            for lab, img in ((0, sh), (1, bl)):
                zt = D.noised(img, p["id"], k)
                with torch.no_grad():
                    sd.eps(zt, sd.ts[k], D.empty)
                for l in layers:
                    h = hooks[l].last.float().flatten(1)[0].cpu()
                    proj[l].append(float(h @ dirs[l] / (dirs[l].norm() + 1e-12)))
                    nrm[l].append(float(h.norm()))
                y.append(lab)
                sids.append(p["id"])
                splits.append(p["split"])
        y, sids, splits = np.array(y), np.array(sids), np.array(splits)
        ev = np.isin(splits, ["val", "test"])
        for l in layers:
            pr = np.array(proj[l])
            import narfm48
            out["auc"].setdefault(l, {})[k] = dict(auc=float(narfm48.auc(pr[ev], y[ev])),
                                                   paired_acc=float(narfm48.paired_acc(pr[ev], y[ev], sids[ev])))
            out["norms"].setdefault(l, {})[k] = dict(h_norm_mean=float(np.mean(nrm[l])),
                                                     hook_added_norm=float(C.W_HOOK * np.mean(nrm[l])))
        # immediate test at this k (m = 1, sign +, act vs rand_act) on the 12 diagnostic pairs
        for l in layers:
            rr = []
            for p in diag_pairs():
                sh, bl = load_pair(p["id"])
                blur, focus = pair_regions(sh, bl)
                zt = D.noised(sh, p["id"], k)
                x0c, _ = D.x0_step(zt, k, None)
                ref = D.decode(x0c)
                mt = PairMeter(ctx.M, ref, blur, focus)
                a, ia = D.x0_step(zt, k, edit_cfg(D, l, "act", 1.0, 1))
                b, _ = D.x0_step(zt, k, edit_cfg(D, l, "rand_act", 1.0, 1))
                ra, rb = mt(D.decode(a)), mt(D.decode(b))
                rr.append(dict(pair=p["id"], act=ra["r"], rand=rb["r"], act_rel=ia.get("act_rel"),
                               dino_act=ra["dino_change"]))
            both = [(x["act"], x["rand"]) for x in rr if np.isfinite(x["act"]) and np.isfinite(x["rand"])]
            out["immediate"].setdefault(l, {})[k] = dict(
                n_both=len(both), diff_med=float(np.median([a - b for a, b in both])) if both else float("nan"),
                act_med=float(np.nanmedian([x["act"] for x in rr])), act_rel_med=float(np.nanmedian([x["act_rel"] for x in rr])),
                rows=rr)
        log(f"s3 k={k} sigma={sig[k]:.3f}: " + "; ".join(
            f"{l} AUC {out['auc'][l][k]['auc']:.3f} imm diff {out['immediate'][l][k]['diff_med']:.2f}" for l in layers))
        (OUTN / "s3").mkdir(parents=True, exist_ok=True)
        (OUTN / "s3" / "s3.json").write_text(json.dumps(out, default=float, indent=1))
    for l in layers:
        hooks[l].capture = False
    # split-half stability at the collection level, from the pilot's stored activations
    if "split_half" not in out and L.ok("s3"):
        try:
            out["split_half"] = split_half(layers)
            (OUTN / "s3" / "s3.json").write_text(json.dumps(out, default=float, indent=1))
        except Exception as e:                          # diagnostic only; never stops the program
            import traceback
            out["split_half"] = dict(error=repr(e), tb=traceback.format_exc()[-2000:])
    # mismatch rule
    mm = {}
    for l in layers:
        A = out["auc"].get(l, {})
        I = out["immediate"].get(l, {})
        a_kc = A.get(kc, {}).get("auc", np.nan)
        cond1 = bool(a_kc >= 0.95 and any(v["auc"] <= 0.75 for kk, v in A.items() if kk != kc))
        i_kc = I.get(kc, {}).get("diff_med", np.nan)
        cond2 = bool(np.isfinite(i_kc) and i_kc > 0.25 and any(np.isfinite(v["diff_med"]) and v["diff_med"] <= 0.05
                                                              for kk, v in I.items() if kk != kc))
        mm[l] = dict(auc_drop=cond1, effect_vanishes=cond2, mismatch=cond1 or cond2)
    out["mismatch"] = mm
    if any(v["mismatch"] for v in mm.values()) and L.ok("s3"):
        try:
            out["bands"] = band_variant(ctx, L, [l for l in layers if mm[l]["mismatch"]])
        except Exception as e:
            import traceback
            out["bands"] = dict(error=repr(e), tb=traceback.format_exc()[-2000:])
    (OUTN / "s3" / "s3.json").write_text(json.dumps(out, default=float, indent=1))
    finish("s3", status="done", mismatch=mm, k=ks)
    return jload(stage_file("s3"))


def split_half(layers):
    sys.path.insert(0, str(C.NARFM))
    from na_rfm.dual_rfm import DualRFM
    from na_rfm.rfm_training import get_direction
    import narfm48
    acts = torch.load(P48 / "narfm" / "acts.pt")
    y = acts["y"].numpy()
    sp, sids = np.array(acts["splits"]), np.array(acts["sids"])
    half = np.array([int(hashlib.sha1(s.encode()).hexdigest(), 16) % 2 for s in sids])
    orig = torch.load(OUT1 / "narfm" / "directions.pt")
    res = {}
    for l in layers:
        H = acts[f"H_{l}"]
        D_ = H.shape[1]
        bw = 5000.0 * (D_ / 327680) ** 0.5
        dirs = {}
        for hv in (0, 1):
            tr = np.flatnonzero((sp == "train") & (half == hv))
            va = np.flatnonzero(sp == "val")
            fit = None
            for dev in ("cuda", "cpu"):
                try:
                    rfm = DualRFM(bandwidth=bw, reg=1e-3, center_grads=False, center_data=True, normalize=True,
                                  device=dev, verbose=False)
                    fit = rfm.fit(H[tr].float(), torch.from_numpy(y[tr]).float(), H[va].float(),
                                  torch.from_numpy(y[va]).float(), n_iters=5, top_k=5, early_stop=True,
                                  early_stop_threshold=1.1)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            dirs[hv] = get_direction(fit, topk=1).float().cpu()
        te = np.flatnonzero(sp == "test")
        cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))
        res[l] = dict(cos_halves=cos(dirs[0], dirs[1]), cos_half0_orig=cos(dirs[0], orig[l]),
                      cos_half1_orig=cos(dirs[1], orig[l]),
                      test_auc_half0=float(narfm48.auc((H[te].float() @ dirs[0]).numpy(), y[te])),
                      test_auc_half1=float(narfm48.auc((H[te].float() @ dirs[1]).numpy(), y[te])))
        log(f"s3 split-half {l}: {res[l]}")
        del H
    return res


def band_variant(ctx, L, layers):
    """Only on a mismatch: RFM directions at k in {8, 25, 38} (train split), AUC, cosine with the original, and the
    immediate test with the band direction. A new variant; Stage 4 keeps the original directions."""
    sys.path.insert(0, str(C.NARFM))
    from na_rfm.dual_rfm import DualRFM
    from na_rfm.rfm_training import get_direction
    import narfm48
    sd = ctx.sd
    D = Diag(ctx)
    res = {}
    hooks = {l: sd.hook(l) for l in layers}
    for l in layers:
        hooks[l].capture = True
    for k in (8, 25, 38):
        if not L.ok("s3"):
            break
        H = {l: [] for l in layers}
        y, sids, sp = [], [], []
        for p in camedit_pairs():
            for lab, img in zip((0, 1), load_pair(p["id"])):
                zt = D.noised(img, p["id"], k)
                with torch.no_grad():
                    sd.eps(zt, sd.ts[k], D.empty)
                for l in layers:
                    H[l].append(hooks[l].last.float().flatten(1)[0].half().cpu())
                y.append(lab)
                sids.append(p["id"])
                sp.append(p["split"])
        y, sp, sids = np.array(y), np.array(sp), np.array(sids)
        for l in layers:
            X = torch.stack(H[l]).float()
            D_ = X.shape[1]
            tr, va, te = (np.flatnonzero(sp == s) for s in ("train", "val", "test"))
            fit = None
            for dev in ("cuda", "cpu"):
                try:
                    rfm = DualRFM(bandwidth=5000.0 * (D_ / 327680) ** 0.5, reg=1e-3, center_grads=False,
                                  center_data=True, normalize=True, device=dev, verbose=False)
                    fit = rfm.fit(X[tr], torch.from_numpy(y[tr]).float(), X[va], torch.from_numpy(y[va]).float(),
                                  n_iters=5, top_k=5, early_stop=True, early_stop_threshold=1.1)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            d = get_direction(fit, topk=1).float().cpu()
            o = ctx.dirs[l].float()
            r = dict(test_auc=float(narfm48.auc((X[te] @ d).numpy(), y[te])),
                     cos_orig=float(torch.nn.functional.cosine_similarity(d, o, dim=0)))
            diffs = []
            for p in diag_pairs():
                sh, bl = load_pair(p["id"])
                blur, focus = pair_regions(sh, bl)
                zt = D.noised(sh, p["id"], k)
                x0c, _ = D.x0_step(zt, k, None)
                mt = PairMeter(ctx.M, D.decode(x0c), blur, focus)
                e_band = dict(act=True, gamma=0.0, layer=l, d=d.cuda(), w=C.W_HOOK, s=C.S_BASE)
                a, _ = D.x0_step(zt, k, e_band)
                b, _ = D.x0_step(zt, k, edit_cfg(D, l, "act", 1.0, 1))
                ra, rb = mt(D.decode(a))["r"], mt(D.decode(b))["r"]
                diffs.append(dict(pair=p["id"], band=ra, orig=rb))
            r["immediate"] = diffs
            res.setdefault(l, {})[k] = r
            log(f"s3 band {l} k={k}: AUC {r['test_auc']:.3f}, cos orig {r['cos_orig']:+.3f}")
            torch.save(d, OUTN / "s3" / f"band_{l}_k{k}.pt")
    for l in layers:
        hooks[l].capture = False
    return res


# ================================================================ Stage 4
SCREEN = ["d01", "d03", "d04", "d05"]
LAST = {"last5": list(range(45, 50)), "last10": list(range(40, 50)), "last20": list(range(30, 50))}


def layer_mask(cid, layer, sd):
    R = Mx.load_regions(RN.reg_path("dev", cid))
    bg = torch.from_numpy(R["background"].astype(np.float32))[None, None]
    shape = {"mid": 8, "attn": 16, "late": 32}[layer]
    return torch.nn.functional.adaptive_avg_pool2d(bg, shape)[0, 0]


def s4_key(cfg):
    return f"s4|{cfg['layer']}|{cfg['spatial']}|{cfg['timing']}|{cfg['dir']}|m{cfg['m']:g}"


def s4_run(ctx, cid, cfg, recs, path):
    key = f"{cid}|{s4_key(cfg)}"
    if key in recs:
        return recs[key]
    sd = ctx.sd
    _, prompt, noun, seed = RN.cases("dev")[cid]
    d = ctx.dirs[cfg["layer"]] if cfg["dir"] == "learned" else C.seeded_random_direction(ctx.dirs[cfg["layer"]].numel(), 777)
    h = sd.hook(cfg["layer"])
    h.mask = layer_mask(cid, cfg["layer"], sd) if cfg["spatial"] == "masked" else None
    h.mask_ratio = []
    try:
        a, info = sd.sample(prompt, seed, dict(layer=cfg["layer"], d=d.cuda(), w=C.W_HOOK, s=C.S_BASE * cfg["m"],
                                               gamma=0.0, steps=LAST[cfg["timing"]], na=None))
    finally:
        h.mask = None
    img_p = OUTN / "s4" / "images" / s4_key(cfg).replace("|", "_") / f"{cid}.png"
    img_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(img_p)
    S = RN.scorer(ctx, "dev", cid)
    m = S.score(np.asarray(a).astype(np.float64))
    Mx.judge(m, RN.rules())
    rec = dict(key=key, case=cid, cfg=cfg, mask_ratio=float(np.mean(h.mask_ratio)) if h.mask_ratio else 1.0,
               hook_applied=info.get("hook_applied"), **m)
    rec["target_err"] = abs(rec["r"] - C.T_BLUR) if rec["measurable"] else float("inf")
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")
    recs[key] = rec
    return rec


def s4(ctx, L, layer):
    if done("s4"):
        return jload(stage_file("s4"))
    L.stage = "s4"
    path = OUTN / "s4" / "records.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    recs = {}
    if path.exists():
        for ln in path.open():
            r = json.loads(ln)
            recs[r["key"]] = r
    cfgs = [dict(layer=layer, spatial=sp, timing=t, dir=dr, m=m) for sp in ("original", "masked")
            for t in LAST for m in (1.0, 2.0) for dr in ("learned", "random")]
    for cfg in cfgs:
        if not L.ok("s4"):
            finish("s4", status="capped_in_screen")
            return jload(stage_file("s4"))
        for cid in SCREEN:
            s4_run(ctx, cid, cfg, recs, path)
    screen = []
    for cfg in cfgs:
        if cfg["dir"] != "learned":
            continue
        R = [recs[f"{c}|{s4_key(cfg)}"] for c in SCREEN]
        Q = [recs[f"{c}|{s4_key(dict(cfg, dir='random'))}"] for c in SCREEN]
        ont_pres = sum(r["on_target"] and r["preserved"] for r in R)
        better = sum(r["target_err"] < q["target_err"] for r, q in zip(R, Q))
        screen.append(dict(cfg=cfg, ont_pres=ont_pres, better_than_random=better,
                           err_med=float(np.median([r["target_err"] for r in R])),
                           scene_med=float(np.median([r["scene"] for r in R])),
                           mask_ratio=float(np.mean([r["mask_ratio"] for r in R])),
                           passes=bool(ont_pres >= 3 and better >= 3)))
    passing = sorted([s for s in screen if s["passes"]], key=lambda s: (-s["ont_pres"], s["err_med"], s["scene_med"]))
    (OUTN / "s4" / "screen.json").write_text(json.dumps(screen, indent=1, default=float))
    if not passing:
        finish("s4", status="no configuration passed screening", screen=screen)
        return jload(stage_file("s4"))
    sel = passing[0]["cfg"]
    txt = json.dumps(sel, sort_keys=True)
    (OUTN / "s4" / "selection.json").write_text(txt)
    log(f"s4 selection frozen: {txt} sha256 {hashlib.sha256(txt.encode()).hexdigest()}")
    el = RN.eligible_cases("dev")
    for dr in ("learned", "random"):
        for cid in el:
            if not L.ok("s4"):
                finish("s4", status="capped_in_expansion", selection=sel, screen=screen)
                return jload(stage_file("s4"))
            s4_run(ctx, cid, dict(sel, dir=dr), recs, path)
    R = [recs[f"{c}|{s4_key(dict(sel, dir='learned'))}"] for c in el]
    Q = [recs[f"{c}|{s4_key(dict(sel, dir='random'))}"] for c in el]
    ont_pres = sum(r["on_target"] and r["preserved"] for r in R)
    res = dict(n=len(R), ont_pres=ont_pres, measurable=sum(r["measurable"] for r in R),
               unmeasurable=sum(not r["measurable"] for r in R),
               random_ont_pres=sum(q["on_target"] and q["preserved"] for q in Q),
               provisional_success=bool(ont_pres >= 7))
    finish("s4", status="expanded", selection=sel, screen=screen, expansion=res)
    return jload(stage_file("s4"))


# ================================================================ smoke (new code paths, before Stage 1)
def smoke(ctx):
    """One pair / one prompt through every new code path; outputs go to smoke/, never into results."""
    f = OUTN / "smoke.json"
    if f.exists():
        return json.loads(f.read_text())
    import traceback
    res = {}
    try:
        D = Diag(ctx)
        kc, sig = k_collect(ctx.sd)
        p = diag_pairs()[0]
        sh, bl = load_pair(p["id"])
        blur, focus = pair_regions(sh, bl)
        zt = D.noised(sh, p["id"], kc)
        imm0, fin0, _ = D.run(zt, kc, None, False)
        mi = PairMeter(ctx.M, imm0, blur, focus)
        zi, zf_, _ = D.run(zt, kc, dict(act=True, gamma=0.0, layer="mid", d=D.direction("mid", "learned"), w=0.0,
                                         s=C.S_BASE), True)
        res["zero_exact"] = bool(np.array_equal(zi, imm0) and np.array_equal(zf_, fin0))
        for comp in ("act", "na", "full", "rand_full"):
            imm, fin, info = D.run(zt, kc, edit_cfg(D, "attn", comp, 1.0, 1), True)
            res[comp] = dict(imm=mi(imm), info=info)
        res["disk3"] = mi(Mx.disk_blur(imm0, 3.0))["r"]
        res["blur_px"], res["focus_px"], res["tiles"] = int(blur.sum()), int(focus.sum()), len(mi.tiles)
        h = ctx.sd.hook("late")
        h.capture = True
        ctx.sd.eps(zt, ctx.sd.ts[8], D.empty)
        res["capture_shape"] = list(h.last.shape)
        h.capture = False
        h = ctx.sd.hook("attn")
        h.mask, h.mask_ratio = layer_mask("d01", "attn", ctx.sd), []
        _, prompt, noun, seed = RN.cases("dev")["d01"]
        a, info = ctx.sd.sample(prompt, seed, dict(layer="attn", d=ctx.dirs["attn"].cuda(), w=C.W_HOOK, s=C.S_BASE,
                                                   gamma=0.0, steps=LAST["last5"], na=None))
        h.mask = None
        res["masked_hook_applied"] = info.get("hook_applied")
        res["mask_ratio"] = float(np.mean(h.mask_ratio))
        res["masked_score"] = RN.scorer(ctx, "dev", "d01").score(np.asarray(a).astype(np.float64))
        res["ok"] = bool(res["zero_exact"] and res["masked_hook_applied"] == 5)
    except Exception as e:
        res = dict(ok=False, error=repr(e), tb=traceback.format_exc()[-3000:])
    f.write_text(json.dumps(res, indent=1, default=float))
    log(f"smoke: ok={res.get('ok')} {res.get('error', '')}")
    return res


# ================================================================ main
def main():
    OUTN.mkdir(parents=True, exist_ok=True)
    L = Ledger()
    ctx = RN.Ctx()
    log(f"session on {L.sess['gpu']}; ledger total {L.total():.2f} h")
    with open(OUT1 / "gpu_sessions.jsonl", "a") as fh:
        n = sum(1 for _ in open(OUT1 / "records.jsonl")) if (OUT1 / "records.jsonl").exists() else 0
        fh.write(json.dumps(dict(gpu=L.sess["gpu"], start=L.sess["start"], records_before=n)) + "\n")
    L.stage = "s2"
    sm = smoke(ctx)
    r1 = s1(ctx, L)
    layers = r1["top_layers"]
    if not sm.get("ok"):
        for st in ("s2", "s3", "s4"):
            if not done(st):
                finish(st, status="skipped", why="smoke failed: " + str(sm.get("error", "zero edit or masked hook check")))
        (OUTN / "DONE").write_text(json.dumps(dict(total_h=L.total(), smoke_failed=True)))
        log("##### PROGRAM DONE (new stages skipped: smoke failed)")
        return
    log(f"Stage 2 layers: {layers}")
    r2 = s2(ctx, L, layers)
    r3 = s3(ctx, L, layers, r2)
    if r2.get("status") == "done" and r2.get("valid") and r2.get("credible"):
        cl = sorted({c["layer"] for c in r2["credible"]}, key=lambda l: layers.index(l))
        r4 = s4(ctx, L, cl[0])
    else:
        why = "Stage 2 invalid (checks failed)" if not r2.get("valid") else "no credible learned blur response"
        if not done("s4"):
            finish("s4", status="skipped", why=why)
    L.stage = None
    L.tick()
    (OUTN / "DONE").write_text(json.dumps(dict(total_h=L.total(), stage_h=L.d["stage_h"]), default=float))
    log(f"##### PROGRAM DONE, {L.total():.2f} GPU h")


if __name__ == "__main__":
    main()
