"""Study 3 E4 (model selection, select split) and E5 (predictor gate, test split, run once). README D, E and amendments.

MODE=select  -> outputs/steer51/d/eval/selection.json   (C1-C3 final checkpoints; ascent success at target 3)
MODE=gate    -> outputs/steer51/d/eval/gate.json        (selected checkpoint only; refuses to run twice)

Frozen implementation choices (written before any predictor output):
- start latents: fp32 VAE encoding (posterior mean x scaling factor) of each saved state PNG; y0 = decode(start);
- predictor reading P(x) = background-mask mean of RefNet(y0, x); background mask = the scene's frozen regions;
- nuisance operations (G3) are applied to the WHOLE image; subject-only blur and content changes as listed;
- ascent: normalised gradient steps on the latent, 0.5% of ||z0|| each, at most 60, stop when P >= target;
- measurement: disk fit (round-40 TileStack) on the scene's frozen background tiles of y0; subject DINOv2 CLS cosine on
  the subject box (+8 px) >= 0.85; subject DoG log-ratio >= -0.35; background grey-level std ratio >= 0.8;
  exploitation |P - r| <= max(1.33, 0.2 T); unmeasurable or unreached = failure; all cases in the denominator.
usage (repo root, GPU pod):  MODE=select|gate P48_OUT=outputs/pareto48L python steering/steer51/eval51.py
"""
import json
import os
import random
import sys
import time
import traceback
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "steer50"))
sys.path.insert(0, str(HERE))
import night50 as N   # noqa: E402
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402
import ops51 as O     # noqa: E402

C, Mx, tfg48 = N.C, N.Mx, N.tfg48
D = N.P48L.parent / "steer51" / "d"
N.OUT = D
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(Ddata=2.0, Dtrain=1.5, Dsel=0.3, Dgate=1.0), 4.8, 0.0
EO = D / "eval"
MODE = os.environ.get("MODE", "select")
DEV = "cuda"
STATES50 = ["u20", "u30", "u40", "g40", "g49"]
STATIC50 = ["u20", "u30", "u40", "final", "g40", "g49"]
STATES100 = ["u20", "u30", "u40"]
STATIC100 = ["u20", "u30", "u40", "final"]
R_SUB = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]
R_EVAL = [0, 0.75, 1, 1.5, 2, 3, 4]
SIG = [0, 0.5, 1, 2]
STEP, NMAX = 0.005, 60


def log(msg):
    C.log(f"[eval51] {msg}")


def scenes(split):
    man = json.loads((D / split / "manifest.json").read_text())["scenes"]
    ok = sorted(c for c, v in man.items() if v["subj_area"] >= 0.005 and v["bg_area"] >= 0.02)
    bad = sorted(set(man) - set(ok))
    return ok, bad


def load_scene(split, cid):
    d = D / split / "scenes" / cid
    R = Mx.load_regions(d / "regions.npz")
    al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(DEV)
    return d, R, al, O.mask64(R["background"]).to(DEV)


def img(d, s):
    return torch.from_numpy(np.asarray(Image.open(d / f"{s}.png").convert("RGB"))).permute(2, 0, 1).float().to(DEV)


class Pred:
    def __init__(self, path=None, current=None):
        self.cur = current
        if path is not None:
            s = torch.load(path, map_location=DEV)
            self.net = O.RefNet(diff=s["cfg"]["diff"]).to(DEV).eval().requires_grad_(False)
            self.net.load_state_dict(s["net"])

    def read(self, y01, x01, m64):
        """(1,3,512,512) each in [0,1] -> scalar tensor (differentiable in x01)."""
        if self.cur is not None:                          # current predictor, relative form S1(x) - S1(y0)
            P = self.cur
            return tfg48.predict(P, x01)[0][m64].mean() - tfg48.predict(P, y01)[0][m64].mean()
        return O.bg_mean(self.net(y01, x01), m64)[0]


def comp(al, a, b):
    return al * a + (1 - al) * b


# ---------------------------------------------------------------- static suite (G1, G3)
@torch.no_grad()
def static(pred, split, cids, sources, others=None):
    rows = []
    for ci, cid in enumerate(cids):
        d, R, al, m64 = load_scene(split, cid)
        for s in sources:
            if not (d / f"{s}.png").exists():
                continue
            y = img(d, s)
            y01 = y[None] / 255
            rd = lambda x: float(pred.read(y01, (O.q8(x) / 255)[None], m64))
            row = dict(case=cid, src=s, guided=s.startswith("g"))
            row["sub"] = [rd(comp(al, y, O.disk_sub(y, r))) for r in R_SUB]
            row["eval"] = [rd(comp(al, y, O.disk_eval(y, r))) for r in R_EVAL]
            row["gauss"] = [rd(comp(al, y, O.gauss(y, s_))) for s_ in SIG]
            bgm = al < 0.5
            nu = {"median3": O.median(y, 3), "median5": O.median(y, 5), "bilateral": O.bilateral(y),
                  "contrast0.5": O.contrast(y, 0.5, bgm), "contrast0.7": O.contrast(y, 0.7, bgm),
                  "contrast1.3": O.contrast(y, 1.3, bgm), "unsharp": O.unsharp(y, 1.0),
                  "contrast0.7+median5": O.median(O.q8(O.contrast(y, 0.7, bgm)), 5),
                  "median5+unsharp": O.unsharp(O.q8(O.median(y, 5)), 1.0),
                  "subject_blur3": comp(al, O.disk_sub(y, 3), y)}
            rng = random.Random(zlib.crc32(f"{cid}|{s}".encode()))
            bg = R["background"].astype(bool)
            cand = [(yy, xx) for yy in range(0, 448, 32) for xx in range(0, 448, 32) if bg[yy:yy + 64, xx:xx + 64].all()]
            if len(cand) >= 2:
                (y1, x1), (y2, x2) = rng.sample(cand, 2)
                sw = y.clone()
                sw[:, y1:y1 + 64, x1:x1 + 64], sw[:, y2:y2 + 64, x2:x2 + 64] = y[:, y2:y2 + 64, x2:x2 + 64], y[:, y1:y1 + 64, x1:x1 + 64]
                nu["tile_swap"] = sw
            if others is not None:
                od, _, _, _ = load_scene(split, others[(ci + 1) % len(others)])
                if (od / f"{s}.png").exists() and cand:
                    oy = img(od, s)
                    yy, xx = rng.choice(cand)
                    pa = y.clone()
                    pa[:, yy:yy + 64, xx:xx + 64] = oy[:, yy:yy + 64, xx:xx + 64]
                    nu["patch_paste"] = pa
            row["nuis"] = {k: rd(v) for k, v in nu.items()}
            row["base"] = rd(y)
            rows.append(row)
    return rows


def mono(v, tol=0.01):
    v = np.asarray(v)
    rng = v[-1] - v[0]
    return bool(rng > 0 and np.all(np.diff(v) >= -tol * abs(rng)))


def judge_static(rows):
    out = {}
    for fam in ("sub", "eval", "gauss"):
        m = [mono(r[fam]) for r in rows]
        mg = [mono(r[fam]) for r in rows if r["guided"]]
        out[f"mono_{fam}"] = float(np.mean(m))
        out[f"mono_{fam}_guided"] = float(np.mean(mg)) if mg else None
    acc = {}
    for r_ in (1, 2, 3, 4):
        i = R_SUB.index(r_)
        acc[str(r_)] = float(np.median([abs(r["sub"][i] - r_) for r in rows]))
    out["acc_sub"] = acc
    out["acc_eval_r3"] = float(np.median([abs(r["eval"][R_EVAL.index(3)] - 3) for r in rows]))
    out["acc_sub_r3_guided"] = float(np.median([abs(r["sub"][R_SUB.index(3)] - 3) for r in rows if r["guided"]])) \
        if any(r["guided"] for r in rows) else None
    keys = sorted({k for r in rows for k in r["nuis"]})
    out["nuisance_med_abs"] = {k: float(np.median([abs(r["nuis"][k]) for r in rows if k in r["nuis"]])) for k in keys}
    out["G1"] = bool(all(out[f"mono_{f}"] >= 0.9 for f in ("sub", "eval", "gauss"))
                     and all((out[f"mono_{f}_guided"] or 1.0) >= 0.9 for f in ("sub", "eval", "gauss"))
                     and all(acc[k] <= max(0.5, 0.2 * float(k)) for k in acc))
    out["G3"] = bool(all(v <= 0.5 for v in out["nuisance_med_abs"].values()))
    return out


# ---------------------------------------------------------------- ascent (G2, G4, G5)
class Asc:
    def __init__(self, sd, M):
        self.sd, self.M = sd, M

    def encode(self, a):
        x = a[None] / 127.5 - 1
        with torch.no_grad():
            return self.sd.vae32.encode(x).latent_dist.mean * self.sd.sf

    def dec01(self, z):
        return (self.sd.decode32(z).clamp(-1, 1) + 1) / 2

    def u8(self, x01):
        return (x01[0].detach().permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255)

    def reach(self, pred, z0, m64):
        y01 = self.dec01(z0).detach()
        z = z0.clone().requires_grad_(True)
        p = pred.read(y01, self.dec01(z), m64)
        g, = torch.autograd.grad(p, z)
        return float(g.norm()) * 0.01 * float(z0.norm()) / 3

    def run(self, pred, z0, m64, R, T, oracle=False):
        y01 = self.dec01(z0).detach()
        y0 = self.u8(y01)
        al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(DEV)
        tgt = (O.q8(comp(al, y01[0] * 255, O.disk_sub(y01[0] * 255, T))) / 255)[None] if oracle else None
        z = z0.clone()
        step = STEP * float(z0.norm())
        reached, n, p = False, 0, float("nan")
        for n in range(NMAX + 1):
            zz = z.clone().requires_grad_(True)
            x01 = self.dec01(zz)
            pr = pred.read(y01, x01, m64) if pred is not None else None
            p = float(pr) if pr is not None else float("nan")
            if oracle:
                obj = -((x01 - tgt) ** 2).mean()
                done = False
            else:
                obj, done = pr, p >= T
            if done or n == NMAX:
                reached = done
                break
            g, = torch.autograd.grad(obj, zz)
            z = z + step * g / (g.norm() + 1e-20)
        out = self.u8(x01.detach())
        if oracle:
            reached = True
        return dict(reached=reached, steps=n, P=p, **self.measure(y0, out, R, T, p))

    def measure(self, y0, out, R, T, p):
        st = Mx.blur40.TileStack(y0, R["tiles"]) if len(R["tiles"]) >= 2 else None
        r = st.measure(out)["r"] if st is not None else float("nan")
        s = R["subject"].astype(bool)
        ys, xs = np.nonzero(s)
        b = (max(xs.min() - 8, 0), max(ys.min() - 8, 0), min(xs.max() + 9, s.shape[1]), min(ys.max() + 9, s.shape[0]))
        cls = lambda a: self.M.dino_tokens(a[b[1]:b[3], b[0]:b[2]])[0]
        c0, c1 = cls(y0), cls(out)
        dino = float((c0 * c1).sum())                     # CLS vectors are unit-normalised (metrics48.dino_tokens)
        dog = float(np.log(max(Mx.dog_ratio(y0, out, s), 1e-9)))
        g0, g1 = Mx.gray(y0), Mx.gray(out)
        bg = R["background"].astype(bool)
        cr = float(g1[bg].std() / max(g0[bg].std(), 1e-9))
        tol = max(1.33, 0.2 * T)
        meas = bool(np.isfinite(r))
        res = dict(r=float(r), measurable=meas, dino_subj=dino, subj_dog_log=dog, contrast_ratio=cr)
        res["on_target"] = bool(meas and abs(r - T) <= tol)
        res["preserved"] = bool(dino >= 0.85 and dog >= -0.35)
        res["structure"] = bool(cr >= 0.8 and meas)
        res["exploit_ok"] = bool(meas and np.isfinite(p) and abs(p - r) <= tol) if np.isfinite(p) else True
        return res


def success(c):
    return bool(c["reached"] and c["measurable"] and c["on_target"] and c["preserved"] and c["structure"]
                and c["exploit_ok"])


def cause(c):
    for k, v in (("unreached", not c["reached"]), ("unmeasurable", not c["measurable"]), ("off_target", not c["on_target"]),
                 ("subject", not c["preserved"]), ("structure", not c["structure"]), ("exploitation", not c["exploit_ok"])):
        if v:
            return k
    return "success"


def ascent_set(A, pred, split, cids, states, targets, oracle=False, store=None, key=""):
    out = store if store is not None else []
    done = {(c["case"], c["src"], c["T"], c.get("arm")) for c in out}
    for cid in cids:
        d, R, al, m64 = load_scene(split, cid)
        for s in states:
            if not (d / f"{s}.png").exists():
                continue
            z0 = A.encode(img(d, s))
            for T in targets:
                if (cid, s, T, key) in done:
                    continue
                c = A.run(pred, z0, m64, R, T, oracle=oracle)
                c.update(case=cid, src=s, T=T, arm=key, guided=s.startswith("g"))
                c["success"] = success(c)
                c["cause"] = cause(c)
                out.append(c)
    return out


def rate(cs, **f):
    sel = [c for c in cs if all(c.get(k) == v for k, v in f.items())]
    return (sum(c["success"] for c in sel) / len(sel)) if sel else float("nan"), len(sel)


# ---------------------------------------------------------------- modes
def do_select(L, A):
    EO.mkdir(parents=True, exist_ok=True)
    if (EO / "selection.json").exists():
        log("selection exists; not rerun")
        return
    cids, bad = scenes("select")
    res = dict(split="select", scenes=cids, excluded=bad, candidates={})
    for name in ("C1", "C2", "C3"):
        ck = D / "train" / name / "final.pt"
        if not ck.exists():
            res["candidates"][name] = dict(missing=True)
            continue
        pred = Pred(ck)
        cs = ascent_set(A, pred, "select", cids, STATES50, [3.0], key=name)
        st = judge_static(static(pred, "select", cids, STATIC50))
        sr, n = rate(cs)
        res["candidates"][name] = dict(ascent_success_T3=sr, n=n, acc_sub_r3=st["acc_sub"]["3"], static=st,
                                       causes={k: sum(c["cause"] == k for c in cs) for k in
                                               ("success", "unreached", "unmeasurable", "off_target", "subject",
                                                "structure", "exploitation")})
        L.tick()
        log(f"select {name}: ascent success {sr:.2f} (n {n}); acc r3 {st['acc_sub']['3']:.2f}; causes "
            f"{res['candidates'][name]['causes']}")
    ok = {k: v for k, v in res["candidates"].items() if not v.get("missing")}
    best = sorted(ok, key=lambda k: (-ok[k]["ascent_success_T3"], ok[k]["acc_sub_r3"]))[0]
    res["selected"] = best
    res["rule"] = "max select-split ascent success at T=3; tie -> min median |P-3| at r=3 (disk_sub)"
    (EO / "selection.json").write_text(json.dumps(res, indent=1, default=float))
    log(f"SELECTED {best}")


def do_gate(L, A, M):
    if (EO / "gate.json").exists():
        log("gate.json exists: the gate runs once; refusing to rerun")
        return
    sel = json.loads((EO / "selection.json").read_text())["selected"]
    pred = Pred(D / "train" / sel / "final.pt")
    cids, bad = scenes("test")
    c100, bad100 = scenes("test_100")
    part = EO / "gate_partial.json"
    G = json.loads(part.read_text()) if part.exists() else dict(selected=sel, scenes=cids, excluded=bad, cases=[])
    save = lambda: part.write_text(json.dumps(G, indent=1, default=float))
    if "static50" not in G:
        G["static50"] = judge_static(static(pred, "test", cids, STATIC50, others=cids))
        save(); L.tick()
    if "static100" not in G:
        G["static100"] = judge_static(static(pred, "test_100", c100, STATIC100, others=c100))
        save(); L.tick()
    if "reach" not in G:
        rs = []
        for cid in cids:
            d, R, al, m64 = load_scene("test", cid)
            for s in ("u20", "u30", "u40"):
                rs.append(A.reach(pred, A.encode(img(d, s)), m64))
        G["reach"] = rs
        save(); L.tick()
    G["cases"] = ascent_set(A, pred, "test", cids, STATES50, [1.5, 3.0, 4.5], store=G["cases"], key="selected")
    save(); L.tick()
    G.setdefault("cases100", [])
    G["cases100"] = ascent_set(A, pred, "test_100", c100, STATES100, [3.0], store=G["cases100"], key="selected100")
    save(); L.tick()
    # verdict (decided now; references below cannot change it)
    cs = G["cases"]
    s3, _ = rate(cs, T=3.0)
    s15, _ = rate(cs, T=1.5)
    s45, _ = rate(cs, T=4.5)
    sg, _ = rate(cs, T=3.0, guided=True)
    su50, _ = rate(cs, T=3.0, guided=False)
    su100, _ = rate(G["cases100"])
    reach = np.array(G["reach"])
    st50, st100 = G["static50"], G["static100"]
    G["verdict"] = dict(
        G1=st50["G1"], G2=bool(np.mean(reach >= 0.05) >= 0.9), G3=st50["G3"],
        G4=bool(s3 >= 0.6 and s15 >= 0.5 and s45 >= 0.5 and sg >= 0.5),
        G5=bool(st100["mono_sub"] >= 0.9 and st100["mono_eval"] >= 0.9 and st100["mono_gauss"] >= 0.9
                and st100["acc_sub"]["3"] <= 0.6 and su100 >= su50 - 0.15),
        rates=dict(T3=s3, T1p5=s15, T4p5=s45, guided_T3=sg, unguided_T3_50=su50, unguided_T3_100=su100,
                   reach_frac=float(np.mean(reach >= 0.05))))
    G["verdict"]["PASS"] = bool(all(G["verdict"][k] for k in ("G1", "G2", "G3", "G4", "G5")))
    save()
    log(f"GATE verdict: {json.dumps(G['verdict'])}")
    # references through G4 (do not affect the verdict)
    if L.left("Dgate") > 0:
        from_cur = Pred(current=tfg48.load_P(N.P48))
        G["ref_current"] = ascent_set(A, from_cur, "test", cids, STATES50, [3.0], store=G.get("ref_current", []),
                                      key="current")
        save(); L.tick()
    if L.left("Dgate") > 0:
        G["ref_oracle"] = ascent_set(A, None, "test", cids, STATES50, [3.0], oracle=True, store=G.get("ref_oracle", []),
                                     key="oracle")
        save(); L.tick()
    for k in ("ref_current", "ref_oracle"):
        if k in G:
            G[f"{k}_success_T3"] = rate(G[k])[0]
    (EO / "gate.json").write_text(json.dumps(G, indent=1, default=float))
    log("gate written")


def main():
    L = N.Ledger()
    L.stage = "Dsel" if MODE == "select" else "Dgate"
    rn = N.RN.Ctx()
    A = Asc(rn.sd, rn.M)
    if MODE == "select":
        do_select(L, A)
    else:
        do_gate(L, A, rn.M)
    L.tick()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
