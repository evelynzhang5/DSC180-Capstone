"""Study 14 scoring (CPU, saved outputs). README: Stage 0 checks, Stage A audit, Stage B selection, Stage C decision.
usage: python score514.py stage0 | stageA | stageB | stageC
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import shift as ndshift

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common514 as C  # noqa: E402

dec = C.jload(f"{HERE}/focus514.json")["decisions"]
sp = C.jload(f"{C.G13}/data/splits513.json")
keep = lambda s: dec[s]["decision"] != "exclude"  # noqa: E731
lv = C.LEVELS[:1] if C.SMOKE else C.LEVELS
cal = C.jload(f"{C.X12}/A0/calib512.json")["K"]


def lg(h):
    return float(abs(np.log(max(h, 1e-6))))


def real_depth(s, case):
    d = np.load(f"{C.G13}/data/depth/{s}_pred.npy").astype(np.float32)
    H, W = case.shape
    d = np.asarray(Image.fromarray(d).resize((W, H), resample=Image.BILINEAR)).astype(np.float64)
    return d, float(np.median(d[case.region]))


def measure(case, y, r, kind, R=None, depth=None):
    p = case.pres(y)
    rh = case.blur(y)
    q = dict(r_hat=rh, on_target=C.C13.on_target(rh, r) if r else None, hf=p["hf_ratio"], loghf=lg(p["hf_ratio"]),
             detail=p["detail"], colour_shift=p["colour_shift"], preserved=C.preserved(p), oversharp=bool(p["hf_ratio"] > C.OVERSHARP))
    q["joint"] = bool(q["on_target"] and q["preserved"]) if r else None
    if kind == "real":
        b = C.C13.M40.boundary(case.x, y, case.region, case.ev, depth[0], depth[1])
        q.update(halo=b["halo_sharp"], thin=b["thin_loss"], seam=C.seam(y, case.x, case))
    else:
        q.update(C.band_err(y, R, case))
        q["seam"] = C.seam(y, C.srgb(R), case)
    return q


# ------------------------------------------------------------------ Stage 0
def stage0():
    out = dict(identity=[], seam_correct=[], seam_injected=[])
    for s in [s for s in sp["test"] if keep(s)][:4]:
        k = C.Case("real", s)
        out["identity"].append(dict(scene=s, preserved=C.preserved(k.pres(k.x)), hf=k.pres(k.x)["hf_ratio"]))
    rng = np.random.default_rng(0)
    for s in (C.SYN_DEV[:1] if C.SMOKE else C.SYN_DEV):
        k = C.Case("syn", s)
        for r in lv:
            R = k.ref(r)
            Rs = C.srgb(R)
            out["seam_correct"].append(C.seam(np.clip(Rs + rng.normal(0, 1.0, Rs.shape), 0, 255), Rs, k))
            sh = np.stack([ndshift(R[..., c], (2, 2), mode="nearest") for c in range(3)], -1)
            inj = C.srgb(k.region[..., None] * R + (1 - k.region[..., None]) * sh)
            out["seam_injected"].append(C.seam(inj, Rs, k))
    mc = max(abs(v) for v in out["seam_correct"])
    out["seam_valid"] = bool(min(out["seam_injected"]) >= 2 * mc)
    out["identity_ok"] = all(q["preserved"] for q in out["identity"])
    C.jdump(out, f"{C.OUT}/stage0.json")
    print("Stage 0: identity ok", out["identity_ok"], "seam valid", out["seam_valid"],
          f"(correct max {mc:.4f}, injected min {min(out['seam_injected']):.4f})", flush=True)


# ------------------------------------------------------------------ Stage A
def p1(x):
    im = Image.fromarray(x.astype(np.uint8))
    w, h = im.size
    s = 1024 / min(w, h) if min(w, h) < 1024 else 1.0
    W2, H2 = int(round(w * s / 64)) * 64, int(round(h * s / 64)) * 64
    return np.asarray(im.resize((W2, H2), Image.LANCZOS).resize((w, h), Image.LANCZOS)).astype(np.float64)


def stageA():
    rows = []
    audit = [("real", s) for s in C.AUDIT if keep(s)] + [("syn", s) for s in C.SYN_DEV[:4]]
    if C.SMOKE:
        audit = audit[:1] + [a for a in audit if a[0] == "syn"][:1]
    for kind, s in audit:
        k = C.Case(kind, s)
        paths = {"P1": p1(k.x), "P2": C.img(f"{C.OUT}/render/audit/{s}/P2.png"),
                 "P2fp32": C.img(f"{C.OUT}/render/audit/{s}/P2fp32.png")}
        if kind == "real":
            paths["P3"] = C.img(f"{C.G13}/render/q2/{s}/BDzero.png")
            p4 = [C.img(f"{C.G13}/render/q2/{s}/BDmono_r{r:g}.png") for r in lv]
        else:
            paths["P3"] = C.img(f"{C.OUT}/render/syn/{s}/zero.png")
            p4 = [C.img(f"{C.X12}/render/{s}/PBD_r{r:g}_s0.png") for r in lv]
        q = {}
        for name, y in paths.items():
            p = k.pres(y)
            q[name] = dict(hf=p["hf_ratio"], loghf=lg(p["hf_ratio"]), detail=p["detail"], colour_shift=p["colour_shift"],
                           preserved=C.preserved(p), bg_blur=k.blur(y))
        pp = [k.pres(y) for y in p4]
        q["P4"] = dict(hf=float(np.mean([p["hf_ratio"] for p in pp])), loghf=float(np.mean([lg(p["hf_ratio"]) for p in pp])),
                       detail=float(np.mean([p["detail"] for p in pp])), preserved=float(np.mean([C.preserved(p) for p in pp])))
        inc = dict(preprocessing=q["P1"]["loghf"], vae=q["P2"]["loghf"] - q["P1"]["loghf"],
                   denoiser_zero=q["P3"]["loghf"] - q["P2"]["loghf"], blur_request=q["P4"]["loghf"] - q["P3"]["loghf"],
                   vae_precision=q["P2"]["loghf"] - q["P2fp32"]["loghf"])
        rows.append(dict(kind=kind, scene=s, paths=q, increments=inc))
        print("audit", s, {n: round(v["hf"], 3) for n, v in q.items()}, flush=True)
    pooled = {}
    for kind in ("real", "syn"):
        rr = [r for r in rows if r["kind"] == kind]
        if rr:
            tot = np.median([r["paths"]["P4"]["loghf"] for r in rr])
            pooled[kind] = {k_: dict(median=float(np.median([r["increments"][k_] for r in rr])),
                                     share_of_P4=float(np.median([r["increments"][k_] for r in rr]) / tot) if tot else float("nan"))
                            for k_ in rows[0]["increments"]}
            pooled[kind]["median_hf"] = {n: float(np.median([r["paths"][n]["hf"] for r in rr])) for n in rr[0]["paths"]}
    C.jdump(dict(rows=rows, pooled=pooled), f"{C.OUT}/stageA.json")
    print("pooled", pooled, flush=True)


# ------------------------------------------------------------------ Stage B / C
def cells(setname):
    """[(kind, scene, r, case, x-only measurement inputs)] for development or confirmation."""
    out = []
    if setname == "dev":
        real = [s for s in sp["test"] if keep(s)]
        syn = C.SYN_DEV
        rb = lambda s, r: f"{C.G13}/render/q2/{s}/BDmono_r{r:g}.png"  # noqa: E731
        rz = lambda s: f"{C.G13}/render/q2/{s}/BDzero.png"  # noqa: E731
        sb = lambda s, r: f"{C.X12}/render/{s}/PBD_r{r:g}_s0.png"  # noqa: E731
    else:
        real = [s for s in sp["confirm"] if keep(s)]
        syn = C.SYN_CONF
        rb = lambda s, r: f"{C.OUT}/render/real/{s}/BDmono_r{r:g}.png"  # noqa: E731
        rz = lambda s: f"{C.OUT}/render/real/{s}/BDzero.png"  # noqa: E731
        sb = lambda s, r: f"{C.OUT}/render/syn/{s}/PBD_r{r:g}.png"  # noqa: E731
    if C.SMOKE:
        real, syn = real[:1], syn[:1]
    for s in real:
        out.append(("real", s, rb, rz))
    for s in syn:
        out.append(("syn", s, sb, lambda s_: f"{C.OUT}/render/syn/{s_}/zero.png"))
    return out


def score_set(setname, armset):
    rows = []
    for kind, s, fb, fz in cells(setname):
        k = C.Case(kind, s)
        dep = real_depth(s, k) if kind == "real" else None
        z = C.img(fz(s))
        for r in lv:
            b = C.img(fb(s, r))
            A = C.arms(k.x, b, z, k.M)
            R = k.ref(r) if kind == "syn" else None
            for a in armset:
                rows.append(dict(kind=kind, scene=s, r=r, arm=a, **measure(k, A[a], r, kind, R, dep)))
            if "B3" in armset:                                      # B3 assumption test
                xl, bl, zl = C.lin(k.x), C.lin(b), C.lin(z)
                m = k.interior
                c = np.corrcoef((xl - zl)[m].ravel(), (xl - bl)[m].ravel())[0, 1] if m.any() else np.nan
                rows.append(dict(kind=kind, scene=s, r=r, arm="assumption", corr=float(c)))
        print(setname, s, flush=True)
    return rows


def scene_mean(rows, arm, key, kind=None):
    ss = sorted({q["scene"] for q in rows if q["arm"] == arm and (kind is None or q["kind"] == kind)})
    return [float(np.mean([bool(q[key]) if isinstance(q[key], (bool, np.bool_)) or q[key] is None else q[key]
                           for q in rows if q["arm"] == arm and q["scene"] == s])) for s in ss]


def paired(rows, a, b, key, kind):
    ss = sorted({q["scene"] for q in rows if q["kind"] == kind and q["arm"] == a})
    out = []
    for s in ss:
        va = [q[key] for q in rows if q["arm"] == a and q["scene"] == s]
        vb = [q[key] for q in rows if q["arm"] == b and q["scene"] == s]
        out.append(float(np.nanmean(va) - np.nanmean(vb)))
    return out


def conditions(rows, a, seam_valid):
    c = {}
    ot = lambda x: np.mean(scene_mean(rows, x, "on_target"))  # noqa: E731
    ps = lambda x: np.mean(scene_mean(rows, x, "preserved"))  # noqa: E731
    dr = [abs(q["r_hat"] - p["r_hat"]) for q in rows if q["arm"] == a for p in rows
          if p["arm"] == "B0" and p["scene"] == q["scene"] and p["r"] == q["r"] and np.isfinite(q["r_hat"]) and np.isfinite(p["r_hat"])]
    c["1_blur"] = bool(ot(a) >= ot("B0") - 0.05 and (np.median(dr) if dr else 0) <= 0.5)
    lh = lambda x: np.median([q["loghf"] for q in rows if q["arm"] == x])  # noqa: E731
    c["2_subject"] = bool(ps(a) >= ps("B0") + 0.30 and lh(a) <= 0.5 * lh("B0"))
    c["3_no_oversharp"] = bool(np.mean([q["oversharp"] for q in rows if q["arm"] == a]) <= 0.10)
    band = paired(rows, a, "B0", "band", "syn")
    base_band = np.median([q["band"] for q in rows if q["arm"] == "B0" and q["kind"] == "syn"])
    h, t = paired(rows, a, "B0", "halo", "real"), paired(rows, a, "B0", "thin", "real")
    c4 = (np.median(band) <= 0.10 * base_band) and (np.nanmedian(h) <= 0.05) and (np.nanmedian(t) <= 0.05)
    if seam_valid:
        c4 = c4 and np.nanmedian(paired(rows, a, "B0", "seam", "real")) <= 0.05
    c["4_no_boundary_harm"] = bool(c4)
    if a != "B1":
        bb = C.boot(paired(rows, a, "B1", "band", "syn"))
        sm = C.boot(paired(rows, a, "B1", "seam", "real")) if seam_valid else dict(hi=np.inf)
        c["5_vs_B1_band"] = bb
        c["5_vs_B1_seam"] = sm
        c["5_beats_B1"] = bool((bb["hi"] < 0 or sm["hi"] < 0) and ps(a) >= ps("B1") - 0.05 and ot(a) >= ot("B1") - 0.05)
        c["5_basis"] = "band" if bb["hi"] < 0 else ("seam" if sm["hi"] < 0 else None)
    return c


def summary(rows, arms):
    s = {}
    for a in arms:
        s[a] = {}
        for kind in ("real", "syn", None):
            name = kind or "all"
            rr = [q for q in rows if q["arm"] == a and (kind is None or q["kind"] == kind)]
            if not rr:
                continue
            s[a][name] = dict(on_target=C.boot(scene_mean(rows, a, "on_target", kind)),
                              preserved=C.boot(scene_mean(rows, a, "preserved", kind)),
                              joint=C.boot(scene_mean(rows, a, "joint", kind)),
                              median_hf=float(np.median([q["hf"] for q in rr])), median_loghf=float(np.median([q["loghf"] for q in rr])),
                              oversharp=float(np.mean([q["oversharp"] for q in rr])))
            if kind == "syn":
                s[a][name]["band"] = float(np.median([q["band"] for q in rr]))
                s[a][name]["interior_err"] = float(np.median([q["interior"] for q in rr]))
            if kind == "real":
                s[a][name]["halo"] = float(np.nanmedian([q["halo"] for q in rr]))
                s[a][name]["thin"] = float(np.nanmedian([q["thin"] for q in rr]))
            s[a][name]["seam"] = float(np.nanmedian([q["seam"] for q in rr]))
    return s


def stageB():
    seam_valid = C.jload(f"{C.OUT}/stage0.json")["seam_valid"]
    rows = score_set("dev", ["B0", "B1", "B2", "B3"])
    cond = {a: conditions(rows, a, seam_valid) for a in ("B1", "B2", "B3")}
    qual = [a for a in ("B2", "B3") if all(cond[a][k] for k in ("1_blur", "2_subject", "3_no_oversharp", "4_no_boundary_harm", "5_beats_B1"))]
    if qual:
        band = {a: np.median([q["band"] for q in rows if q["arm"] == a and q["kind"] == "syn"]) for a in qual}
        sel, basis = min(qual, key=lambda a: band[a]), cond[min(qual, key=lambda a: band[a])]["5_basis"]
    elif all(cond["B1"][k] for k in ("1_blur", "2_subject", "3_no_oversharp", "4_no_boundary_harm")):
        sel, basis = "B1", None
    else:
        sel, basis = None, None
    asm = [q["corr"] for q in rows if q["arm"] == "assumption"]
    C.jdump(dict(conditions=cond, qualifying=qual, selected=sel, basis_vs_B1=basis, seam_valid=seam_valid,
                 b3_assumption=dict(median_corr=float(np.nanmedian(asm)), n=len(asm)), summary=summary(rows, ["B0", "B1", "B2", "B3"]),
                 rows=rows), f"{C.OUT}/stageB.json")
    print("Stage B conditions", {a: {k: v for k, v in c.items() if not isinstance(v, dict)} for a, c in cond.items()}, flush=True)
    print("selected", sel, "basis", basis, "B3 assumption median corr", np.nanmedian(asm), flush=True)


def stageC():
    b = C.jload(f"{C.OUT}/stageB.json")
    sel, basis, seam_valid = b["selected"], b["basis_vs_B1"], b["seam_valid"]
    if sel is None:
        C.jdump(dict(run=False, reason="no arm selected in Stage B"), f"{C.OUT}/stageC.json")
        print("Stage C not run: nothing selected", flush=True)
        return
    arms = sorted({"B0", "B1", sel})
    rows = score_set("conf", arms)
    jd = C.boot([x - y for x, y in zip(scene_mean(rows, sel, "joint"), scene_mean(rows, "B0", "joint"))])
    cond = conditions(rows, sel, seam_valid)
    ok = bool(jd["est"] >= 0.25 and jd["lo"] > 0 and cond["1_blur"] and cond["3_no_oversharp"] and cond["4_no_boundary_harm"])
    if basis == "band":
        ok = ok and cond["5_vs_B1_band"]["hi"] < 0
    elif basis == "seam":
        ok = ok and cond["5_vs_B1_seam"]["hi"] < 0
    C.jdump(dict(run=True, selected=sel, basis_vs_B1=basis, joint_diff_vs_B0=jd, conditions=cond, confirmed=ok,
                 summary=summary(rows, arms), rows=rows), f"{C.OUT}/stageC.json")
    print("Stage C", sel, "joint diff", jd, "confirmed", ok, flush=True)


if __name__ == "__main__":
    {"stage0": stage0, "stageA": stageA, "stageB": stageB, "stageC": stageC}[sys.argv[1]]()
