"""Study 14 Amendment 1 (README): validate edge_abs on development/control images, then score the B1-vs-B0 confirmation.
usage: python amend514.py validate     -> <OUT>/amend/validate.json  (CPU; development + synthetic controls only)
       python amend514.py jobs         -> <OUT>/amend/bd_conf.json   (confirmation renders, no zero requests)
       python amend514.py confirm      -> <OUT>/amend/confirm.json
"""
import os
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common514 as C  # noqa: E402
import score514 as S  # noqa: E402

M40 = C.C13.M40
m18 = C.C13.m18


def bands(case):
    din, dout = distance_transform_edt(case.region), distance_transform_edt(~case.region)
    return (din > 0) & (din <= 6), (dout >= 2) & (dout <= 12)


def edge_abs(case, y, E):
    return M40._hfr(M40.hf(y), M40.hf(case.x), E)


def halo(case, y, depth):
    if depth is None:
        return M40.boundary(case.x, y, case.region, case.ev)["halo_sharp"]
    return M40.boundary(case.x, y, case.region, case.ev, depth[0], depth[1])["halo_sharp"]


def cases(case):
    x, R = case.x, case.region
    xl = C.lin(x)
    E, ring = bands(case)
    out = [("identity", "correct", x)]
    for r in (4.0, 8.0, 12.0):
        b = m18.blur(xl, m18.disk(r))
        out.append((f"bgblur_r{r:g}", "correct", C.srgb(np.where(R[..., None], xl, b))))
    for sg in (0.7, 1.0):
        g = np.stack([gaussian_filter(xl[..., c], sg) for c in range(3)], -1)
        out.append((f"edge_soft_{sg}", "soft", C.srgb(np.where(E[..., None], g, xl))))
    g = np.stack([gaussian_filter(xl[..., c], 1.0) for c in range(3)], -1)
    out.append(("edge_sharpen", "sharp", C.srgb(np.where(E[..., None], xl + (xl - g), xl))))
    b8 = m18.blur(xl, m18.disk(8.0))
    out.append(("halo", "halo", C.srgb(np.where((R | ring)[..., None], xl, b8))))
    return out, E


def validate():
    dec = C.jload(f"{HERE}/focus514.json")["decisions"]
    sp = C.jload(f"{C.G13}/data/splits513.json")
    real = [s for s in sp["test"] if dec[s]["decision"] != "exclude"]
    syn = C.SYN_DEV
    if C.SMOKE:
        real, syn = real[:2], syn[:1]
    rows = []
    for kind, ss in (("real", real), ("syn", syn)):
        for s in ss:
            k = C.Case(kind, s)
            dep = S.real_depth(s, k) if kind == "real" else None
            cs, E = cases(k)
            for name, typ, y in cs:
                rows.append(dict(kind=kind, scene=s, case=name, type=typ, edge_abs=edge_abs(k, y, E), halo=halo(k, y, dep)))
            print("validate", kind, s, flush=True)
    rv = lambda t: [q["edge_abs"] for q in rows if q["kind"] == "real" and q["type"] == t]  # noqa: E731
    lo = (min(rv("correct")) + max(rv("soft"))) / 2 if max(rv("soft")) < min(rv("correct")) else None
    hi = (max(rv("correct")) + min(rv("sharp"))) / 2 if min(rv("sharp")) > max(rv("correct")) else None
    ok = lambda v: (lo is None or v >= lo) and (hi is None or v <= hi)  # noqa: E731
    corr = [ok(q["edge_abs"]) for q in rows if q["type"] == "correct"]
    bad = [not ok(q["edge_abs"]) for q in rows if q["type"] in ("soft", "sharp")]
    hc = [abs(q["halo"]) for q in rows if q["type"] == "correct" and np.isfinite(q["halo"])]
    hh = [q["halo"] for q in rows if q["type"] == "halo" and np.isfinite(q["halo"])]
    gate = dict(lo=lo, hi=hi, correct_pass=float(np.mean(corr)), defect_fail=float(np.mean(bad)),
                halo_correct_max=float(max(hc)) if hc else float("nan"), halo_injected_min=float(min(hh)) if hh else float("nan"),
                halo_edge_abs_pass=float(np.mean([ok(q["edge_abs"]) for q in rows if q["type"] == "halo"])))
    gate["edge_abs_valid"] = bool(lo is not None and hi is not None and gate["correct_pass"] >= 0.95 and gate["defect_fail"] >= 0.95)
    gate["halo_valid"] = bool(hh and hc and gate["halo_injected_min"] >= 2 * gate["halo_correct_max"])
    C.jdump(dict(gate=gate, rows=rows), f"{C.OUT}/amend/validate.json")
    print("edge_abs gate", gate, flush=True)


def jobs():
    js = [j for j in C.jload(f"{C.OUT}/jobs/bd_conf.json") if "zero" not in j["tag"].lower()]
    C.jdump(js, f"{C.OUT}/amend/bd_conf.json")
    print(len(js), "confirmation renders", flush=True)


def confirm():
    v = C.jload(f"{C.OUT}/amend/validate.json")["gate"]
    rows = []
    for kind, s, fb, _ in S.cells("conf"):
        k = C.Case(kind, s)
        dep = S.real_depth(s, k) if kind == "real" else None
        _, E = bands(k), None
        E = bands(k)[0]
        for r in S.lv:
            b = C.img(fb(s, r))
            A = C.arms(k.x, b, None, k.M)
            R = k.ref(r) if kind == "syn" else None
            for a in ("B0", "B1"):
                q = dict(kind=kind, scene=s, r=r, arm=a, **S.measure(k, A[a], r, kind, R, dep))
                q["edge_abs"] = edge_abs(k, A[a], E)
                q["edge_pass"] = bool((v["lo"] is None or q["edge_abs"] >= v["lo"]) and (v["hi"] is None or q["edge_abs"] <= v["hi"]))
                if kind == "syn":
                    q["halo"] = halo(k, A[a], None)
                rows.append(q)
        print("confirm", kind, s, flush=True)
    jd = C.boot([x - y for x, y in zip(S.scene_mean(rows, "B1", "joint"), S.scene_mean(rows, "B0", "joint"))])
    ot = lambda a: np.mean(S.scene_mean(rows, a, "on_target"))  # noqa: E731
    dr = [abs(q["r_hat"] - p["r_hat"]) for q in rows if q["arm"] == "B1" for p in rows if p["arm"] == "B0" and p["scene"] == q["scene"]
          and p["r"] == q["r"] and np.isfinite(q["r_hat"]) and np.isfinite(p["r_hat"])]
    c = {"1_joint": bool(jd["est"] >= 0.25 and jd["lo"] > 0),
         "2_blur": bool(ot("B1") >= ot("B0") - 0.05 and (np.median(dr) if dr else 0) <= 0.5),
         "3_no_oversharp": bool(np.mean([q["oversharp"] for q in rows if q["arm"] == "B1"]) <= 0.10)}
    ep = lambda a: np.mean([q["edge_pass"] for q in rows if q["arm"] == a and q["kind"] == "real"])  # noqa: E731
    h = S.paired(rows, "B1", "B0", "halo", "real")
    band = S.paired(rows, "B1", "B0", "band", "syn")
    base = np.median([q["band"] for q in rows if q["arm"] == "B0" and q["kind"] == "syn"])
    parts = dict(edge_pass_B1=float(ep("B1")), edge_pass_B0=float(ep("B0")), halo_paired_median=float(np.nanmedian(h)),
                 band_paired_median=float(np.median(band)), band_limit=float(0.10 * base))
    if v["edge_abs_valid"]:                                         # README Amendment 1
        c["4_no_boundary_harm"] = bool(parts["halo_paired_median"] <= 0.05 and parts["band_paired_median"] <= parts["band_limit"]
                                       and parts["edge_pass_B1"] >= parts["edge_pass_B0"] - 0.05)
    else:                                                           # edge_abs failed its gate: boundaries descriptive only,
        c["4_no_boundary_harm"] = None                              # no "no boundary harm" claim
    confirmed = bool(all(v_ for v_ in c.values() if v_ is not None))
    sec = {a: dict(thin=float(np.nanmedian([q["thin"] for q in rows if q["arm"] == a and q["kind"] == "real"])),
                   edge_abs=float(np.median([q["edge_abs"] for q in rows if q["arm"] == a])),
                   seam=float(np.nanmedian([q["seam"] for q in rows if q["arm"] == a]))) for a in ("B0", "B1")}
    C.jdump(dict(joint_diff=jd, conditions=c, boundary_parts=parts, edge_abs_valid=v["edge_abs_valid"], confirmed=confirmed,
                 secondary=sec, summary=S.summary(rows, ["B0", "B1"]), rows=rows), f"{C.OUT}/amend/confirm.json")
    print("confirmation", dict(joint_diff=jd, conditions=c, parts=parts, confirmed=confirmed), flush=True)


if __name__ == "__main__":
    {"validate": validate, "jobs": jobs, "confirm": confirm}[sys.argv[1]]()
