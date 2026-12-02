"""Study 13 Q1 (CPU): validate the measurements on these inputs; set and gate the preservation rule (README: Q1).

Threshold rule (README, made mechanical): per measure, the midpoint between the most extreme should-pass value
(development scenes) and the least extreme value of the should-fail cases that measure targets:
  hf_ratio low   targets softening (whole and subject-only, sigma 0.7 / 1.0) and whole-image blur r 4
  hf_ratio high  targets sharpening
  detail         targets scene replacement
  colour_shift   targets scene replacement
A side whose groups overlap on development scenes is dropped (None). Gate on TEST inputs: >= 95% of should-pass
cases pass and >= 95% of should-fail cases fail; V2 recovered within tolerance in >= 90% of measurable cells.
usage: python q1513.py   -> <OUT>/Q1/q1513.json, <OUT>/data/realblur513.json
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common513 as C  # noqa: E402

sp = C.jload(f"{C.D}/splits513.json")
reg = C.jload(f"{C.D}/regions40.json")
dev, test = sp["dev"], sp["test"]
allsc = dev + test


def gblur(x255, s, m=None):
    xl = C.lin(x255)
    b = np.stack([gaussian_filter(xl[..., c], s) for c in range(3)], -1)
    if m is not None:
        b = m[..., None] * b + (1 - m[..., None]) * xl
    return C.srgb255(b)


def sharpen(x255):
    xl = C.lin(x255)
    b = np.stack([gaussian_filter(xl[..., c], 1.0) for c in range(3)], -1)
    return C.srgb255(xl + 1.0 * (xl - b))


def wblur(x255, r):
    return C.srgb255(C.m18.blur(C.lin(x255), C.m18.disk(r)))


def hfr_tiles(S, y):
    hx, hy = C.M40.hf(S.x), C.M40.hf(y)
    return float(np.median([C.M40._hfr(hy, hx, C.M40.tile_mask(S.shape, [t])) for t in S.tiles]))


rows, realblur, e3 = [], {}, {}
for k, s in enumerate(allsc):
    S = C.Scene(s, reg)
    split = "dev" if s in dev else "test"
    nxt = allsc[(k + 1) % len(allsc)]
    rep = np.asarray(Image.open(f"{C.D}/input/{nxt}.png").convert("RGB").resize(S.shape[::-1], Image.LANCZOS)).astype(float)
    cases = [("identity", "pass", S.x, 0.0)]
    for r in C.LEVELS:
        cases.append((f"post_r{r:g}", "pass", C.post(S.x, S.m, r), r))
    for sg in (0.7, 1.0):
        cases.append((f"soft_whole_{sg}", "fail_soft", gblur(S.x, sg), None))
        cases.append((f"soft_subject_{sg}", "fail_soft", gblur(S.x, sg, S.m), None))
    cases += [("whole_blur_r4", "fail_soft", wblur(S.x, 4.0), 4.0), ("sharpen", "fail_sharp", sharpen(S.x), None),
              ("replace", "fail_replace", rep, None)]
    # real captures: blur per aperture, E3, should-pass real cases
    rb = {}
    for av in C.APERTURES:
        p = f"{C.D}/targets/{s}_f{av:g}.png"
        if os.path.exists(p):
            rb[f"{av:g}"] = S.blur(C.img(p))["r"]
    realblur[s] = rb
    avail = [float(a) for a in rb]                                  # scenes carry different aperture subsets
    near = lambda t, lo, hi: min([a for a in avail if lo <= a <= hi], key=lambda a: abs(a - t), default=None)  # noqa: E731
    a4 = near(4.0, 2.8, 5.6)
    if a4 is not None:
        y4 = C.target(s, a4)
        h_subj = S.pres(y4)["hf_ratio"]
        h_bg = hfr_tiles(S, y4)
        e3[s] = dict(aperture=a4, subject_hf_f4=h_subj, behind_hf_f4=h_bg, ok=bool(h_subj >= 0.6 and h_subj > h_bg))
        if e3[s]["ok"]:
            cases.append((f"real_f{a4:g}", "pass", y4, None))
            a8 = near(8.0, 6.3, 11.0)
            if a8 is not None:
                cases.append((f"real_f{a8:g}", "pass", C.target(s, a8), None))
    for name, kind, y, r in cases:
        b = S.blur(y)
        rows.append(dict(scene=s, split=split, case=name, kind=kind, r_req=r, pres=S.pres(y), blur=b))
    print(s, split, "E3", e3.get(s), {k_: (round(v, 2) if np.isfinite(v) else None) for k_, v in rb.items()}, flush=True)


def vals(split, kinds, key):
    return [q["pres"][key] for q in rows if q["split"] == split and q["kind"] in kinds]


th = {}
P = lambda key: vals("dev", ["pass"], key)  # noqa: E731
lo_f = vals("dev", ["fail_soft"], "hf_ratio")
hi_f = vals("dev", ["fail_sharp"], "hf_ratio")
th["hf_lo"] = (min(P("hf_ratio")) + max(lo_f)) / 2 if lo_f and max(lo_f) < min(P("hf_ratio")) else None
th["hf_hi"] = (max(P("hf_ratio")) + min(hi_f)) / 2 if hi_f and min(hi_f) > max(P("hf_ratio")) else None
for key in ("detail", "colour_shift"):
    f = vals("dev", ["fail_replace"], key)
    th[key] = (max(P(key)) + min(f)) / 2 if f and min(f) > max(P(key)) else None
for q in rows:
    q["preserved"] = C.preserved(q["pres"], th)
    q["on_target"] = C.on_target(q["blur"]["r"], q["r_req"]) if q["r_req"] else None
t = [q for q in rows if q["split"] == "test"]
pass_ok = [q["preserved"] for q in t if q["kind"] == "pass"]
fail_ok = [not q["preserved"] for q in t if q["kind"].startswith("fail")]
v2 = [q["on_target"] for q in t if q["case"].startswith("post_") and np.isfinite(q["blur"]["r"])]
v2_all = [q for q in t if q["case"].startswith("post_")]
wb = [q for q in t if q["case"] == "whole_blur_r4"]
subj_soft_bg = [q["blur"]["r"] for q in t if q["case"].startswith("soft_subject")]
ident_bg = [q["blur"]["r"] for q in t if q["case"] == "identity"]
gate = dict(
    preservation_pass_rate=float(np.mean(pass_ok)) if pass_ok else float("nan"),
    preservation_fail_rate=float(np.mean(fail_ok)) if fail_ok else float("nan"),
    by_case={c: float(np.mean([q["preserved"] for q in t if q["case"] == c])) for c in sorted({q["case"] for q in t})},
    V2_within_tol=float(np.mean(v2)) if v2 else float("nan"), V2_measurable=len(v2), V2_cells=len(v2_all),
    whole_blur_recovered=float(np.mean([C.on_target(q["blur"]["r"], 4.0) for q in wb])),
    whole_blur_fails_preservation=float(np.mean([not q["preserved"] for q in wb])),
    subject_soft_bg_blur_lt2_or_nan=float(np.mean([not np.isfinite(r) or r < 2 for r in subj_soft_bg])),
    identity_bg_blur_le1_or_nan=float(np.mean([not np.isfinite(r) or r <= 1 for r in ident_bg])))
gate["preservation_valid"] = bool(all(v is not None for v in [th["hf_lo"]]) and gate["preservation_pass_rate"] >= 0.95
                                  and gate["preservation_fail_rate"] >= 0.95)
gate["V2_valid"] = bool(gate["V2_within_tol"] >= 0.90)
e3t = [s for s in test if e3.get(s, {}).get("ok")]
v4_floor, v4_mono = [], []
for s in e3t:
    rb = realblur[s]
    small = [a for a in rb if float(a) >= 16]                       # floor: the scene's narrowest aperture >= f/16
    if small:
        r20 = rb[max(small, key=float)]
        v4_floor.append(not np.isfinite(r20) or r20 <= 1.0)
    seq = [rb[a] for a in sorted(rb, key=float, reverse=True)]      # f/20 ... f/2.0, available apertures only
    fin = [v for v in seq if np.isfinite(v)]
    v4_mono.append(all(b >= a - 0.5 for a, b in zip(fin, fin[1:])))
gate["V4_floor"] = float(np.mean(v4_floor)) if v4_floor else float("nan")
gate["V4_monotone"] = float(np.mean(v4_mono)) if v4_mono else float("nan")
gate["real_reference_valid"] = bool(v4_floor and gate["V4_floor"] >= 0.9 and gate["V4_monotone"] >= 0.8)
gate["E3"] = e3
gate["E3_test_ok"] = e3t
out = dict(thresholds=th, gate=gate, rows=rows, region_hashes={s: C.Scene(s, reg).hash for s in allsc})
C.jdump(realblur, f"{C.D}/realblur513.json")
C.jdump(out, f"{C.OUT}/Q1/q1513.json")
print("thresholds", th)
print({k: v for k, v in gate.items() if k not in ("E3", "by_case")})
print("by case", {k: round(v, 2) for k, v in gate["by_case"].items()})
