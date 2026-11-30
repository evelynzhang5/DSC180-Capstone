"""Study 4 Stage C analysis (frozen with eval54.py, before any Stage C output). CPU; reads outputs/slider54/eval/eval.json
and round 51's G2 results on the same scenes (outputs/steer51/d/anchor/anchor.json); writes eval/report54.json.

Per (slider, schedule, s), all 21 scenes in the denominator: success, on target, measurable, subject OK, background OK,
median r, median |r - 3|, median interior |delta| and band |delta|.
Monotonicity per (slider, schedule): per scene Spearman rho of r over s = 0, 0.5, 1, 2, 4 (r = 0 at s = 0);
unmeasurable outputs are dropped; fewer than 3 measurable strengths = non-monotone; share of scenes with rho >= 0.8.
Selection per slider (README Stage C): the schedule with most successes at s*; ties -> smaller |median r at s* - 3|,
then the shorter schedule (last16 < last25 < all).
Reading per slider (selected schedule):
  controllable      share(rho >= 0.8) >= 0.70 and |median r at s* - 3| <= 1.33
  preserving        successes at s* >= 11 / 21
  does not respond  median r < 1 px at s = 4 on every schedule
  no stable mapping not controllable, or calibration status "no curve": no calibration is used and Stage E is not run
Reference-assisted (diagnostic, labelled): per scene, the grid strength whose r is closest to 3 on the selected
schedule; success count. Comparisons on the same scenes (round 51, development): explicit guidance g3 (A0), guidance +
restoration (A2), post-processing (A3).
usage:  python steering/slider54/report54.py
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EO = ROOT / "outputs" / "slider54" / "eval"
GRID = (0.5, 1.0, 2.0, 4.0)
SCHED = ("last16", "last25", "all")


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, c - h), min(1.0, c + h)]


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def summ(ss):
    n = len(ss)
    k = sum(s["success"] for s in ss)
    med = lambda key: float(np.nanmedian([s[key] for s in ss])) if any(np.isfinite(s[key]) for s in ss) else None
    return dict(success=k, n=n, wilson95=wilson(k, n), on_target=sum(s["on_target"] for s in ss),
                measurable=sum(s["measurable"] for s in ss), subject_ok=sum(s["subject_ok"] for s in ss),
                bg_ok=sum(s["bg_ok"] for s in ss), r=med("r"),
                abs_err=float(np.nanmedian([abs(s["r"] - 3) for s in ss])) if any(s["measurable"] for s in ss) else None,
                int_mae=med("int_mae"), band_mae=med("band_mae"))


def main():
    res = json.loads((EO / "eval.json").read_text())
    sc = res["scenes"]
    cal = res["calibration"]
    out = dict(configs={}, monotone={}, selected={}, reading={}, reference_assisted={})
    sliders = sorted({k.split("/")[0] for v in sc.values() for k in v["scores"]})
    for sl in sliders:
        for sch in SCHED:
            star = cal[f"{sl}/{sch}"]["s_star"]
            for s in list(GRID) + ([star] if star is not None and star not in GRID else []):
                key = f"{sl}/{sch}/{s:g}"
                ss = [v["scores"][key] for v in sc.values() if key in v["scores"]]
                if len(ss) == len(sc):
                    out["configs"][key] = summ(ss)
            rhos = []
            for v in sc.values():
                pts = [(0.0, 0.0)] + [(s, v["scores"][f"{sl}/{sch}/{s:g}"]["r"]) for s in GRID]
                pts = [(s, r) for s, r in pts if np.isfinite(r)]
                rhos.append(spearman([p[0] for p in pts], [p[1] for p in pts]) if len(pts) >= 3 else float("nan"))
            ok = [np.isfinite(r) and r >= 0.8 for r in rhos]
            out["monotone"][f"{sl}/{sch}"] = dict(share_rho_ge_0_8=float(np.mean(ok)), rho_median=float(np.nanmedian(rhos))
                                                  if np.isfinite(rhos).any() else None)
        cand = []
        for sch in SCHED:
            star = cal[f"{sl}/{sch}"]["s_star"]
            c = out["configs"].get(f"{sl}/{sch}/{star:g}") if star is not None else None
            if c:
                cand.append((-c["success"], abs((c["r"] if c["r"] is not None else 99) - 3), SCHED.index(sch), sch, star))
        if not cand:
            out["selected"][sl] = None
            out["reading"][sl] = dict(no_stable_mapping=True, reason="no calibration curve on any schedule")
            continue
        _, _, _, sch, star = sorted(cand)[0]
        c = out["configs"][f"{sl}/{sch}/{star:g}"]
        mono = out["monotone"][f"{sl}/{sch}"]["share_rho_ge_0_8"]
        controllable = bool(mono >= 0.70 and c["r"] is not None and abs(c["r"] - 3) <= 1.33)
        no_resp = all((out["configs"].get(f"{sl}/{x}/4") or {}).get("r") is not None and
                      out["configs"][f"{sl}/{x}/4"]["r"] < 1 for x in SCHED)
        out["selected"][sl] = dict(schedule=sch, s_star=star, calibration=cal[f"{sl}/{sch}"])
        out["reading"][sl] = dict(controllable=controllable, preserving=bool(c["success"] >= 11),
                                  does_not_respond=bool(no_resp),
                                  no_stable_mapping=bool(not controllable or cal[f"{sl}/{sch}"]["status"] == "no curve"),
                                  at_s_star=c, monotone_share=mono)
        k = 0
        for v in sc.values():
            rs = {s: v["scores"][f"{sl}/{sch}/{s:g}"]["r"] for s in GRID}
            best = min(GRID, key=lambda s: abs(rs[s] - 3) if np.isfinite(rs[s]) else 99)
            k += v["scores"][f"{sl}/{sch}/{best:g}"]["success"]
        out["reference_assisted"][sl] = dict(success=k, n=len(sc), note="diagnostic only; not a practical controller")
    an = json.loads((ROOT / "outputs" / "steer51" / "d" / "anchor" / "anchor.json").read_text())["scenes"]
    out["comparisons_round51"] = {a: sum(an[c]["scores"][a]["success"] for c in sc) for a in ("A0_none", "A2_restore",
                                                                                              "A3_post")}
    (EO / "report54.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out["configs"].items():
        print(f"{k:22s} succ {v['success']:2d} on {v['on_target']:2d} meas {v['measurable']:2d} subj {v['subject_ok']:2d} "
              f"bg {v['bg_ok']:2d} r {v['r']} int|d| {v['int_mae']}")
    print("monotone", json.dumps(out["monotone"]))
    print("selected", json.dumps(out["selected"], default=float))
    print("reading", json.dumps({k: {q: w for q, w in v.items() if q != "at_s_star"} for k, v in out["reading"].items()}))
    print("reference-assisted", out["reference_assisted"], "round 51", out["comparisons_round51"])


if __name__ == "__main__":
    main()
