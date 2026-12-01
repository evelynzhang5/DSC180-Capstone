"""Study 5 analysis (frozen with the plan, before any output). CPU; reads outputs/ground55/ground55.json, writes
report55.json. Implements the README decision rule over all 21 eligible scenes (unmeasurable = failure everywhere).
usage:  python steering/ground55/report55.py
"""
import json
import math
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2] / "outputs" / "ground55"
MS, WS = (1, 2), ("W60", "Wall")


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, c - h), min(1.0, c + h)]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    res = json.loads((D / "ground55.json").read_text())
    sc = res["scenes"]
    n = len(sc)
    names = sorted({k for v in sc.values() for k in v["scores"]})
    S = {a: [sc[c]["scores"][a] for c in sorted(sc)] for a in names if all(a in sc[c]["scores"] for c in sc)}
    # bug fix (after the run, rule unchanged): the driver names the NA-RFM-only arms "N|m1|None"; the rule uses "N|m1"
    S = {k.replace("|None", ""): v for k, v in S.items()}
    arms = {}
    for a, ss in S.items():
        rm = [s["r"] for s in ss if s["measurable"]]
        k = sum(s["success"] for s in ss)
        arms[a] = dict(success=k, wilson95=wilson(k, n), coverage=sum(s["measurable"] for s in ss),
                       on_target=sum(s["on_target"] for s in ss), subject_ok=sum(s["subject_ok"] for s in ss),
                       bg_ok=sum(s["bg_ok"] for s in ss), preserved=sum(s["subject_ok"] and s["bg_ok"] for s in ss),
                       r_median=float(np.median(rm)) if rm else None,
                       mean_abs_vs_ref_median=float(np.median([s["mean_abs_vs_ref"] for s in ss])),
                       int_mae_median=float(np.nanmedian([s["int_mae"] for s in ss])),
                       sec_median=float(np.median([s["seconds_gen"] for s in ss])))

    def mc(x, y, key):
        b = sum(p[key] and not q[key] for p, q in zip(S[x], S[y]))
        c = sum(q[key] and not p[key] for p, q in zip(S[x], S[y]))
        return dict(x_only=b, y_only=c, p=mcnemar(b, c))
    comp = {}
    r1 = []
    for m in MS:
        for w in WS:
            ng, rg, nn = f"NG|m{m}|{w}", f"RG|m{m}|{w}", f"N|m{m}"
            if not all(a in S for a in (ng, rg, nn)):
                continue
            c_ng_n = mc(ng, nn, "success")
            comp[ng] = dict(vs_N_success=c_ng_n, vs_RG_success=mc(ng, rg, "success"),
                            vs_RG_on_target=mc(ng, rg, "on_target"))
            A = arms[ng]
            if (A["coverage"] >= 15 and A["success"] >= 11 and c_ng_n["x_only"] > c_ng_n["y_only"]
                    and c_ng_n["p"] < 0.05):
                r1.append((-A["success"], abs((A["r_median"] or 99) - 3), m, WS.index(w), ng))
            comp[ng]["R2_suppresses"] = bool(A["preserved"] >= 15 and A["on_target"] <= 3 and
                                             (A["r_median"] is None or A["r_median"] < 1))
            comp[ng]["R3_no_specific_benefit"] = bool(comp[ng]["vs_RG_success"]["p"] >= 0.05 and
                                                      comp[ng]["vs_RG_on_target"]["p"] >= 0.05)
    out = dict(n=n, incomplete=res.get("incomplete"), checks=res.get("checks"), checks_passed=res.get("checks_passed"),
               arms=arms, comparisons=comp, R1_selected=sorted(r1)[0][-1] if r1 else None,
               R1_rescue=bool(r1), R2_any=any(v["R2_suppresses"] for v in comp.values()),
               R3_all=all(v["R3_no_specific_benefit"] for v in comp.values()) if comp else None)
    (D / "report55.json").write_text(json.dumps(out, indent=1, default=float))
    for a, v in arms.items():
        print(f"{a:14s} succ {v['success']:2d}/{n} cov {v['coverage']:2d} on {v['on_target']:2d} pres {v['preserved']:2d} "
              f"r {v['r_median']} |d|ref {v['mean_abs_vs_ref_median']:.1f} {v['sec_median']:.1f}s")
    for k, v in comp.items():
        print(k, json.dumps(v))
    print({k: out[k] for k in ("R1_rescue", "R1_selected", "R2_any", "R3_all", "checks_passed")})


if __name__ == "__main__":
    main()
