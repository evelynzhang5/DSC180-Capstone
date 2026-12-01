"""Study 6 analysis (frozen with the plan, before any output). CPU; reads outputs/ground56/ground56.json, writes
report56.json. Implements the README readings H, S, R over all 21 scenes (unmeasurable = failure everywhere), then
repeats everything with x03 excluded (sensitivity analysis) and flags readings that change.
usage:  python steering/ground56/report56.py
"""
import json
import math
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2] / "outputs" / "ground56"
ETAS = (0.009, 0.018, 0.036)
METHODS = ("A0", "AG", "A2")
DIFFS = ("int_dino", "int_hf", "int_ssim", "int_mae", "band_mae", "bg_struct")


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, c - h), min(1.0, c + h)]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def boot_median(v, B=10000, seed=0):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    m = np.median(np.random.default_rng(seed).choice(v, (B, len(v)), replace=True), axis=1)
    return dict(median=float(np.median(v)), ci=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], n=len(v))


def analyse(sc, th, cids):
    n = len(cids)
    get = lambda c, a: sc[c]["scores"][a]
    names = sorted({a for c in cids for a in sc[c]["scores"]})
    arms = {}
    for a in names:
        ss = [get(c, a) for c in cids]
        rm = [s["r"] for s in ss if s["measurable"]]
        k = sum(s["success"] for s in ss)
        arms[a] = dict(success=k, wilson95=wilson(k, n), coverage=sum(s["measurable"] for s in ss),
                       on_target=sum(s["on_target"] for s in ss), subject_ok=sum(s["subject_ok"] for s in ss),
                       bg_ok=sum(s["bg_ok"] for s in ss), boundary_flag=sum(s["boundary_flag"] for s in ss),
                       r_median=float(np.median(rm)) if rm else None,
                       int_hf_median=float(np.nanmedian([s["int_hf"] for s in ss])),
                       mean_abs_vs_ref_median=float(np.median([s["mean_abs_vs_ref"] for s in ss])),
                       sec_median=(float(np.median([s["seconds_gen"] for s in ss])) if ss[0].get("seconds_gen") else None))
    sel = {}
    for m in METHODS:
        cand = [(-arms[f"{m}|{e:g}"]["success"], abs((arms[f"{m}|{e:g}"]["r_median"] or 99) - 3), e) for e in ETAS]
        sel[m] = f"{m}|{sorted(cand)[0][2]:g}"

    def matched(x, y):
        rows, un = [], []
        for c in cids:
            best = None
            for ex in ETAS:
                for ey in ETAS:
                    sx, sy = get(c, f"{x}|{ex:g}"), get(c, f"{y}|{ey:g}")
                    if not (sx["measurable"] and sy["measurable"]):
                        continue
                    d = abs(sx["r"] - sy["r"])
                    if d <= 0.5:
                        key = (d, ex != ey, min(ex, ey))
                        if best is None or key < best[0]:
                            best = (key, ex, ey)
            if best is None:
                un.append(dict(case=c, r={f"{m}|{e:g}": get(c, f"{m}|{e:g}")["r"] for m in (x, y) for e in ETAS}))
            else:
                rows.append((c, get(c, f"{x}|{best[1]:g}"), get(c, f"{y}|{best[2]:g}"), best[1], best[2]))
        out = dict(n=len(rows), unmatched=un, pairs={c: [ex, ey] for c, _, _, ex, ey in rows})
        for key in ("subject_ok", "bg_ok", "success"):
            b = sum(p[key] and not q[key] for _, p, q, _, _ in rows)
            cc = sum(q[key] and not p[key] for _, p, q, _, _ in rows)
            out[key] = dict(x_only=b, y_only=cc, p=mcnemar(b, cc))
        out["diff_x_minus_y"] = {k: boot_median([p[k] - q[k] for _, p, q, _, _ in rows]) for k in DIFFS}
        return out

    m_ag_a0, m_ag_a2 = matched("AG", "A0"), matched("AG", "A2")
    tests = 0

    def mc_sel(x, y, key="success"):
        b = sum(get(c, x)[key] and not get(c, y)[key] for c in cids)
        cc = sum(get(c, y)[key] and not get(c, x)[key] for c in cids)
        return dict(x_only=b, y_only=cc, p=mcnemar(b, cc))
    # H
    so, bo = m_ag_a0["subject_ok"], m_ag_a0["bg_ok"]
    H = bool(so["p"] < 0.05 and so["x_only"] > so["y_only"] and (bo["p"] >= 0.05 or bo["x_only"] >= bo["y_only"])
             and arms[sel["AG"]]["success"] >= arms[sel["A0"]]["success"])
    tests += 2
    # S
    drops = sum(1 for e in ETAS if arms[f"AG|{e:g}"]["r_median"] is not None and arms[f"A0|{e:g}"]["r_median"] is not None
                and arms[f"AG|{e:g}"]["r_median"] <= arms[f"A0|{e:g}"]["r_median"] - 0.5)
    hf = m_ag_a0["diff_x_minus_y"]["int_hf"]
    ag_hf = np.nanmedian([get(c, f"AG|{m_ag_a0['pairs'][c][0]:g}")["int_hf"] for c in m_ag_a0["pairs"]]) \
        if m_ag_a0["pairs"] else float("nan")
    S = bool(drops >= 2 or (hf is not None and hf["ci"][1] < 0 and ag_hf < th["int_hf"]["lo"]))
    # R
    sel_r = mc_sel(sel["AG"], sel["A2"])
    tests += 1
    band, bgs = m_ag_a2["diff_x_minus_y"]["band_mae"], m_ag_a2["diff_x_minus_y"]["bg_struct"]
    R = bool((sel_r["p"] < 0.05 and sel_r["x_only"] > sel_r["y_only"]) or
             (arms[sel["AG"]]["success"] >= arms[sel["A2"]]["success"] and band is not None and band["ci"][1] < 0
              and bgs is not None and bgs["ci"][0] >= -0.01))
    return dict(n=n, arms=arms, selected=sel, matched_AG_vs_A0=m_ag_a0, matched_AG_vs_A2=m_ag_a2,
                selected_AG_vs_A0=mc_sel(sel["AG"], sel["A0"]), selected_AG_vs_A2=sel_r,
                S_detail=dict(r_drop_etas=drops, matched_int_hf_diff=hf, AG_matched_int_hf_median=float(ag_hf)),
                H=H, S=S, R=R, mixed=bool(H and S), tests_unadjusted=tests)


def main():
    res = json.loads((D / "ground56.json").read_text())
    sc, th = res["scenes"], res["thresholds"]
    allc = sorted(sc)
    prim = analyse(sc, th, allc)
    sens = analyse(sc, th, [c for c in allc if c != "x03"])
    flips = [k for k in ("H", "S", "R") if prim[k] != sens[k]]
    out = dict(checks=res.get("checks"), checks_passed=res.get("checks_passed"),
               thresholds_used=res.get("validation", {}).get("thresholds_used"), thresholds=th,
               validation_rates=res.get("validation", {}).get("a30_rates"), incomplete=res.get("incomplete"),
               primary=prim, sensitivity_without_x03=sens, readings_changed_without_x03=flips)
    (D / "report56.json").write_text(json.dumps(out, indent=1, default=float))
    for tag, a in (("primary (21)", prim), ("without x03 (20)", sens)):
        print(f"== {tag}")
        for k, v in a["arms"].items():
            print(f"{k:10s} succ {v['success']:2d} cov {v['coverage']:2d} on {v['on_target']:2d} subj {v['subject_ok']:2d} "
                  f"bg {v['bg_ok']:2d} bnd {v['boundary_flag']:2d} r {v['r_median']} hf {v['int_hf_median']:.3f}")
        print("selected", a["selected"], "H", a["H"], "S", a["S"], "R", a["R"])
    print("readings changed without x03:", flips)


if __name__ == "__main__":
    main()
