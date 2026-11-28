"""Descriptive summary of the Stage 2 component-ablation rows (night 49).

Stage 2 was capped at 10 of 12 pairs, so its frozen decision was never made. This script only describes the rows
(blur, preservation and measurability per component); it makes no verdict and applies no gate.

Usage: python ablate49.py <s2/rows.json> <out.md>
"""
import json
import sys

import numpy as np

COMPS = ["na", "act", "rand_act", "full", "rand_full"]
LEVELS = ["imm", "final_one", "final_all"]


def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return (float(np.median(v)), len(v)) if v else (float("nan"), 0)


def fmt(x, nd=2):
    return "–" if not np.isfinite(x) else f"{x:.{nd}f}"


def main(src, dst):
    d = json.loads(open(src).read())
    rows, checks, ctrl = d["rows"], d["checks"], d["controls"]
    pairs = sorted({r["pair"] for r in rows})
    idx = {(r["pair"], r["comp"], r["m"], r["sign"]): r for r in rows}
    L = ["# Stage 2 component ablation: descriptive only (capped at %d of 12 pairs)" % len(pairs), ""]
    L += ["The frozen Stage 2 decision was not made (the stage hit its 1.0 GPU-hour cap after 10 pairs, and only "
          "8 pairs were blur-measurable where the checks need ≥ 10). Nothing below is a verdict; no test is applied "
          "and no multiple-comparison adjustment is needed because no p-value is used to decide anything.", ""]
    # checks
    zero = sum(c["imm_exact"] and c["fin_exact"] for c in checks)
    fin = all(r[l]["finite"] for r in rows for l in LEVELS)
    cm = [c for c in ctrl if np.isfinite(c["disk1"]) and np.isfinite(c["disk3"])]
    L += ["## Checks on the pairs that ran", "",
          f"- Zero edit bit-identical: {zero}/{len(checks)} (immediate and final, both persistence modes).",
          f"- All outputs finite: {fin}.",
          f"- Blur-measurable pairs (≥ 2 good texture tiles in the blur region of the immediate reference): "
          f"{len(cm)}/{len(ctrl)}; need ≥ 10.",
          f"- Known disk blur recovered: r = 1 within ±0.5 in {sum(abs(c['disk1'] - 1) <= .5 for c in cm)}/{len(cm)}; "
          f"r = 3 within ±1.0 in {sum(abs(c['disk3'] - 3) <= 1 for c in cm)}/{len(cm)}.",
          f"- Real CamEdit blurred counterpart reads ≥ 0.5 px: "
          f"{sum(np.isfinite(c['camedit_blurred']) and c['camedit_blurred'] >= .5 for c in ctrl)}/{len(ctrl)} "
          f"(need ≥ 8/12).", "",
          "| pair | tiles | disk 1 px | disk 3 px | CamEdit blurred |", "|---|---|---|---|---|"]
    for c in ctrl:
        L.append(f"| {c['pair']} | {c['n_tiles']} | {fmt(c['disk1'])} | {fmt(c['disk3'])} | {fmt(c['camedit_blurred'])} |")
    L += ["", "## Per component (layer `mid`), medians over pairs", "",
          "r = disk-fit added radius on measurable pairs (n shown); DoG = blur-region detail ratio (1 = unchanged, "
          "lower = less detail); focus = log DoG ratio in the focus region (0 = unchanged); DINO = DINOv2 patch "
          "change 1 − cos; ΔE = low-pass colour change. Edit size = ‖term‖ / ‖x0c‖ at k_c.", ""]
    for lvl in LEVELS:
        L += [f"### Level `{lvl}`", "",
              "| component | m | sign | measurable | r med | DoG blur | focus | DINO | ΔE | edit size |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for comp in COMPS:
            for m in (0.5, 1.0):
                for sg in (1, -1):
                    R = [idx.get((p, comp, m, sg)) for p in pairs]
                    R = [x for x in R if x]
                    if not R:
                        continue
                    r, n = med([x[lvl]["r"] for x in R if x[lvl]["measurable"]])
                    size = med([x.get("act_rel", np.nan) if comp in ("act", "rand_act") else
                                x.get("na_rel", np.nan) if comp == "na" else
                                np.hypot(x.get("act_rel", np.nan), x.get("na_rel", np.nan)) for x in R])[0]
                    L.append(f"| {comp} | {m:g} | {'+' if sg > 0 else '−'} | {n}/{len(R)} | {fmt(r)} | "
                             f"{fmt(med([x[lvl]['dog_blur'] for x in R])[0])} | "
                             f"{fmt(med([x[lvl]['log_dog_focus'] for x in R])[0], 3)} | "
                             f"{fmt(med([x[lvl]['dino_change'] for x in R])[0], 3)} | "
                             f"{fmt(med([x[lvl]['de'] for x in R])[0])} | {fmt(size, 3)} |")
        L.append("")
    # paired learned vs random (descriptive)
    L += ["## Learned vs matched random, paired (sign +), descriptive", "",
          "Wins = pairs where the learned edit's added radius exceeds the random edit's, among pairs measurable for "
          "both. The frozen rule would need ≥ 10 wins at n = 12; with ≤ 8 measurable pairs it cannot be met.", "",
          "| comparison | m | level | n both | learned − random (median px) | wins | losses |", "|---|---|---|---|---|---|---|"]
    for a, b in (("act", "rand_act"), ("full", "rand_full")):
        for m in (0.5, 1.0):
            for lvl in LEVELS:
                both = []
                for p in pairs:
                    x, y = idx.get((p, a, m, 1)), idx.get((p, b, m, 1))
                    if x and y and x[lvl]["measurable"] and y[lvl]["measurable"]:
                        both.append(x[lvl]["r"] - y[lvl]["r"])
                L.append(f"| {a} vs {b} | {m:g} | {lvl} | {len(both)} | {fmt(med(both)[0])} | "
                         f"{sum(v > 0 for v in both)} | {sum(v < 0 for v in both)} |")
    L.append("")
    open(dst, "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:3])
