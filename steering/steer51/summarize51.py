"""Study 3 part B scoring (README section B and its amendment). CPU.

usage: python summarize51.py <outputs/steer51>
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

WL = [0.7, 0.35, 1.4]
INK, INK2, GRID, SURF, BLUE, ORANGE, GRAY = "#1d1c1a", "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6", "#eb6834", "#8d8b86"
TOL, DINO_MAX, DE_MAX = 1.33, 0.05, 4.0


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def holm(ps):
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[idx]))
        adj[idx] = run
    return adj


def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def q(v, p):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.percentile(v, p)) if v else float("nan")


def f(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def main(out):
    out = Path(out)
    rows = [json.loads(l) for l in (out / "b.jsonl").open()]
    M = json.loads((out / "matched_strengths.json").read_text())
    stage = json.loads((out / "stages" / "B.json").read_text()) if (out / "stages" / "B.json").exists() else {}
    led = json.loads((out / "ledger.json").read_text()) if (out / "ledger.json").exists() else {}
    none = {r["pair"]: r for r in rows if r["arm"] == "none"}
    elig = [p for p, r in none.items() if r.get("eligible")]
    by = {}
    for r in rows:
        if r["arm"] != "none":
            by.setdefault(r["pair"], {})[r["arm"]] = r
    L = ["# Study 3 part B summary (auto-generated)", "",
         f"GPU-h {sum(s['h'] for s in led.get('sessions', [])):.2f} "
         f"({', '.join(s['gpu'] for s in led.get('sessions', []))}); stage {json.dumps(stage, default=float)}", "",
         f"Evaluation pairs {len(none)}, eligible {len(elig)} (pre-outcome: reconstruction has >= 2 blur-region tiles).",
         ""]
    L += ["## Calibration (8 calibration pairs; frozen before evaluation)", "",
          "| w_L | learned m (median) | matched random w (j = 1..8) | calibration m ratio |", "|---|---|---|---|"]
    for wl in WL:
        mm = M["matched"][str(wl)]
        ws = ", ".join("–" if v["unmatched"] else f"{v['w']:.2f}" for v in mm.values())
        rs = ", ".join("–" if v["unmatched"] else f"{v['ratio_cal']:.2f}" for v in mm.values())
        L.append(f"| {wl} | {M['learned'][str(wl)]['m_median']:.4f} | {ws} | {rs} |")
    prim, S = [], {}
    for wl in WL:
        lk = f"learned|w{wl:g}"
        eq = [f"eqout{j}|wL{wl:g}" for j in range(1, 9)]
        ef = [f"eqfeat{j}|w{wl:g}" for j in range(1, 9)]
        pairs = [p for p in elig if lk in by.get(p, {})]
        if not pairs:
            continue
        d = dict(n_run=len(pairs))
        # achieved output change on evaluation pairs (transfer of the calibration match)
        mL = {p: by[p][lk]["m_achieved"] for p in pairs}
        ratios = {k: [by[p][k]["m_achieved"] / mL[p] for p in pairs if k in by[p]] for k in eq + ef}
        d["m_learned_med"] = med(list(mL.values()))
        d["m_ratio_eqout_pooled"] = (med(sum((ratios[k] for k in eq), [])), q(sum((ratios[k] for k in eq), []), 25),
                                     q(sum((ratios[k] for k in eq), []), 75))
        d["m_ratio_eqfeat_pooled"] = (med(sum((ratios[k] for k in ef), [])), q(sum((ratios[k] for k in ef), []), 25),
                                      q(sum((ratios[k] for k in ef), []), 75))
        d["m_ratio_eqout_by_dir"] = {k: (med(ratios[k]), q(ratios[k], 25), q(ratios[k], 75)) for k in eq if ratios[k]}
        # primary: learned final r vs median of measurable output-matched random arms
        diffs, dino_d, lr, rr, ranks = [], [], [], [], []
        for p in pairs:
            Lr = by[p][lk]["final"]
            ms = [by[p][k]["final"] for k in eq if k in by[p] and by[p][k]["final"]["measurable"]]
            if not Lr["measurable"] or len(ms) < 5:
                continue
            mr = float(np.median([m["r"] for m in ms]))
            diffs.append(Lr["r"] - mr)
            lr.append(Lr["r"])
            rr.append(mr)
            ranks.append(float(np.mean([m["r"] < Lr["r"] for m in ms])))
            dino_d.append(Lr["dino_change"] - float(np.median([by[p][k]["final"]["dino_change"] for k in eq if k in by[p]])))
        w_ = sum(x > 0 for x in diffs)
        l_ = sum(x < 0 for x in diffs)
        d.update(n=len(diffs), wins=w_, losses=l_, ties=len(diffs) - w_ - l_, p=sign_p(w_, l_),
                 win_frac=w_ / max(len(diffs), 1), gain_med=med(diffs), learned_r_med=med(lr), matched_r_med=med(rr),
                 rank_med=med(ranks), dino_diff_med=med(dino_d), pts=list(zip(rr, lr)))
        prim.append(d["p"])
        # secondary: equal-feature controls
        dfe = []
        for p in pairs:
            Lr = by[p][lk]["final"]
            ms = [by[p][k]["final"] for k in ef if k in by[p] and by[p][k]["final"]["measurable"]]
            if Lr["measurable"] and len(ms) >= 3:
                dfe.append(Lr["r"] - float(np.median([m["r"] for m in ms])))
        d["eqfeat"] = dict(n=len(dfe), wins=sum(x > 0 for x in dfe), losses=sum(x < 0 for x in dfe), gain_med=med(dfe),
                           p=sign_p(sum(x > 0 for x in dfe), sum(x < 0 for x in dfe)))
        # immediate level, same comparison
        di = []
        for p in pairs:
            Li = by[p][lk]["immediate"]
            ms = [by[p][k]["immediate"] for k in eq if k in by[p] and by[p][k]["immediate"]["measurable"]]
            if Li["measurable"] and len(ms) >= 5:
                di.append(Li["r"] - float(np.median([m["r"] for m in ms])))
        d["immediate"] = dict(n=len(di), wins=sum(x > 0 for x in di), losses=sum(x < 0 for x in di), gain_med=med(di))
        # useful control (learned arm)
        uc, meas = 0, 0
        for p in pairs:
            fr = by[p][lk]["final"]
            if fr["measurable"]:
                meas += 1
                if abs(fr["r"] - by[p][lk]["r_target"]) <= TOL and fr["dino_change"] <= DINO_MAX and fr["de"] <= DE_MAX:
                    uc += 1
        d["useful"] = dict(on_target_and_preserved=uc, measurable=meas, n=len(pairs),
                           dino_med=med([by[p][lk]["final"]["dino_change"] for p in pairs]),
                           de_med=med([by[p][lk]["final"]["de"] for p in pairs]))
        d["measurable"] = {"learned": meas, **{k: sum(by[p][k]["final"]["measurable"] for p in pairs if k in by[p])
                                                for k in eq + ef if any(k in by[p] for p in pairs)}}
        S[wl] = d
    adj = holm(prim)
    for (wl, d), a in zip(S.items(), adj):
        d["p_holm"] = a
        d["specific"] = bool(d["win_frac"] >= 0.75 and a < 0.05 and d["n"] >= 15)
        d["specificity_only"] = bool(d["specific"] and (d["gain_med"] < 0.5 or d["useful"]["dino_med"] > DINO_MAX))
    L += ["", "## Achieved immediate output change on evaluation pairs (matching transfer; never retuned)", "",
          "| w_L | learned m (median) | m ratio, output-matched random (median [IQR], pooled) | m ratio, equal-feature random |",
          "|---|---|---|---|"]
    for wl, d in S.items():
        a, b = d["m_ratio_eqout_pooled"], d["m_ratio_eqfeat_pooled"]
        L.append(f"| {wl} | {d['m_learned_med']:.4f} | {f(a[0])} [{f(a[1])}, {f(a[2])}] | {f(b[0])} [{f(b[1])}, {f(b[2])}] |")
    L += ["", "## Primary: blur specificity at matched output change (final level; exact sign test, Holm over 3)", "",
          "| w_L | n | learned > matched-random median | losses | ties | median gain (px) | learned r med | matched r med | p | p (Holm) | supported |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for wl, d in S.items():
        L.append(f"| {wl} | {d['n']} | {d['wins']} ({d['win_frac']:.0%}) | {d['losses']} | {d['ties']} | {f(d['gain_med'])} | "
                 f"{f(d['learned_r_med'])} | {f(d['matched_r_med'])} | {f(d['p'], 4)} | {f(d['p_holm'], 4)} | "
                 f"**{d['specific']}** |")
    L += ["", "Rule: supported iff learned wins in >= 75% of pairs, Holm p < 0.05 and n >= 15.", "",
          "## Secondary (descriptive, unadjusted)", "",
          "| w_L | rank among matched (median share beaten) | DINOv2 learned − matched (median) | equal-feature: wins/losses, gain, p | immediate: wins/losses, gain |",
          "|---|---|---|---|---|"]
    for wl, d in S.items():
        e, i = d["eqfeat"], d["immediate"]
        L.append(f"| {wl} | {f(d['rank_med'])} | {f(d['dino_diff_med'], 3)} | {e['wins']}/{e['losses']}, {f(e['gain_med'])}, "
                 f"{f(e['p'], 3)} | {i['wins']}/{i['losses']}, {f(i['gain_med'])} |")
    L += ["", "## Useful control (learned arm): |r − r_target| ≤ 1.33 ∧ DINOv2 ≤ 0.05 ∧ ΔE ≤ 4", "",
          "| w_L | on target ∧ preserved | measurable | n | DINOv2 median | ΔE median | specificity only? |", "|---|---|---|---|---|---|---|"]
    for wl, d in S.items():
        u = d["useful"]
        L.append(f"| {wl} | {u['on_target_and_preserved']} | {u['measurable']} | {u['n']} | {f(u['dino_med'], 3)} | "
                 f"{f(u['de_med'])} | {d['specificity_only']} |")
    (out / "summary").mkdir(exist_ok=True)
    (out / "summary" / "summary.md").write_text("\n".join(L))
    (out / "summary" / "summary.json").write_text(json.dumps({str(k): v for k, v in S.items()}, default=float, indent=1))
    fig_b(out, S)
    print("\n".join(L))


def fig_b(out, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(S), figsize=(4.6 * len(S), 4.6), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURF)
    axes = np.atleast_1d(axes)
    mx = max([max(max(a, b) for a, b in d["pts"]) for d in S.values() if d["pts"]] + [1.0]) * 1.08
    for ax, (wl, d) in zip(axes, S.items()):
        ax.set_facecolor(SURF)
        if d["pts"]:
            x, y = zip(*d["pts"])
            ax.plot([0, mx], [0, mx], color=GRAY, lw=1, ls="--")
            ax.scatter(x, y, s=26, color=BLUE, edgecolor=SURF, linewidth=1.2, zorder=3)
        ax.set_title(f"w_L {wl}: learned wins {d['wins']}/{d['n']}, Holm p {d['p_holm']:.3g}", fontsize=9.5, loc="left",
                     color=INK)
        ax.set_xlabel("median of output-matched random arms: added r (px)", fontsize=8.5, color=INK2)
        ax.grid(color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("learned direction: added r (px)", fontsize=8.5, color=INK2)
    fig.suptitle("Study 3 part B: final added blur per evaluation pair at matched immediate output change "
                 "(above the dashed line = learned adds more)", fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "summary" / "fig_b.png", dpi=150, facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1])
