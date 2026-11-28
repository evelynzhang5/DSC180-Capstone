"""Score the full NA-RFM layer sweep (README "Full layer sweep", incl. the Nov 27 amendment). Local; no torch.

usage: python analyze48b.py <records.jsonl> <out_dir> [--phase layers_full] [--layers attn,late,mid]

Per configuration (10 eligible dev scenes):
  frozen gate quantities  : response, preserved, response AND preserved
  primary outcome         : on target (measurable, |r - 3| <= 1.33) AND preserved
  coverage                : scenes with measurable radius
  accuracy / preservation : median |r - 3| and median scene change over the SAME measurable scenes (+ IQR)
  learned vs random       : exact two-sided sign test per configuration (unadjusted; number of tests reported)
Figure: x = |r - 3|, y = scene change; configurations with < 5 measurable scenes in a separate strip.
"""
import argparse
import json
import os
from collections import defaultdict
from math import comb

import numpy as np

ELIGIBLE = ["d01", "d03", "d04", "d05", "d06", "d07", "d08", "d09", "d10", "d11"]
T, TOL, MIN_COV = 3.0, 1.33, 5


def sign_test(a, b):
    """Exact two-sided sign test on paired booleans a, b (discordant pairs only)."""
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n10, n01, p


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else float("nan")


def summarize(rows):
    by = {r["case"]: r for r in rows}
    cs = [c for c in ELIGIBLE if c in by]
    R = [by[c] for c in cs]
    meas = [r for r in R if r["measurable"]]
    err = [abs(r["r"] - T) for r in meas]
    sc_m = [r["scene"] for r in meas]
    ont = [bool(r["measurable"] and abs(r["r"] - T) <= TOL) for r in R]
    return dict(
        n=len(R), cases=cs,
        response=sum(r["response"] for r in R), preserved=sum(r["preserved"] for r in R),
        resp_pres=sum(r["response"] and r["preserved"] for r in R),
        on_target=sum(ont), ont_pres=sum(o and r["preserved"] for o, r in zip(ont, R)),
        measurable=len(meas),
        err_med=q(err, 50), err_q1=q(err, 25), err_q3=q(err, 75),
        bias_med=q([r["r"] - T for r in meas], 50),
        scene_med_meas=q(sc_m, 50), scene_q1_meas=q(sc_m, 25), scene_q3_meas=q(sc_m, 75),
        scene_med_all=q([r["scene"] for r in R], 50),
        dino_subj_med=q([r["dino_subj"] for r in R], 50), iou_med=q([r["iou"] for r in R], 50),
        _flags=dict(ont_pres={c: o and r["preserved"] for c, o, r in zip(cs, ont, R)},
                    resp_pres={c: r["response"] and r["preserved"] for c, r in zip(cs, R)}),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("out")
    ap.add_argument("--phase", default="layers_full")
    ap.add_argument("--layers", default="attn,late,mid")
    ap.add_argument("--pilot", default=None, help="pilot records.jsonl for the BokehDiff point and post-hoc control")
    a = ap.parse_args()
    layers = a.layers.split(",")
    os.makedirs(a.out, exist_ok=True)
    recs = defaultdict(list)
    floor = []
    for ln in open(a.records):
        r = json.loads(ln)
        if r["split"] != "dev":
            continue
        if r.get("phase") == "floor":
            floor.append(r)
        elif r.get("phase") in a.phase.split(",") and r["method"] in ("narfm", "random") \
                and r["cfg"].get("layer") in layers:
            recs[(r["method"], r["cfg"]["layer"], r["cfg"]["m"], r["cfg"]["sched"])].append(r)
    S = {k: summarize(v) for k, v in recs.items()}
    tests = []
    for (meth, L, m, s), v in S.items():
        if meth != "narfm" or ("random", L, m, s) not in S:
            continue
        w = S[("random", L, m, s)]
        cs = [c for c in v["cases"] if c in w["cases"]]
        for name in ("ont_pres", "resp_pres"):
            n10, n01, p = sign_test([v["_flags"][name][c] for c in cs], [w["_flags"][name][c] for c in cs])
            tests.append(dict(layer=L, m=m, sched=s, outcome=name, learned_only=n10, random_only=n01, p=p, n=len(cs)))
    gate = {}
    for L in layers:
        cf = [v for (meth, LL, _, _), v in S.items() if meth == "narfm" and LL == L]
        if not cf:
            continue
        need = int(np.ceil(2 * max(c["n"] for c in cf) / 3))
        gate[L] = dict(need=need, frozen_gate_pass=bool(any(c["response"] >= need and c["resp_pres"] >= need for c in cf)),
                       max_resp_pres=max(c["resp_pres"] for c in cf), max_ont_pres=max(c["ont_pres"] for c in cf),
                       max_on_target=max(c["on_target"] for c in cf))
    fl = summarize(floor) if floor else None
    pilot = {}
    if a.pilot and os.path.exists(a.pilot):
        pr = defaultdict(list)
        for ln in open(a.pilot):
            r = json.loads(ln)
            if r["split"] == "dev" and r["method"] in ("bokeh", "posthoc"):
                pr[r["method"]].append(r)
        pilot = {k: summarize(v) for k, v in pr.items()}
    out = dict(configs=[dict(method=k[0], layer=k[1], m=k[2], sched=k[3],
                             **{kk: vv for kk, vv in v.items() if not kk.startswith("_")}) for k, v in sorted(S.items())],
               learned_vs_random=tests, n_tests=len(tests), gate=gate,
               floor={kk: vv for kk, vv in fl.items() if not kk.startswith("_")} if fl else None,
               pilot={k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in pilot.items()})
    json.dump(out, open(f"{a.out}/layers48b.json", "w"), indent=1, default=float)
    write_md(out, f"{a.out}/layers48b.md")
    plot(S, fl, layers, f"{a.out}/pareto_layers.png", pilot)
    print(open(f"{a.out}/layers48b.md").read())


def write_md(o, path):
    L = ["# Full layer sweep: scored per the amended rules (`analyze48b.py`)", "",
         "Counts over the 10 eligible dev scenes. On target = measurable and |r − 3| ≤ 1.33; unmeasurable never counts. "
         "|r − 3| and scene change are medians over the same measurable scenes.", ""]
    if o["floor"]:
        f = o["floor"]
        L += [f"**Hardware floor** (unsteered on this GPU vs the pilot's references): scene change median "
              f"{f['scene_med_all']:.3f}; response {f['response']}/{f['n']}; measurable {f['measurable']}.", ""]
    L += ["The frozen gate (response ∧ preserved, response = r ≥ 1 px or detail loss when unmeasurable) is reported "
          "unchanged. **On target ∧ preserved is the additional target-based analysis** (Nov 27 amendment). Detail loss "
          "is not read as blur where content changes.", "", "## Per layer", "", "| layer | frozen gate (need) | best response ∧ preserved | best on target | "
          "**best on target ∧ preserved** |", "|---|---|---|---|---|"]
    for k, g in o["gate"].items():
        L.append(f"| {k} | {'PASS' if g['frozen_gate_pass'] else 'fail'} ({g['need']}) | {g['max_resp_pres']} | "
                 f"{g['max_on_target']} | **{g['max_ont_pres']}** |")
    L += ["", "## Configurations", "", "| method | layer | m | steps | response | preserved | resp ∧ pres | on target | "
          "**on target ∧ pres** | measurable | \\|r−3\\| med [IQR] | scene (measurable) med [IQR] | scene (all) | "
          "subject DINOv2 | subject IoU |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in o["configs"]:
        L.append(f"| {c['method']} | {c['layer']} | {c['m']:g} | {c['sched']} | {c['response']} | {c['preserved']} | "
                 f"{c['resp_pres']} | {c['on_target']} | **{c['ont_pres']}** | {c['measurable']}/{c['n']} | "
                 f"{c['err_med']:.2f} [{c['err_q1']:.2f}, {c['err_q3']:.2f}] | {c['scene_med_meas']:.3f} "
                 f"[{c['scene_q1_meas']:.3f}, {c['scene_q3_meas']:.3f}] | {c['scene_med_all']:.3f} | "
                 f"{c['dino_subj_med']:.3f} | {c['iou_med']:.3f} |")
    L += ["", f"## Learned vs random ({o['n_tests']} exact sign tests, unadjusted)", "",
          "The random control replaces only the activation direction and keeps the learned noise-alignment term.", "",
          "| layer | m | steps | outcome | learned only | random only | p |", "|---|---|---|---|---|---|---|"]
    for t in o["learned_vs_random"]:
        L.append(f"| {t['layer']} | {t['m']:g} | {t['sched']} | {t['outcome']} | {t['learned_only']} | "
                 f"{t['random_only']} | {t['p']:.3f} |")
    open(path, "w").write("\n".join(L) + "\n")


def plot(S, fl, layers, path, pilot=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"attn": "#d1495b", "late": "#2e86ab", "mid": "#6a4c93"}
    mk = {"early": "o", "middle": "s", "late": "^", "all": "D"}
    fig, (ax, st) = plt.subplots(1, 2, figsize=(12.5, 6.2), gridspec_kw=dict(width_ratios=[4, 1.3]))
    low = []
    for (meth, L, m, s), v in sorted(S.items()):
        if v["measurable"] < MIN_COV:
            low.append(((meth, L, m, s), v))
            continue
        face = col[L] if meth == "narfm" else "white"
        ax.errorbar(v["err_med"], v["scene_med_meas"],
                    xerr=[[v["err_med"] - v["err_q1"]], [v["err_q3"] - v["err_med"]]],
                    yerr=[[v["scene_med_meas"] - v["scene_q1_meas"]], [v["scene_q3_meas"] - v["scene_med_meas"]]],
                    fmt=mk[s], mfc=face, mec=col[L], ecolor=col[L], alpha=0.85, ms=4 + 2.5 * m, elinewidth=0.6,
                    capsize=0)
        ax.annotate(f"{v['measurable']}", (v["err_med"], v["scene_med_meas"]), fontsize=6, xytext=(3, 3),
                    textcoords="offset points", color="#444")
    if fl and fl["measurable"]:
        ax.axhline(fl["scene_med_all"], color="#999", lw=0.8, ls=":")
        ax.text(ax.get_xlim()[1], fl["scene_med_all"], " unsteered floor", va="bottom", ha="right", fontsize=7, color="#777")
    for k, v in (pilot or {}).items():
        if k == "bokeh":
            ax.plot(v["err_med"], v["scene_med_meas"], "s", color="#1b7f3b", ms=9)
            ax.annotate(f"BokehDiff (pilot, {v['measurable']}/{v['n']} measurable)", (v["err_med"], v["scene_med_meas"]),
                        fontsize=7, xytext=(6, -10), textcoords="offset points", color="#1b7f3b")
        else:
            ax.plot(v["err_med"], 0.0, "*", mfc="white", mec="#555", ms=11)
            ax.annotate("post-hoc blur: constructed control\n(scene change 0 by construction; not a validated winner)",
                        (v["err_med"], 0.0), fontsize=6.5, xytext=(6, 4), textcoords="offset points", color="#555")
    ax.axvline(TOL, color="#999", lw=0.8, ls="--")
    ax.text(TOL, ax.get_ylim()[1], " on-target tolerance", va="top", fontsize=7, color="#777")
    ax.set_xlabel("|measured added blur − 3 px|  (px; median over measurable scenes, IQR bars)")
    ax.set_ylabel("scene change  (1 − DINOv2 patch similarity; same scenes; IQR bars)")
    ax.set_title("NA-RFM layer sweep: target error vs scene change (best = bottom left)", fontsize=11, loc="left")
    ax.grid(alpha=0.25)
    ax.set_xlim(left=0)
    ymax = max([v["scene_q3_meas"] for v in S.values() if v["measurable"] >= MIN_COV]
               + [v["scene_med_all"] for _, v in low] + [0.1]) * 1.08
    ax.set_ylim(0, ymax)
    for i, ((meth, L, m, s), v) in enumerate(low):
        face = col[L] if meth == "narfm" else "white"
        st.plot(0, v["scene_med_all"], mk[s], mfc=face, mec=col[L], ms=4 + 2.5 * m, alpha=0.85)
    st.set_xticks([])
    st.set_ylim(ax.get_ylim())
    st.set_title(f"< {MIN_COV} of 10 measurable\n(scene change, all scenes)", fontsize=8)
    st.grid(alpha=0.25)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=col[L], marker="o", ls="", label=f"{L} layer") for L in layers]
    h += [Line2D([], [], color="k", marker=mk[s], ls="", mfc="w", label=f"{s} steps") for s in mk]
    h += [Line2D([], [], color="k", marker="o", ls="", label="filled = learned, hollow = random direction"),
          Line2D([], [], color="k", marker="o", ls="", ms=4, label="marker size = strength (0.5, 1, 2)")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=7.5, frameon=False)
    fig.text(0.01, 0.005, "Numbers at points: measurable scenes of 10. Random direction keeps the learned noise-alignment "
             "term. Dev prompts only.", fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
