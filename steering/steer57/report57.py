"""Study 7 queue 5 report (frozen with the plan; CPU). Reads outputs/steer57/steer57.json (+ study 6 for queue 1),
writes outputs/steer57/report57.json and figures in outputs/steer57/figs/. All 21 scenes in every denominator;
x03 reported inside the full set and as a sensitivity analysis.
usage:  python steering/steer57/report57.py
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "steering" / "ground56"))
import report56 as R6  # noqa: E402

D = REPO / "outputs" / "steer57"
FIG = D / "figs"
FIX5 = ("s02", "s06", "x04", "x07", "s10")


def arm_table(scenes, cids):
    names = sorted({a for c in cids for a in scenes[c]["scores"]})
    out = {}
    for a in names:
        ss = [scenes[c]["scores"].get(a) for c in cids]
        if any(s is None for s in ss):
            out[a] = dict(incomplete=True, n_scored=sum(s is not None for s in ss))
            ss = [s for s in ss if s is not None]
        rm = [s["r"] for s in ss if s["measurable"]]
        k = sum(s["success"] for s in ss)
        out.setdefault(a, {}).update(
            success=k, wilson95=R6.wilson(k, len(cids)), coverage=sum(s["measurable"] for s in ss),
            on_target=sum(s["on_target"] for s in ss), subject_ok=sum(s["subject_ok"] for s in ss),
            bg_ok=sum(s["bg_ok"] for s in ss), r_median=float(np.median(rm)) if rm else None,
            int_hf_median=float(np.nanmedian([s["int_hf"] for s in ss])),
            int_mae_median=float(np.nanmedian([s["int_mae"] for s in ss])),
            band_mae_median=float(np.nanmedian([s["band_mae"] for s in ss])),
            mean_abs_median=float(np.median([s["mean_abs_vs_ref"] for s in ss])))
    return out


def q1_readings(q1, th, cids):
    """study 6's H/S/R with AG = all-step grounding, and again with AG := guidance-window grounding (AGw)."""
    sc = {c: q1["scenes"][c] for c in cids}
    out = {"AG_all_steps": R6.analyse(sc, th, cids)}
    alt = {c: dict(scores={(k.replace("AGw|", "AG|") if k.startswith("AGw|") else
                            ("AGall|" + k[3:] if k.startswith("AG|") else k)): v for k, v in sc[c]["scores"].items()})
           for c in cids}
    out["AG_guidance_window"] = R6.analyse(alt, th, cids)
    for k in out:
        out[k] = {x: out[k][x] for x in ("selected", "H", "S", "R", "matched_AG_vs_A0", "matched_AG_vs_A2",
                                         "selected_AG_vs_A2", "S_detail", "tests_unadjusted")}
    return out


def plots(res, t4, t1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for tab, mk in ((t1, "s"), (t4, "o")):
        for a, v in tab.items():
            if v.get("r_median") is None:
                continue
            fam = a.split("|")[0]
            ax[0].scatter(v["r_median"], v["mean_abs_median"], marker=mk, s=18)
            ax[0].annotate(a, (v["r_median"], v["mean_abs_median"]), fontsize=6)
            ax[1].scatter(v["coverage"], v["success"], marker=mk, s=18)
            ax[1].annotate(a, (v["coverage"], v["success"]), fontsize=6)
    ax[0].axvline(3, color="grey", lw=0.8)
    ax[0].set(xlabel="median added background blur r (px, measurable)", ylabel="median mean |Δ| to reference",
              title="blur vs scene change (21 dev scenes)")
    ax[1].set(xlabel="coverage (measurable /21)", ylabel="joint success /21", title="coverage and joint success")
    fig.tight_layout()
    fig.savefig(FIG / "tradeoff57.png", dpi=130)
    plt.close(fig)
    tags = [k for k in res if k.startswith("q2_") and isinstance(res[k], dict) and "log" in res[k]] + \
           [k for k in res if k.startswith("q3_") and isinstance(res[k], dict) and "log" in res[k]]
    if tags:
        fig, ax = plt.subplots(1, len(tags), figsize=(4 * len(tags), 3.2), squeeze=False)
        for i, t in enumerate(tags):
            lg = res[t]["log"]
            ax[0, i].plot([x["it"] for x in lg], [x["loss"] for x in lg], lw=0.6)
            ck = res[t]["ckpt"]
            ax2 = ax[0, i].twinx()
            ax2.plot([int(k) for k in ck], [ck[k]["summary"]["r_median"] or 0 for k in ck], "o-", color="C3", ms=3)
            ax[0, i].set(title=t, xlabel="iteration", ylabel="training loss")
            ax2.set_ylabel("eval median r (px)", color="C3")
        fig.tight_layout()
        fig.savefig(FIG / "training57.png", dpi=130)
        plt.close(fig)


def grids(res):
    from PIL import Image, ImageDraw
    q4 = res.get("q4", {})
    arms = [a for a in q4.get("arms", []) if "|c" in a and not a.startswith("R")][:9] + \
           [a for a in q4.get("arms", []) if a.startswith("NARFM|")][:1]
    if not arms:
        return
    S_, H = 160, 14
    g = Image.new("RGB", (S_ * (len(arms) + 1), H + len(FIX5) * (S_ + H)), "white")
    d = ImageDraw.Draw(g)
    for j, a in enumerate(["reference"] + arms):
        d.text((j * S_ + 2, 2), a, fill="black")
    for i, c in enumerate(FIX5):
        y = H + i * (S_ + H)
        g.paste(Image.open(REPO / "outputs" / "ground56" / "img" / c / "reference.png").resize((S_, S_)), (0, y))
        d.text((2, y + S_ + 2), c, fill="black")
        for j, a in enumerate(arms, 1):
            p = D / "q4" / c / f"{a.replace('|', '_')}.jpg"
            if p.exists():
                g.paste(Image.open(p).resize((S_, S_)), (j * S_, y))
                s = q4["scenes"][c]["scores"].get(a, {})
                rr = "n/a" if not s.get("measurable") else f"{s['r']:.1f}"
                d.text((j * S_ + 2, y + S_ + 2), f"r {rr} {'S' if s.get('success') else ''}"
                       f"{'s' if s.get('subject_ok') else 'x'}{'b' if s.get('bg_ok') else 'x'}", fill="black")
    FIG.mkdir(parents=True, exist_ok=True)
    g.save(FIG / "grid57_q4.jpg", quality=88)


def main():
    res = json.loads((D / "steer57.json").read_text())
    th = res["thresholds"]
    out = dict(q0=res.get("q0"), q2_gate=res.get("q2_gate"), q2_meta=res.get("q2_meta"), q3_meta=res.get("q3_meta"),
               skipped=res.get("skipped"), timing=res.get("timing"), peak_gb=res.get("peak_gb"))
    for t in [k for k in res if k[:3] in ("q2_", "q3_") and isinstance(res[k], dict) and "ckpt" in res[k]]:
        out[t] = dict(ckpt={k: dict(norm=v["norm"], **v["summary"]) for k, v in res[t]["ckpt"].items()},
                      selected=res[t].get("selected_ckpt"), skipped_nonfinite=res[t].get("skipped_nonfinite"),
                      n_iter=res[t].get("n_iter"), stopped_budget_at=res[t].get("stopped_budget_at"))
    t1 = t4 = {}
    for tag, cids_f in (("all21", lambda cs: cs), ("without_x03", lambda cs: [c for c in cs if c != "x03"])):
        if "q1" in res:
            cids = cids_f(sorted(res["q1"]["scenes"]))
            out.setdefault("q1", {})[tag] = dict(arms=arm_table(res["q1"]["scenes"], cids),
                                                 readings=q1_readings(res["q1"], th, cids))
            if tag == "all21":
                t1 = out["q1"][tag]["arms"]
        if "q4" in res:
            cids = cids_f(sorted(res["q4"]["scenes"]))
            out.setdefault("q4", {})[tag] = dict(arms=arm_table(res["q4"]["scenes"], cids))
            if tag == "all21":
                t4 = out["q4"][tag]["arms"]
    if "q4" in res:
        out["q4"]["selected_c"] = res["q4"].get("selected_c")
        out["q4"]["val_rows"] = res["q4"].get("val_rows")
        out["q4"]["grounded_new"] = res["q4"].get("grounded_new")
        out["q4"]["incomplete"] = res["q4"].get("incomplete")
    if "q1" in out:
        out["q1"]["readings_changed_without_x03"] = {
            k: [x for x in ("H", "S", "R") if out["q1"]["all21"]["readings"][k][x] !=
                out["q1"]["without_x03"]["readings"][k][x]] for k in out["q1"]["all21"]["readings"]}
    (D / "report57.json").write_text(json.dumps(out, indent=1, default=float))
    try:
        plots(res, t4, t1)
        grids(res)
    except Exception as ex:                       # figures are secondary; the JSON report is primary
        print("figures failed:", ex)
    for name, tab in (("q1", t1), ("q4", t4)):
        print(f"== {name} (21 scenes)")
        for a, v in tab.items():
            print(f"{a:16s} succ {v['success']:2d} cov {v['coverage']:2d} on {v['on_target']:2d} subj {v['subject_ok']:2d} "
                  f"bg {v['bg_ok']:2d} r {v['r_median']} hf {v['int_hf_median']:.3f}")
    print("q2 gate:", json.dumps(res.get("q2_gate", {}).get("any_passed")), "skipped:", res.get("skipped"))


if __name__ == "__main__":
    main()
