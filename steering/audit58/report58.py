"""Study 8 report (frozen with the plan; CPU). Reads outputs/audit58/audit58.json, writes report58.json and prints the
pre-stated readings A1-A4 and B1-B2 (README).
usage:  python steering/audit58/report58.py
"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2] / "outputs" / "audit58"
HF_LO = -0.065


def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def main():
    res = json.loads((D / "audit58.json").read_text())
    out = dict(checks=res.get("checks"), stopped=res.get("stopped"), timing=res.get("timing"), peak_gb=res.get("peak_gb"))
    ob = res.get("objective", {})
    p1, p2, p3, p4 = (ob.get(k, {}) for k in ("p1", "p2", "p3", "p4"))
    # A1
    a1 = {}
    for c, rows in p1.items():
        L = {k: v["L_bgtask"] for k, v in rows.items()}
        a1[c] = dict(losses=L, losses_whole={k: v["L_whole"] for k, v in rows.items()},
                     r={k: v["r"] for k, v in rows.items()},
                     margin=L["reference"] - L["target_bg_3px"], decoder_floor=L["vae_target_bg"] - L["target_bg_3px"],
                     target_lowest=bool(L["target_bg_3px"] == min(L.values())),
                     gen_ranking=sorted((k for k in L if k.startswith("gen_")), key=lambda k: L[k]))
        a1[c]["floor_ge_margin"] = bool(a1[c]["decoder_floor"] >= a1[c]["margin"])
    out["A1"] = dict(per_scene=a1, floor_ge_margin_count=sum(v["floor_ge_margin"] for v in a1.values()), n=len(a1),
                     reading="cannot separate target from doing nothing at decoder precision"
                     if sum(v["floor_ge_margin"] for v in a1.values()) >= 3 else "target separable from doing nothing")
    # A2
    sub_dom = sum(v["g_subj"] > v["g_bg"] for v in p2.values())
    out["A2"] = dict(per_scene=p2, subject_dominates_count=sub_dom, n=len(p2),
                     reading="subject preservation dominates the update" if sub_dom >= 3 else
                     "background matching dominates (compromise if descent still lowers r)")
    # A3
    a3, mis, ali = {}, 0, 0
    for c, rows in p3.items():
        st = rows["start"]
        row = {}
        for k, v in rows.items():
            if k == "start":
                continue
            dr = (v["r"] - st["r"]) if (v["measurable"] and st["measurable"]) else None
            row[k] = dict(dL_cont=v["L_bgtask_continuation"] - st["L_bgtask_continuation"], dL_full=v["L_bgtask"] - st["L_bgtask"],
                          dr=dr, measurable=v["measurable"], subject_ok=v["subject_ok"], bg_ok=v["bg_ok"],
                          d_mean_abs=v["mean_abs_vs_ref"] - st["mean_abs_vs_ref"])
        a3[c] = row
        desc = [row[f"{g}|descent|{e}"] for g in ("own",) for e in ("0.1", "0.3")]
        if all(d["dL_cont"] < 0 for d in desc) and all(d["dr"] is None or d["dr"] <= 0 for d in desc):
            mis += 1
        if any(d["dr"] is not None and d["dr"] >= 0.3 for d in desc):
            ali += 1
    out["A3"] = dict(per_scene=a3, misaligned_count=mis, aligned_count=ali, n=len(p3),
                     reading="misaligned" if mis >= 3 else ("aligned" if ali >= 3 else "mixed"))
    # A4
    mx = max((v["max_abs"] for r in p4.values() for v in r.values()), default=None)
    rel = max((abs(v["L_cont"] - v["L_full"]) / max(v["L_full"], 1e-12) for r in p4.values() for v in r.values()), default=None)
    out["A4"] = dict(per_scene=p4, max_abs=mx, max_rel_loss_diff=rel,
                     reading="no training-inference mismatch" if (mx is not None and mx <= 2 and rel < 0.01) else "mismatch (see per v)")
    # B
    g = res.get("grounding", {}).get("scenes", {})
    b1, b2 = {}, {}
    for k in ("34", "39", "44"):
        ref_hf = [s["k"][k]["immediate"]["ref_vs_normal"]["int_hf"] for s in g.values() if k in s["k"]]
        self_hf = [s["k"][k]["immediate"]["self_vs_normal"]["int_hf"] for s in g.values() if k in s["k"]]
        b1[k] = dict(ref_vs_normal_int_hf_median=med(ref_hf), self_vs_normal_int_hf_median=med(self_hf),
                     ref_vs_normal_int_ssim_median=med([s["k"][k]["immediate"]["ref_vs_normal"]["int_ssim"] for s in g.values() if k in s["k"]]),
                     ref_vs_normal_bg_struct_median=med([s["k"][k]["immediate"]["ref_vs_normal"]["bg_struct"] for s in g.values() if k in s["k"]]),
                     self_vs_normal_mean_abs_median=med([s["k"][k]["immediate"]["self_vs_normal_mean"] for s in g.values() if k in s["k"]]))
        single = [s["k"][k]["final"]["none"]["int_hf"] - s["k"][k]["final"]["single_step"]["int_hf"] for s in g.values() if k in s["k"]]
        full = [s["k"][k]["final"]["none"]["int_hf"] - s["k"][k]["final"]["from_k_on"]["int_hf"] for s in g.values() if k in s["k"]]
        frac = med([a / b for a, b in zip(single, full) if abs(b) > 1e-6])
        b2[k] = dict(softening_single_median=med(single), softening_from_k_median=med(full), fraction_median=frac,
                     noise_floor_mean_abs_median=med([s["k"][k]["final"]["none_vs_A0_mean"] for s in g.values() if k in s["k"]]),
                     subject_ok={n: sum(s["k"][k]["final"][n]["subject_ok"] for s in g.values() if k in s["k"])
                                 for n in ("none", "single_step", "from_k_on")},
                     reading=None if frac is None else ("mostly immediate" if frac >= 0.5 else "accumulates"))
    imm = any(v["ref_vs_normal_int_hf_median"] is not None and v["ref_vs_normal_int_hf_median"] < HF_LO
              and abs(v["self_vs_normal_int_hf_median"] or 0) <= 0.01 for v in b1.values())
    out["B1"] = dict(per_k=b1, n=len(g), reading="immediate change at identical states" if imm else "no immediate change beyond threshold")
    out["B2"] = dict(per_k=b2)
    (D / "report58.json").write_text(json.dumps(out, indent=1, default=float))
    print("checks", out["checks"])
    for k in ("A1", "A2", "A3", "A4", "B1"):
        print(k, out[k]["reading"])
    for k, v in b1.items():
        print(" B1", k, {a: (round(b, 3) if b is not None else None) for a, b in v.items()})
    for k, v in b2.items():
        print(" B2", k, v)


if __name__ == "__main__":
    main()
