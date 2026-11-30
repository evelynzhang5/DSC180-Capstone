"""Study 3 G2b analysis (frozen with the plan, before any G2b output). CPU only; reads d/anchor/grid.json and G2's
anchor.json (A3 post-processing and the VAE control, which have no strength), writes d/anchor/g2b_report.json.

1. Per configuration (arm @ eta), all 21 scenes in the denominator: success (3 px reached and subject and background
   preserved, G1 thresholds), on target, subject OK, background OK, boundary flag (band MAE above the scene's VAE
   control), median r; Wilson 95%.
2. Primary, practical control (selection on development data; confirmation comes later on fresh scenes): for each
   method (A0 none, A1 latent, A2 restore) the eta with the most successes; ties -> smaller median |r - 3|; then the
   smaller eta. The chosen configurations are written to `selected` and frozen for the confirmation round.
   Paired McNemar at each eta (A1 vs A0, A1 vs A2).
3. Secondary, matched-blur diagnosis: for each scene and method pair, among all (eta_x, eta_y) with both r measurable
   and |r_x - r_y| <= 0.5 px, the pair with the smallest |r_x - r_y| (ties: equal eta, then smaller eta). Matched
   scenes: McNemar on subject_ok and paired median differences (bootstrap 95% CI, 10,000, seed 0) of interior DINO /
   HF / SSIM / MAE, band MAE, background structure. Unmatched scenes are listed with every configuration's r.
   Pre-stated reading:
     Q1 anchoring improves subject preservation over unanchored guidance at comparable blur: A1 vs A0 matched,
        subject_ok McNemar p < 0.05 in A1's favour.
     Q2 measurable advantage over output restoration without worse boundaries or background: A1 vs A2 matched,
        subject_ok McNemar p < 0.05 in A1's favour AND band MAE difference CI upper <= 0 AND background structure
        difference CI lower >= -0.01. Otherwise: "no demonstrated advantage for this anchoring configuration".
4. Reference-assisted (diagnostic only, labelled as such): per scene and method, the eta whose r is closest to 3,
   and the resulting success count. Not evidence that a practical controller can pick that strength.
usage:  python steering/steer51/g2b_report.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g2_report import boot_median, mcnemar, wilson  # noqa: E402

import numpy as np  # noqa: E402

D = Path(__file__).resolve().parents[2] / "outputs" / "steer51" / "d" / "anchor"
ETAS = (0.009, 0.018, 0.036)
METH = ("A0_none", "A1_latent", "A2_restore")
MET = ("int_dino", "int_hf", "int_ssim", "int_mae", "band_mae", "bg_struct")


def main():
    g = json.loads((D / "grid.json").read_text())
    g2 = json.loads((D / "anchor.json").read_text())["scenes"]
    sc = sorted(c for c, v in g["scenes"].items() if all(f"{m}@{e}" in v["scores"] for m in METH for e in ETAS))
    n = len(sc)
    S = {c: dict(g["scenes"][c]["scores"], **{k: g2[c]["scores"][k] for k in ("A3_post", "C_vae")}) for c in sc}
    vb = {c: S[c]["C_vae"]["band_mae"] for c in sc}
    cfg = {}
    for key in [f"{m}@{e}" for m in METH for e in ETAS] + ["A3_post", "C_vae"]:
        ss = [S[c][key] for c in sc]
        k = sum(s["success"] for s in ss)
        cfg[key] = dict(success=k, n=n, wilson95=list(wilson(k, n)), on_target=sum(s["on_target"] for s in ss),
                        subject_ok=sum(s["subject_ok"] for s in ss), bg_ok=sum(s["bg_ok"] for s in ss),
                        boundary_flag=sum(S[c][key]["band_mae"] > vb[c] for c in sc),
                        r=boot_median([s["r"] for s in ss]), abs_err=boot_median([abs(s["r"] - 3) for s in ss]),
                        **{m: boot_median([s[m] for s in ss]) for m in MET})
    sel = {}
    for m in METH:
        rank = sorted(ETAS, key=lambda e: (-cfg[f"{m}@{e}"]["success"],
                                           cfg[f"{m}@{e}"]["abs_err"]["median"] if cfg[f"{m}@{e}"]["abs_err"] else 9, e))
        sel[m] = rank[0]
    paired = {}
    for e in ETAS:
        for x, y in (("A1_latent", "A0_none"), ("A1_latent", "A2_restore")):
            b = sum(S[c][f"{x}@{e}"]["success"] and not S[c][f"{y}@{e}"]["success"] for c in sc)
            cc = sum(S[c][f"{y}@{e}"]["success"] and not S[c][f"{x}@{e}"]["success"] for c in sc)
            paired[f"{x}_vs_{y}@{e}"] = dict(x_only=b, y_only=cc, mcnemar_p=mcnemar(b, cc))
    matched = {}
    for x, y in (("A1_latent", "A0_none"), ("A1_latent", "A2_restore")):
        rows, un = [], {}
        for c in sc:
            best = None
            for ex in ETAS:
                for ey in ETAS:
                    rx, ry = S[c][f"{x}@{ex}"]["r"], S[c][f"{y}@{ey}"]["r"]
                    if np.isfinite(rx) and np.isfinite(ry) and abs(rx - ry) <= 0.5:
                        key = (abs(rx - ry), ex != ey, min(ex, ey))
                        if best is None or key < best[0]:
                            best = (key, ex, ey)
            if best is None:
                un[c] = {k: S[c][k]["r"] for k in [f"{x}@{e}" for e in ETAS] + [f"{y}@{e}" for e in ETAS]}
            else:
                rows.append((c, S[c][f"{x}@{best[1]}"], S[c][f"{y}@{best[2]}"], best[1], best[2]))
        b = sum(p["subject_ok"] and not q["subject_ok"] for _, p, q, _, _ in rows)
        cc = sum(q["subject_ok"] and not p["subject_ok"] for _, p, q, _, _ in rows)
        diff = {m: boot_median([p[m] - q[m] for _, p, q, _, _ in rows]) for m in MET}
        matched[f"{x}_vs_{y}"] = dict(n=len(rows), pairs={c: [ex, ey] for c, _, _, ex, ey in rows}, unmatched=un,
                                      subject_ok_x_only=b, subject_ok_y_only=cc, mcnemar_p=mcnemar(b, cc), diff=diff)
    m10, m12 = matched["A1_latent_vs_A0_none"], matched["A1_latent_vs_A2_restore"]
    d12 = m12["diff"]
    q = dict(
        Q1_anchoring_improves_over_unanchored=bool(m10["subject_ok_x_only"] > m10["subject_ok_y_only"]
                                                   and m10["mcnemar_p"] < 0.05),
        Q2_advantage_over_restoration=bool(m12["subject_ok_x_only"] > m12["subject_ok_y_only"] and m12["mcnemar_p"] < 0.05
                                           and d12["band_mae"] is not None and d12["band_mae"]["ci"][1] <= 0
                                           and d12["bg_struct"] is not None and d12["bg_struct"]["ci"][0] >= -0.01))
    ra = {}
    for m in METH:
        pick = {c: min(ETAS, key=lambda e: (abs(S[c][f"{m}@{e}"]["r"] - 3) if np.isfinite(S[c][f"{m}@{e}"]["r"])
                                            else 99, e)) for c in sc}
        ra[m] = dict(success=sum(S[c][f"{m}@{pick[c]}"]["success"] for c in sc), n=n, picks=pick)
    out = dict(n=n, incomplete=g.get("incomplete"), controls=g.get("controls"), configs=cfg, selected=sel,
               paired=paired, matched=matched, decision=q, reference_assisted=ra)
    (D / "g2b_report.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in cfg.items():
        print(f"{k:18s} success {v['success']:2d}/{n} on_target {v['on_target']:2d} subj {v['subject_ok']:2d} "
              f"bg {v['bg_ok']:2d} bandflag {v['boundary_flag']:2d} r {v['r']['median'] if v['r'] else None}")
    print("selected", sel)
    print("decision", q)
    for k, v in matched.items():
        print(k, "n", v["n"], "subj x/y", v["subject_ok_x_only"], v["subject_ok_y_only"], "p", v["mcnemar_p"],
              "unmatched", list(v["unmatched"]))
    print("reference-assisted", {m: v["success"] for m, v in ra.items()})


if __name__ == "__main__":
    main()
