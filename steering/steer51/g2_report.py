"""Study 3 G2 analysis (frozen with the plan, before any G2 output). CPU only; reads outputs/steer51/d/anchor/anchor.json
and, if present, the blinded visual labels visual.json + visual_key.json; writes g2_report.json.

Primary (per arm, all 21 development scenes in the denominator; unmeasurable = failure):
  success = 3 px reached (|r - 3| <= 1.33) AND subject preserved (G1 thresholds: interior DINO, HF both sides, SSIM)
            AND background preserved (blur-matched structure); Wilson 95% interval.
Paired comparisons (same scenes): A1 vs A0, A1 vs A2, A1 vs A3, A2 vs A3: discordant counts and exact two-sided
  McNemar p. "Better" needs p < 0.05; otherwise "no demonstrated difference" (n = 21 has low power; not equivalence).
Region reporting for every arm and the VAE control: on-target, subject_ok, bg_ok rates; medians of r, |r - 3|,
  interior DINO / HF / SSIM / MAE, band MAE, background structure.
Boundary flag: band MAE above the same scene's VAE control (VAE round trip of the post-processing image).
Secondary, matched delivered blur: a scene is matched for a pair of arms when both r are finite and differ by <= 0.5 px;
  matched: paired median differences (scene bootstrap 95% CI, 10,000 resamples, seed 0) of interior DINO, HF, SSIM,
  MAE, band MAE, background structure; unmatched scenes listed with both r.
Decision rule (each row evaluated and reported; rows are not exclusive):
  R1 useful internal preservation mechanism: A1 better than A0 on primary success (McNemar p < 0.05) and A1's
     on-target count >= A0's - 1
  R2 no demonstrated benefit from anchoring during sampling: A1 not better than A2 (McNemar p >= 0.05 or A2 ahead)
  R3 preservation unresolved: A1 and A2 both subject_ok >= 90% but (bg_ok < 90% or boundary flag >= 25% of scenes)
     in either arm
  R4 no practical advantage for guidance on this task: A3's success count >= every guided arm's (A0, A1, A2)
Visual (blinded, fixed resolution): label counts per arm (V0 none, V1 subject change, V2 background/scene change,
  V3 artifact incl. seams), and agreement with the metric verdicts.
Noise reference (amendment): C_f2 = F2's stored g3 output; A0 vs C_f2 outcome flips = run-to-run GPU noise alone.
usage:  python steering/steer51/g2_report.py
"""
import json
import math
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2] / "outputs" / "steer51" / "d" / "anchor"
ARMS = ("A0_none", "A1_latent", "A2_restore", "A3_post")
ALL = ARMS + ("C_vae", "C_f2")
MET = ("int_dino", "int_hf", "int_ssim", "int_mae", "band_mae", "bg_struct")


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_median(v, B=10000, seed=0):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    m = np.median(np.random.default_rng(seed).choice(v, (B, len(v)), replace=True), axis=1)
    return dict(median=float(np.median(v)), ci=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], n=len(v))


def main():
    res = json.loads((D / "anchor.json").read_text())
    sc = {c: v for c, v in res["scenes"].items() if "scores" in v}
    n = len(sc)
    S = {a: {c: v["scores"][a] for c, v in sc.items()} for a in ALL}
    flag = {a: {c: bool(S[a][c]["band_mae"] > S["C_vae"][c]["band_mae"]) for c in sc} for a in ALL}
    arms = {}
    for a in ALL:
        k = sum(s["success"] for s in S[a].values())
        arms[a] = dict(success=k, n=n, wilson95=list(wilson(k, n)),
                       on_target=sum(s["on_target"] for s in S[a].values()),
                       subject_ok=sum(s["subject_ok"] for s in S[a].values()),
                       bg_ok=sum(s["bg_ok"] for s in S[a].values()),
                       boundary_flag=sum(flag[a].values()),
                       r=boot_median([s["r"] for s in S[a].values()]),
                       abs_err=boot_median([abs(s["r"] - 3) for s in S[a].values()]),
                       **{m: boot_median([s[m] for s in S[a].values()]) for m in MET})
    pairs = {}
    for x, y in (("A1_latent", "A0_none"), ("A1_latent", "A2_restore"), ("A1_latent", "A3_post"),
                 ("A2_restore", "A3_post")):
        b = sum(S[x][c]["success"] and not S[y][c]["success"] for c in sc)
        cc = sum(S[y][c]["success"] and not S[x][c]["success"] for c in sc)
        matched = [c for c in sc if np.isfinite(S[x][c]["r"]) and np.isfinite(S[y][c]["r"])
                   and abs(S[x][c]["r"] - S[y][c]["r"]) <= 0.5]
        pairs[f"{x}_vs_{y}"] = dict(
            x_only=b, y_only=cc, mcnemar_p=mcnemar(b, cc), x_better=bool(b > cc and mcnemar(b, cc) < 0.05),
            matched_n=len(matched),
            unmatched={c: [S[x][c]["r"], S[y][c]["r"]] for c in sorted(set(sc) - set(matched))},
            matched_diff={m: boot_median([S[x][c][m] - S[y][c][m] for c in matched]) for m in MET})
    pairs["noise_A0_vs_C_f2"] = dict(flips=sum(S["A0_none"][c]["success"] != S["C_f2"][c]["success"] for c in sc),
                                     r_absdiff=boot_median([abs(S["A0_none"][c]["r"] - S["C_f2"][c]["r"]) for c in sc]))
    A = arms
    p10, p12 = pairs["A1_latent_vs_A0_none"], pairs["A1_latent_vs_A2_restore"]
    R = dict(
        R1_internal_mechanism=bool(p10["x_better"] and A["A1_latent"]["on_target"] >= A["A0_none"]["on_target"] - 1),
        R2_no_benefit_over_restoration=not p12["x_better"],
        R3_preservation_unresolved=bool(all(A[a]["subject_ok"] >= 0.9 * n for a in ("A1_latent", "A2_restore")) and any(
            A[a]["bg_ok"] < 0.9 * n or A[a]["boundary_flag"] >= 0.25 * n for a in ("A1_latent", "A2_restore"))),
        R4_post_processing_best=all(A["A3_post"]["success"] >= A[a]["success"]
                                    for a in ("A0_none", "A1_latent", "A2_restore")))
    out = dict(n=n, incomplete=res.get("incomplete"), arms=arms, pairs=pairs, decision=R,
               checks={c: v["checks"] for c, v in res["scenes"].items()},
               per_scene={c: {a: dict(r=S[a][c]["r"], success=S[a][c]["success"], subject_ok=S[a][c]["subject_ok"],
                                      bg_ok=S[a][c]["bg_ok"], band_mae=S[a][c]["band_mae"]) for a in ALL}
                          for c in sorted(sc)})
    if (D / "visual.json").exists():
        vis, key = json.loads((D / "visual.json").read_text()), json.loads((D / "visual_key.json").read_text())
        lab = {a: {} for a in ARMS}
        for c, letters in vis.items():
            for L_, labels in letters.items():
                lab[key[c][L_]][c] = labels
        out["visual"] = {a: dict(counts={v: sum(v in ls for ls in lab[a].values()) for v in ("V0", "V1", "V2", "V3")},
                                 metric_fail_and_V0=sum("V0" in lab[a][c] and not S[a][c]["success"] for c in lab[a]),
                                 metric_pass_and_not_V0=sum("V0" not in lab[a][c] and S[a][c]["success"]
                                                            for c in lab[a]),
                                 labels=lab[a]) for a in ARMS}
    (D / "g2_report.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("n", "decision")}, indent=1))
    for a in ALL:
        x = arms[a]
        print(f"{a:11s} success {x['success']}/{n} on_target {x['on_target']} subj {x['subject_ok']} bg {x['bg_ok']} "
              f"bandflag {x['boundary_flag']} r {x['r']['median'] if x['r'] else None}")
    for k, v in pairs.items():
        print(k, {q: v.get(q) for q in ("x_only", "y_only", "mcnemar_p", "matched_n", "flips")})


if __name__ == "__main__":
    main()
