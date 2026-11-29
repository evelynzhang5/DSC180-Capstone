"""Study 3 F3 analysis (frozen with the plan, before any F3 output). CPU only; reads outputs/steer51/d/f3/f3.json and
the visual review outputs/steer51/d/f3/visual.json (written before this script is first run), writes f3_report.json.

Primary outcome: success = measurable and |r - 3| <= 1.33 and subject preserved (DINOv2 CLS >= 0.85, DoG log-ratio
>= -0.35) and background structure (grey std ratio >= 0.8), on the final image; every eligible scene in the
denominator (unmeasurable = failure). 95% Wilson interval, scene level.
Pre-stated reading: Wilson lower bound >= 0.30 -> "F2's feasibility replicates on fresh scenes";
upper bound < 0.30 -> "does not replicate"; otherwise inconclusive.
Secondary (reported, not gating): outcome classes; median final r, |r - 3|, r at step 44 and the step-44 -> final drop
(scene bootstrap, 10,000 resamples, seed 0, percentile 95% CI); subject DINO; subject pixel change (mean |delta|,
interior mean, fraction of pixels > 10 grey levels); background MAE to the target; visual failure labels; the
post-processing baseline (target itself) on every metric; cost per phase.
usage:  python steering/steer51/f3_report.py
"""
import json
import math
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2] / "outputs" / "steer51" / "d" / "f3"


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def boot_median(v, B=10000, seed=0):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(v, (B, len(v)), replace=True), axis=1)
    return dict(median=float(np.median(v)), ci=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], n=len(v))


def main():
    res = json.loads((D / "f3.json").read_text())
    vis = json.loads((D / "visual.json").read_text()) if (D / "visual.json").exists() else {}
    sc = res["scenes"]
    el = {c: v for c, v in sc.items() if v.get("eligible")}
    n = len(el)
    k = sum(v["outcome"] == "success" for v in el.values())
    lo, hi = wilson(k, n)
    reading = ("F2's feasibility replicates on fresh scenes" if lo is not None and lo >= 0.30 else
               "does not replicate" if hi is not None and hi < 0.30 else "inconclusive")
    kb = sum(v["baseline_success"] for v in el.values())
    out = dict(
        scenes_total=len(sc), eligible=n, excluded=sorted(c for c, v in sc.items() if not v.get("eligible")),
        incomplete=res.get("incomplete"),
        primary=dict(success=k, n=n, rate=k / n if n else None, wilson95=[lo, hi], reading=reading),
        outcomes={o: sum(v["outcome"] == o for v in el.values())
                  for o in ("success", "transient", "content_change", "not_reached", "unmeasurable")},
        final_r=boot_median([v["final"]["r"] for v in el.values()]),
        abs_err=boot_median([abs(v["final"]["r"] - 3) for v in el.values()]),
        xend_r=boot_median([v["xend"]["r"] for v in el.values()]),
        drop_xend_to_final=boot_median([v["xend"]["r"] - v["final"]["r"] for v in el.values()]),
        dino_subj=boot_median([v["final"]["dino_subj"] for v in el.values()]),
        subj_mae=boot_median([v["guided_subject"]["subj_mae"] for v in el.values()]),
        subj_mae_interior=boot_median([v["guided_subject"]["subj_mae_interior"] for v in el.values()]),
        subj_frac_gt10=boot_median([v["guided_subject"]["subj_frac_gt10"] for v in el.values()]),
        bg_mae_to_target=boot_median([v["mae_to_target_bg"] for v in el.values()]),
        bg_mae_ref_to_target=boot_median([v["mae_ref_to_target_bg"] for v in el.values()]),
        baseline=dict(success=kb, n=n, wilson95=list(wilson(kb, n)),
                      final_r=boot_median([v["baseline"]["r"] for v in el.values()]),
                      dino_subj=boot_median([v["baseline"]["dino_subj"] for v in el.values()]),
                      subj_mae=boot_median([v["baseline_subject"]["subj_mae"] for v in el.values()]),
                      subj_mae_interior=boot_median([v["baseline_subject"]["subj_mae_interior"]
                                                     for v in el.values()])),
        visual=dict(labels={c: vis.get(c) for c in sorted(el)},
                    counts={lab: sum(lab in (vis.get(c) or {}).get("labels", []) for c in el)
                            for lab in ("V1_subject_change", "V2_scene_change", "V3_artifact", "V0_none")}),
        cost_s=dict(reference=float(sum(v["s_reference"] for v in sc.values())),
                    target=float(sum(v.get("s_target", 0) for v in sc.values())),
                    guided=float(sum(v.get("s_guided", 0) for v in sc.values())),
                    total=float(sum(v["seconds"] for v in sc.values()))),
        per_scene={c: dict(outcome=v["outcome"], r=v["final"]["r"], xend_r=v["xend"]["r"],
                           dino=v["final"]["dino_subj"], subj_mae=v["guided_subject"]["subj_mae"],
                           baseline_r=v["baseline"]["r"]) for c, v in sorted(el.items())})
    (D / "f3_report.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k_: out[k_] for k_ in ("eligible", "excluded", "primary", "outcomes", "final_r", "abs_err",
                                              "drop_xend_to_final", "dino_subj", "subj_mae", "baseline", "cost_s")},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
