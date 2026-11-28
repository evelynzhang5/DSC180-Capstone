"""Night-49 figures that need no GPU (CPU, from saved results).

  python figs49.py <results_dir> <stage1_image_dir> <out_dir>

1. fig_ablation.png  - Stage 2, 12 planned pairs: median added blur and scene change per component (m = 1, sign +),
                       immediate vs final_all. Two panels, never a shared y-axis.
2. fig_noise_levels.png - Stage 3: AUC, x0 edit size and immediate learned-minus-random blur vs sigma.
3. fig_stage1_grid.jpg - Stage 1: unsteered reference vs learned and random attn edits on the 4 frozen screening
                         prompts (d01, d03, d04, d05), labelled with measured added blur and scene change.
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"          # validated pair (light): immediate, final_all
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})

COMPS = [("na", "NA only"), ("act", "activation only"), ("rand_act", "random act."), ("full", "full (act + NA)"),
         ("rand_full", "random act. + NA")]
LEVELS = [("imm", "immediately after the edit", BLUE), ("final_all", "final image (edit every step)", ORANGE)]


def ablation(res, out):
    rows = json.loads((res / "s2_rows.json").read_text())["rows"]
    pairs = sorted({r["pair"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    x = np.arange(len(COMPS))
    bw = 0.38
    n_by_comp = {}
    handles = []
    for j, (lvl, lab, col) in enumerate(LEVELS):
        r_med, d_med = [], []
        for comp, _ in COMPS:
            R = [r for r in rows if r["comp"] == comp and r["m"] == 1.0 and r["sign"] == 1]
            rs = [r[lvl]["r"] for r in R if r[lvl]["measurable"]]
            r_med.append(np.median(rs) if rs else np.nan)
            n_by_comp.setdefault(comp, []).append(len(rs))
            d_med.append(np.median([r[lvl]["dino_change"] for r in R]))
        xs = x + (j - 0.5) * bw
        handles.append(axes[0].bar(xs, r_med, bw * 0.9, color=col, label=lab))
        axes[1].bar(xs, d_med, bw * 0.9, color=col)
        for xi, v in zip(xs, r_med):
            axes[0].text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
        for xi, v in zip(xs, d_med):
            axes[1].text(xi, v + 0.0012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    fl = axes[0].axhline(0.13, color=INK2, lw=1, ls=":")
    pl = axes[1].axhline(0.05, color=INK2, lw=1, ls="--")
    axes[0].legend([fl], ["measurement floor ≈ 0.13 px"], frameon=False, fontsize=8.5, loc="upper center")
    axes[1].legend([pl], ["preservation limit 0.05"], frameon=False, fontsize=8.5, loc="upper center")
    axes[0].set_ylabel("median added blur (px, measurable pairs)")
    axes[0].set_title("Blur: noise alignment accounts for nearly all of it", loc="left", fontsize=11, color=INK)
    axes[1].set_ylabel("median scene change (DINOv2, 1 − cos)")
    axes[1].set_title("Scene change: the arms that blur sit at or above the preservation limit", loc="left", fontsize=11,
                      color=INK)
    labels = [f"{l}\n({'/'.join(sorted(set(map(str, n_by_comp[c]))))} of {len(pairs)} meas.)" for c, l in COMPS]
    for ax in axes:
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, 1.25)
    axes[1].set_ylim(0, 0.1)
    fig.legend(handles, [h.get_label() for h in handles], frameon=False, ncol=2, fontsize=9.5,
               loc="upper left", bbox_to_anchor=(0.01, 0.94))
    fig.suptitle("Stage 2 component ablation: mid layer, edit at σ = 0.346, m = 1, sign +, 12 CamEdit val pairs",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.text(0.01, 0.01, "Random arms randomize only the activation direction; 'random act + NA' keeps the learned "
             "noise-alignment term. Frozen verdict: no credible learned blur response.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    fig.savefig(out / "fig_ablation.png", dpi=160)
    plt.close(fig)


def noise_levels(res, out):
    s3 = json.loads((res / "s3.json").read_text())
    ks = sorted(s3["auc"]["mid"], key=int)
    sig = [s3["sigma"][k] for k in ks]
    auc = [s3["auc"]["mid"][k]["auc"] for k in ks]
    size = [s3["immediate"]["mid"][k]["act_rel_med"] for k in ks]
    diff = [s3["immediate"]["mid"][k]["diff_med"] for k in ks]
    nb = [s3["immediate"]["mid"][k]["n_both"] for k in ks]
    kc = 0.346
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True)
    panels = [(auc, "AUC (val + test, raw projection)", "Detection: high at every σ ≤ 1.5", (0.8, 1.01)),
              (size, "x0 edit size (‖term‖ / ‖x0‖)", "Same hook, very different edit size", None),
              (diff, "learned − random added blur (px)", "Immediate effect is largest where the edit is", None)]
    for ax, (v, yl, t, lim) in zip(axes, panels):
        ax.plot(sig, v, color=BLUE, lw=2, marker="o", ms=7, mec=SURF, mew=2)
        ax.axvline(kc, color=INK2, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(sig, [f"{s:.2g}" for s in sig])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylabel(yl, fontsize=9)
        ax.set_title(t, loc="left", fontsize=10.5, color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        if lim:
            ax.set_ylim(*lim)
        else:
            ax.set_ylim(bottom=-0.05 * max(x for x in v if np.isfinite(x)), top=1.2 * max(x for x in v if np.isfinite(x)))
        ax.set_xlabel("noise level σ (log)")
    axes[0].text(kc * 1.08, 0.82, "collection σ\n(Stage 2 edits)", fontsize=8, color=INK2)
    for s, d, n in zip(sig, diff, nb):
        axes[2].annotate("unmeasurable" if not np.isfinite(d) else f"n={n}", (s, d if np.isfinite(d) else 0),
                         textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color=INK2)
    fig.suptitle("Stage 3: the direction recognises blur across noise levels; its immediate effect is largest where "
                 "the edit is largest (confounded; mid layer, m = 1; descriptive)", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "fig_noise_levels.png", dpi=160)
    plt.close(fig)


def stage1_grid(imgdir, out):
    recs = {}
    for ln in open(imgdir / "records.jsonl"):
        r = json.loads(ln)
        recs[(r["case"], r["cfg_key"], r["method"])] = r
    cols = [("refs/dev", None, "unsteered reference"),
            ("images/dev/narfm_attn_m0.5_late", ("narfm", "narfm|attn|m0.5|late"), "learned, m 0.5, late"),
            ("images/dev/random_attn_m0.5_late", ("random", "random|attn|m0.5|late"), "random, m 0.5, late"),
            ("images/dev/narfm_attn_m1_late", ("narfm", "narfm|attn|m1|late"), "learned, m 1, late"),
            ("images/dev/random_attn_m1_late", ("random", "random|attn|m1|late"), "random, m 1, late"),
            ("images/dev/narfm_attn_m1_middle", ("narfm", "narfm|attn|m1|middle"), "learned, m 1, middle"),
            ("images/dev/random_attn_m1_middle", ("random", "random|attn|m1|middle"), "random, m 1, middle")]
    W, H = 256, 34
    rows = []
    for case in ("d01", "d03", "d04", "d05"):
        tiles = []
        for d, key, lab in cols:
            im = Image.open(imgdir / d / f"{case}.png").convert("RGB").resize((W, W), Image.LANCZOS)
            canvas = Image.new("RGB", (W, W + H), SURF)
            canvas.paste(im, (0, H))
            dr = ImageDraw.Draw(canvas)
            dr.text((4, 2), f"{case}  {lab}", fill=INK)
            if key:
                r = None
                for (c, ck, mth), v in recs.items():
                    if c == case and mth == key[0] and ck.endswith(key[1].split("|", 1)[1]):
                        r = v
                if r:
                    blur = f"+{r['r']:.2f} px" if r["measurable"] else "blur unmeasurable"
                    dr.text((4, 17), f"{blur}; scene {r['scene']:.2f}", fill=INK2)
            tiles.append(np.asarray(canvas))
        rows.append(np.concatenate(tiles, 1))
    g = np.concatenate(rows, 0)
    Image.fromarray(g).save(out / "fig_stage1_grid.jpg", quality=90)


if __name__ == "__main__":
    res, imgdir, out = (Path(a) for a in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    ablation(res, out)
    noise_levels(res, out)
    stage1_grid(imgdir, out)
    print("written", sorted(p.name for p in out.iterdir()))
