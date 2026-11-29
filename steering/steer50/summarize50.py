"""E9: score and summarise night 50 (CPU). Robust to missing or incomplete experiments.

usage:  python summarize50.py <outputs/steer50>
"""
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

INK2, GRID, SURF, BLUE, ORANGE = "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6", "#eb6834"


def load(out, name):
    p = out / f"{name}.jsonl"
    return [json.loads(l) for l in p.open()] if p.exists() else []


def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def iqr(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return (float(np.percentile(v, 25)), float(np.percentile(v, 75))) if v else (float("nan"),) * 2


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def f(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def akey(r):
    c = r.get("cfg")
    if isinstance(c, dict):
        return f"{r['arm']}|{c['layer']}|w{c['w']:g}|s{c['s']:g}"
    return r.get("arm") or r.get("cfg")


# ---------------------------------------------------------------- E5
def e5_tables(out):
    R = load(out, "e5")
    if not R:
        return ["E5: no records."], {}
    by = {}
    for r in R:
        by.setdefault(akey(r), {})[r["pair"]] = r
    pairs = sorted({r["pair"] for r in R})
    L = ["| arm | final: measurable | r med [IQR] | |r − r_target| med | DINOv2 med | ΔE med | immediate r med | "
         "x0 edit size | ε change | NA size |", "|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for k, d in sorted(by.items(), key=lambda kv: (kv[0] != "none", kv[0])):
        fin = [x["final"] for x in d.values()]
        rs = [x["r"] for x in fin if x["measurable"]]
        te = [abs(x["final"]["r"] - x["r_target"]) for x in d.values()
              if x["final"]["measurable"] and np.isfinite(x["r_target"])]
        imm = [x["immediate"]["r"] for x in d.values() if "immediate" in x and x["immediate"]["measurable"]]
        s = dict(n=len(d), meas=len(rs), r_med=med(rs), te_med=med(te), dino=med([x["dino_change"] for x in fin]),
                 de=med([x["de"] for x in fin]), imm=med(imm), x0=med([x.get("x0_rel_med") for x in d.values()]),
                 eps=med([x.get("eps_rel_med") for x in d.values()]), na=med([x.get("na_rel_med") for x in d.values()]))
        summ[k] = s
        q = iqr(rs)
        L.append(f"| {k} | {s['meas']}/{s['n']} | {f(s['r_med'])} [{f(q[0])}, {f(q[1])}] | {f(s['te_med'])} | "
                 f"{f(s['dino'], 3)} | {f(s['de'])} | {f(s['imm'])} | {f(s['x0'], 3)} | {f(s['eps'], 4)} | {f(s['na'], 3)} |")
    # component question (README): paired vs matched controls at the final level
    comp = ["", "**Component question** (final level; paired added radius; exact sign tests, unadjusted):", "",
            "| component | control | n both | wins | losses | p | blur (med ≥ 0.5, ≥ 8 meas.) | preserved | credible |",
            "|---|---|---|---|---|---|---|---|---|"]
    pairs_of = lambda a, b: [(by[a][p]["final"]["r"], by[b][p]["final"]["r"]) for p in pairs
                             if p in by.get(a, {}) and p in by.get(b, {}) and by[a][p]["final"]["measurable"]
                             and by[b][p]["final"]["measurable"]]
    checks = [("na", ["na_shuf1", "na_shuf2"])]
    for k in by:
        if k.startswith("act|"):
            checks.append((k, [k.replace("act|", "rand1|"), k.replace("act|", "rand2|")]))
        if k.startswith("both|"):
            checks.append((k, [k.replace("both|", "rand_both|")]))
    cred = {}
    for a, ctrls in checks:
        if a not in summ:
            continue
        s = summ[a]
        blur = bool(s["meas"] >= 8 and np.isfinite(s["r_med"]) and s["r_med"] >= 0.5)
        pres = bool(s["dino"] <= 0.05 and s["de"] <= 4)
        ok_all = True
        for b in ctrls:
            pr = pairs_of(a, b)
            w = sum(x > y for x, y in pr)
            l_ = sum(x < y for x, y in pr)
            beat = w >= 9
            ok_all &= beat
            comp.append(f"| {a} | {b} | {len(pr)} | {w} | {l_} | {f(sign_p(w, l_), 3)} | {blur} | {pres} | |")
        cred[a] = bool(blur and pres and ok_all)
        comp[-1] = comp[-1][:-3] + f" **{cred[a]}** |"
    return L + comp, dict(summ=summ, credible=cred)


# ---------------------------------------------------------------- E6 / E8
def gen_table(out, name):
    R = load(out, name)
    if not R:
        return [f"{name}: no records."], {}
    by = {}
    for r in R:
        by.setdefault(akey(r), {})[r["case"]] = r
    L = ["| config | n | **on target ∧ preserved** | on target | preserved | measurable | redraws | |r − 3| med [IQR] "
         "(meas.) | scene med (meas.) | scene med (all) | x0 edit size | ε change |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    S = {}
    for k, d in by.items():
        v = list(d.values())
        meas = [x for x in v if x["measurable"]]
        te = [x["target_err"] for x in meas]
        s = dict(n=len(v), ontp=sum(x["on_target"] and x["preserved"] for x in v), ont=sum(x["on_target"] for x in v),
                 pres=sum(x["preserved"] for x in v), meas=len(meas), redraw=sum(x.get("redraw", False) for x in v),
                 err=med(te), err_iqr=iqr(te), scene_m=med([x["scene"] for x in meas]),
                 scene_m_iqr=iqr([x["scene"] for x in meas]), scene_all=med([x["scene"] for x in v]),
                 x0=med([x.get("x0_rel_med") for x in v]), eps=med([x.get("eps_rel_med") for x in v]))
        S[k] = s
    order = sorted(S, key=lambda k: (-S[k]["ontp"], S[k]["err"] if np.isfinite(S[k]["err"]) else 9e9, S[k]["scene_all"]))
    for k in order:
        s = S[k]
        L.append(f"| {k} | {s['n']} | **{s['ontp']}** | {s['ont']} | {s['pres']} | {s['meas']} | {s['redraw']} | "
                 f"{f(s['err'])} [{f(s['err_iqr'][0])}, {f(s['err_iqr'][1])}] | {f(s['scene_m'], 3)} | "
                 f"{f(s['scene_all'], 3)} | {f(s['x0'], 3)} | {f(s['eps'], 4)} |")
    # learned vs matched random on paired target error (unmeasurable = worst; both unmeasurable = tie)
    cmp_ = ["", "**Learned vs matched random** (paired |r − 3|; unmeasurable counted worst; exact sign test, unadjusted):",
            "", "| learned | control | better | worse | ties | p |", "|---|---|---|---|---|---|"]
    for k in by:
        for a, b in (("act|", "rand1|"), ("act|", "rand2|"), ("na+act|", "na+rand1|")):
            if k.startswith(a):
                c = b + k[len(a):]
                if c not in by:
                    continue
                w = l_ = t = 0
                for cid, x in by[k].items():
                    y = by[c].get(cid)
                    if y is None:
                        continue
                    ex = x["target_err"] if x["measurable"] else 9e9
                    ey = y["target_err"] if y["measurable"] else 9e9
                    w, l_, t = w + (ex < ey), l_ + (ex > ey), t + (ex == ey)
                cmp_.append(f"| {k} | {c} | {w} | {l_} | {t} | {f(sign_p(w, l_), 3)} |")
    return L + (cmp_ if name == "e6" else []), S


def _short(k):
    return k.replace("|enc|", " ").replace("|", " ").replace("rep_", "repaired ")


def _place_labels(ax, items, fontsize=6.5):
    """Greedy non-overlapping labels: try offsets around each point, keep the first whose box hits nothing placed."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    placed = []
    offs = [(5, 4, "left"), (5, -11, "left"), (-5, 4, "right"), (-5, -11, "right"), (5, 13, "left"),
            (5, -20, "left"), (-5, 13, "right"), (-5, -20, "right"), (5, 22, "left"), (5, -29, "left")]
    for x, y, txt in sorted(items, key=lambda t: -t[1]):
        best = None
        for dx, dy, ha in offs:
            t = ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize,
                            color=INK2, ha=ha)
            bb = t.get_window_extent(r).expanded(1.04, 1.15)
            if not any(bb.overlaps(o) for o in placed):
                best = bb
                break
            t.remove()
        if best is None:                               # no free slot: keep the first offset with a leader line
            t = ax.annotate(txt, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=fontsize, color=INK2)
            best = t.get_window_extent(r)
        placed.append(best)


def pareto(out, S6, S8, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.62], wspace=0.12)
    axes = [fig.add_subplot(gs[0, 0])]
    axes.append(fig.add_subplot(gs[0, 1], sharex=axes[0], sharey=axes[0]))
    kax = fig.add_subplot(gs[0, 2])
    kax.axis("off")
    fig.patch.set_facecolor(SURF)
    floor = S6.get("none")
    key, n = [], 0
    for ax, S, col, title in ((axes[0], S6, BLUE, "E6: NA-RFM, encoder layer"),
                              (axes[1], S8, ORANGE, "E8: TFG (\u03c1 configurations skipped: \u03c1 check failed)")):
        ax.set_facecolor(SURF)
        items = []
        key.append(("E6 (NA-RFM)" if ax is axes[0] else "E8 (TFG)", None))
        SS = dict(S)
        if ax is axes[1] and floor is not None:
            SS = {"none": floor, **S}
        for k, s in sorted(SS.items(), key=lambda kv: (kv[1]["err"] if np.isfinite(kv[1]["err"]) else 9)):
            if s["meas"] < 1 or not np.isfinite(s["err"]):
                key.append((f"   \u2013  {_short(k)}: 0/{s['n']} measurable, not plotted", INK2))
                continue
            n += 1
            ctrl = ("rand" in k or "shuf" in k)
            mk = "D" if k in ("none", "historical") else ("s" if ctrl else "o")
            c = INK2 if k == "none" else col
            ax.errorbar(s["err"], s["scene_m"], xerr=[[s["err"] - s["err_iqr"][0]], [s["err_iqr"][1] - s["err"]]],
                        yerr=[[s["scene_m"] - s["scene_m_iqr"][0]], [s["scene_m_iqr"][1] - s["scene_m"]]],
                        fmt=mk, color=c, mfc=SURF if ctrl else c, ms=7, lw=0.7, capsize=0, alpha=0.9)
            items.append((s["err"], s["scene_m"], str(n)))
            key.append((f"{n:>3}  {_short(k)}{'  (control)' if ctrl else ''}:  {s['meas']}/{s['n']} measurable, "
                        f"ok {s['ontp']}/{s['n']}", c))
        ax.axvline(1.33, color=INK2, lw=1, ls=":")
        ax.text(1.36, 0.005, "on-target\ntolerance", fontsize=7.5, color=INK2, va="bottom")
        ax.axhline(0.15, color=INK2, lw=0.8, ls="--")
        ax.text(3.25, 0.153, "scene limit", fontsize=7.5, color=INK2, ha="right", va="bottom")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("|measured added blur \u2212 3 px|\nmedian over measurable prompts, IQR bars")
        ax.grid(color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlim(-0.1, 3.3)
        ax.set_ylim(-0.01, 0.34)
        _place_labels(ax, items, fontsize=8)
    plt.setp(axes[1].get_yticklabels(), visible=False)
    axes[0].set_ylabel("scene change, 1 \u2212 DINOv2 patch similarity (same prompts)")
    y = 1.0
    for txt, c in key:
        kax.text(0.0, y, txt, transform=kax.transAxes, fontsize=7.6, va="top",
                 color=c if c else "#1d1c1a", fontweight="normal" if c else "bold", family="DejaVu Sans")
        y -= 0.033
    kax.text(0.0, y - 0.01, "ok = on target \u2227 preserved (out of 10 dev prompts)\nfilled = method; hollow square = "
             "random-direction control;\ndiamond = no edit (floor) / historical TFG", transform=kax.transAxes,
             fontsize=7.6, va="top", color=INK2)
    fig.suptitle("Night 50: target error vs scene change; lower left is better", fontsize=11, x=0.01, ha="left")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.13)
    fig.savefig(path, dpi=150, facecolor=SURF)
    plt.close(fig)


def e5_bars(c5, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = c5.get("summ", {})
    keys = [k for k in ["none", "na", "na_shuf1", "na_shuf2"] if k in s]
    keys += sorted(k for k in s if k.endswith("|enc|w0.7|s4"))
    keys += sorted(k for k in s if "|mid|" in k)
    if not keys:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(keys))
    axes[0].bar(x, [s[k]["r_med"] for k in keys], color=BLUE)
    axes[1].bar(x, [s[k]["dino"] for k in keys], color=ORANGE)
    axes[0].set_ylabel("final median added blur (px)")
    axes[1].set_ylabel("final median DINOv2 change")
    axes[1].axhline(0.05, color=INK2, ls="--", lw=1)
    axes[1].text(len(keys) - 0.5, 0.051, "preservation limit 0.05", fontsize=8, color=INK2, ha="right", va="bottom")
    axes[0].axhline(0.5, color=INK2, ls="--", lw=1)
    axes[0].text(len(keys) - 0.5, 0.51, "credibility threshold 0.5 px", fontsize=8, color=INK2, ha="right", va="bottom")
    for ax in axes:
        ax.set_xticks(x, [k.replace("|enc|w0.7|s4", " enc").replace("|mid|w0.7|s4", " mid") + f"\n({s[k]['meas']}/{s[k]['n']})"
                          for k in keys], fontsize=7.5, rotation=30, ha="right")
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    fig.suptitle("E5 CamEdit component test (final level, w 0.7, s 4; mid = historical layer)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sheet(imgdir, rows, cols, path, W=200, need=None):
    """Crop sheet; columns with no image for any row are dropped, and rows lacking every `need` column are dropped."""
    from PIL import Image, ImageDraw
    def ip(r, c):                                   # "other_dir:col" reads that column from a sibling folder
        d, c = (imgdir.parent / c.split(":")[0], c.split(":")[1]) if ":" in c else (imgdir, c)
        return d / f"{r}_{c}.jpg"
    has = lambda r, c: ip(r, c).exists()
    cols = [c for c in cols if any(has(r, c) for r in rows)]
    if need:
        rows = [r for r in rows if any(has(r, c) for c in need)]
    tiles = []
    for r in rows:
        line = []
        for c in cols:
            p = ip(r, c)
            im = Image.open(p).convert("RGB").resize((W, W)) if p.exists() else Image.new("RGB", (W, W), (230, 230, 230))
            cv = Image.new("RGB", (W, W + 14), (252, 252, 251))
            cv.paste(im, (0, 14))
            ImageDraw.Draw(cv).text((2, 1), f"{r} {c.split(':')[-1]}"[:34], fill=(20, 20, 20))
            line.append(np.asarray(cv))
        tiles.append(np.concatenate(line, 1))
    if tiles:
        Image.fromarray(np.concatenate(tiles, 0)).save(path, quality=88)


def main(out):
    out = Path(out)
    sd = out / "summary"
    sd.mkdir(exist_ok=True)
    L = ["# Night 50 summary (auto-generated)", ""]
    led = json.loads((out / "ledger.json").read_text()) if (out / "ledger.json").exists() else {}
    L += ["## Compute ledger", "", f"Total {sum(s['h'] for s in led.get('sessions', [])):.2f} GPU-h; "
          f"by part {json.dumps({k: round(v, 2) for k, v in led.get('stage_h', {}).items()})}; sessions "
          f"{[(s['gpu'], round(s['h'], 2)) for s in led.get('sessions', [])]}", ""]
    L += ["## Stage status", ""]
    for p in sorted((out / "stages").glob("*.json")):
        j = json.loads(p.read_text())
        if p.stem == "E1_audit":                      # per-layer dicts: show each layer's check
            j = {f"{k}_ok": v.get("ok") for k, v in j.items() if isinstance(v, dict)}
        L.append(f"- **{p.stem}**: " + json.dumps({k: v for k, v in j.items() if not isinstance(v, (dict, list)) or k in
                                                    ("trimmed",)}, default=float)[:600])
    for name in ("E1_audit", "E3_encoder", "E4_smoke", "E7_tfg_smoke"):
        p = out / "stages" / f"{name}.json"
        if p.exists():
            L += ["", f"### {name}", "", "```", json.dumps(json.loads(p.read_text()), indent=1, default=float)[:4000], "```"]
    c5 = {}
    try:
        t5, c5 = e5_tables(out)
        L += ["", "## E5 CamEdit component test", ""] + t5
        e5_bars(c5, sd / "e5_components.png")
    except Exception:
        L += ["", "E5 summary error:", "```", traceback.format_exc()[-1500:], "```"]
    S6 = S8 = {}
    try:
        t6, S6 = gen_table(out, "e6")
        L += ["", "## E6 encoder generation screen", ""] + t6
    except Exception:
        L += ["", "E6 summary error:", "```", traceback.format_exc()[-1500:], "```"]
    try:
        t8, S8 = gen_table(out, "e8")
        L += ["", "## E8 repaired-TFG screen", ""] + t8
    except Exception:
        L += ["", "E8 summary error:", "```", traceback.format_exc()[-1500:], "```"]
    try:
        pareto(out, S6, S8, sd / "pareto50.png")
    except Exception:
        L += ["", "Pareto error:", "```", traceback.format_exc()[-1500:], "```"]
    try:
        cases = ["d01", "d03", "d04", "d05"]
        sheet(out / "e6img", cases, ["none", "na", "act_enc_w0.7_s4", "rand1_enc_w0.7_s4", "na+act_enc_w0.7_s4",
                                     "act_enc_w1.4_s12", "rand1_enc_w1.4_s12", "na+act_enc_w1.4_s12"], sd / "sheet_e6.jpg", W=256)
        sheet(out / "e8img", cases, ["e6img:none", "historical", "rep_both_.25_2", "rep_rho_.25", "rep_mu_2", "rep_rho_1", "rep_mu_8",
                                     "rep_both_1_8"], sd / "sheet_e8.jpg", W=256)
        pr = sorted({p.name.split("_")[0] for p in (out / "e5img").glob("*_camedit.jpg")})
        sheet(out / "e5img", pr, ["none", "camedit", "na", "na_shuf1", "act_enc_w0.7_s4", "rand1_enc_w0.7_s4",
                                  "both_enc_w0.7_s4", "rand_both_enc_w0.7_s4"], sd / "sheet_e5.jpg", W=256,
              need=["na", "act_enc_w0.7_s4"])
    except Exception:
        L += ["", "Sheet error:", "```", traceback.format_exc()[-1500:], "```"]
    (sd / "summary.md").write_text("\n".join(L))
    (sd / "summary.json").write_text(json.dumps(dict(e5=c5, e6=S6, e8=S8), default=float, indent=1))
    print("\n".join(L[:80]))


if __name__ == "__main__":
    main(sys.argv[1])
