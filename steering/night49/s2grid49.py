"""Display grid for Stage 2 (regenerated: the capped stage saved metrics only).

The first 6 planned pairs in sha1 order (no selection), m = 1, sign +, layer from Stage 1. Columns: sharp x0, real
CamEdit blur x0, then na, act, rand_act, full, rand_full. Two grids: immediate x0 at k_c, and `final_all` (edit at
every step to 49). Same GPU type and code path as Stage 2 (`Diag.run`, `edit_cfg`); each regenerated image is
re-measured and compared with the stored Stage 2 row, as a reproduction check. No new conditions; no verdict.

usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/night49/s2grid49.py
"""
import json

import numpy as np
from PIL import Image, ImageDraw

import night49 as N

OUT = N.OUTN / "s2"
COMPS = ["na", "act", "rand_act", "full", "rand_full"]
W = 192


def tile(a, label):
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((W, W), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 16], fill=(0, 0, 0))
    d.text((4, 2), label, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    L = N.Ledger()
    L.stage = "figs"
    ctx = N.RN.Ctx()
    D = N.Diag(ctx)
    kc, _ = N.k_collect(ctx.sd)
    layer = N.jload(N.stage_file("s1"))["top_layers"][0]
    stored = json.loads((OUT / "rows.json").read_text())["rows"]
    idx = {(r["pair"], r["comp"], r["layer"], r["m"], r["sign"]): r for r in stored}
    rows = {"imm": [], "final_all": []}
    repro = []
    for p in N.diag_pairs()[:6]:
        sh, bl = N.load_pair(p["id"])
        blur, focus = N.pair_regions(sh, bl)
        zt = D.noised(sh, p["id"], kc)
        zb = D.noised(bl, p["id"], kc)
        imm0, fin0, _ = D.run(zt, kc, None, persist=False)
        immb, finb, _ = D.run(zb, kc, None, persist=False)
        mi = N.PairMeter(ctx.M, imm0, blur, focus)
        mf = N.PairMeter(ctx.M, fin0, blur, focus)
        r_imm = [tile(imm0, f"{p['id']} sharp"), tile(immb, "CamEdit blur")]
        r_fin = [tile(fin0, f"{p['id']} sharp"), tile(finb, "CamEdit blur")]
        for comp in COMPS:
            e = N.edit_cfg(D, layer, comp, 1.0, 1)
            imm, fall, _ = D.run(zt, kc, e, persist=True)
            s = idx[(p["id"], comp, None if comp == "na" else layer, 1.0, 1)]          # KeyError if missing
            a, b = mi(imm), mf(fall)
            if s:
                repro.append(dict(pair=p["id"], comp=comp,
                                  imm_r=(a["r"], s["imm"]["r"]), fin_r=(b["r"], s["final_all"]["r"]),
                                  imm_dino=(a["dino_change"], s["imm"]["dino_change"])))
            fr = lambda m: "unmeas." if not m["measurable"] else f"{m['r']:+.2f}px"
            r_imm.append(tile(imm, f"{comp} {fr(a)} D{a['dino_change']:.2f}"))
            r_fin.append(tile(fall, f"{comp} {fr(b)} D{b['dino_change']:.2f}"))
        rows["imm"].append(np.concatenate(r_imm, 1))
        rows["final_all"].append(np.concatenate(r_fin, 1))
        L.tick()
        N.log(f"s2grid {p['id']} done")
    for lvl, R in rows.items():
        Image.fromarray(np.concatenate(R, 0)).save(OUT / f"grid_{lvl}_m1.jpg", quality=90)
    assert len(repro) == 6 * len(COMPS), len(repro)
    exact = all((np.isnan(x[0]) and np.isnan(x[1])) or x[0] == x[1] for r in repro for x in (r["imm_r"], r["fin_r"]))
    (OUT / "grid_repro.json").write_text(json.dumps(dict(exact=exact, rows=repro), default=float, indent=1))
    L.stage = None
    L.tick()
    N.log(f"##### s2grid done: reproduction exact={exact}; total {L.total():.2f} GPU h")


if __name__ == "__main__":
    main()
