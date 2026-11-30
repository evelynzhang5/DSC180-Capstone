"""Study 4 Stage A amendment: audit the pairs after the exact training transform (README amendment 1).
The recipe opens each image and calls .resize((256, 256)) (PIL default resampling) on both members of a pair; that
exact call is applied here. At 256 px:
  r          added background blur, round-40 disk fit on background tiles (64 px, 16 px grid, round-48 texture rule);
             render: background mask = stored regions, nearest-downsampled; camedit: far = disparity <= 40% quantile
             (round 48's rule), disparity area-downsampled
  subject    render: mean |delta| on the subject interior (eroded 4 px at 256), expected ~0;
             camedit: near-region sharpness ratio (round 48's DoG ratio, near = disparity >= 70% quantile)
  identical  both members have the same size and were produced by the same call
Writes outputs/slider54/pairs/audit256.json. Reported; not a gate (the pairs are frozen).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common54 as K  # noqa: E402
import numpy as np    # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_erosion  # noqa: E402

E, Mx = K.E, K.Mx
PO = K.OUT / "pairs"
RAW = Path.home() / "slider54_raw"


def tiles256(sharp, far):
    gy, gx = np.gradient(Mx.gray(sharp))
    grad = np.sqrt(gx ** 2 + gy ** 2)
    c = [(float(grad[y:y + 64, x:x + 64].mean()), y, x) for y in range(0, 193, 16) for x in range(0, 193, 16)
         if far[y:y + 64, x:x + 64].all()]
    out = []
    for tex, y, x in sorted(c, reverse=True):
        if tex < Mx.TEX:
            break
        if all(abs(y - t["y"]) >= 64 or abs(x - t["x"]) >= 64 for t in out):
            out.append(dict(y=y, x=x))
        if len(out) >= 8:
            break
    return out


def load256(p):
    return np.asarray(Image.open(p).resize((256, 256)).convert("RGB")).astype(np.float64)


def fit(s, b, far):
    t = tiles256(s, far)
    return float(Mx.blur40.TileStack(s, t).measure(b)["r"]) if len(t) >= 2 else float("nan"), len(t)


def main():
    out = dict(render={}, camedit={})
    for p in sorted((PO / "render" / "sharp").glob("*.png")):
        cid = p.stem
        s, b = load256(p), load256(PO / "render" / "blur" / p.name)
        R = Mx.load_regions(E.D / "scenes" / cid / "regions.npz")
        bg = R["background"].astype(bool)[::2, ::2]
        sj = binary_erosion(R["subject"].astype(bool)[::2, ::2], iterations=4)
        r, nt = fit(s, b, bg)
        out["render"][cid] = dict(r256=r, n_tiles=nt,
                                  subj_mae=float(np.abs(s - b)[sj].mean()) if sj.any() else float("nan"))
    for p in sorted((PO / "camedit" / "sharp").glob("*.png")):
        cid = p.stem
        s, b = load256(p), load256(PO / "camedit" / "blur" / p.name)
        disp = np.load(RAW / f"{cid}_disp.npy").astype(np.float64)
        disp = np.asarray(Image.fromarray(disp.astype(np.float32)).resize((256, 256), Image.BOX))
        far, near = disp <= np.quantile(disp, 0.4), disp >= np.quantile(disp, 0.7)
        r, nt = fit(s, b, far)
        out["camedit"][cid] = dict(r256=r, n_tiles=nt, near_ratio256=float(Mx.dog_ratio(s, b, near)))
    summ = {}
    for cond, d in out.items():
        r = np.array([v["r256"] for v in d.values()], float)
        fin = r[np.isfinite(r)]
        summ[cond] = dict(n=len(d), measurable=int(len(fin)), r256_median=float(np.median(fin)) if len(fin) else None,
                          r256_p10_p90=list(np.percentile(fin, [10, 90])) if len(fin) else None)
    summ["render"]["subj_mae_median"] = float(np.nanmedian([v["subj_mae"] for v in out["render"].values()]))
    summ["camedit"]["near_ratio256_median"] = float(np.median([v["near_ratio256"] for v in out["camedit"].values()]))
    summ["camedit"]["near_ratio256_below_0.75"] = int(sum(v["near_ratio256"] < 0.75 for v in out["camedit"].values()))
    out["summary"] = summ
    (PO / "audit256.json").write_text(json.dumps(out, indent=1, default=float))
    K.log("check54", f"audit256 {json.dumps(summ, default=float)}")


if __name__ == "__main__":
    main()
