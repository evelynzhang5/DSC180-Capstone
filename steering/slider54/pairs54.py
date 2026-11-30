"""Study 4 Stage A: training pairs and their audit (README Stage A; frozen before any output).
render : round 51 train-split eligible SD scenes; sharp = stored image, blur = target_of(y, al) (3 px background disk)
camedit: 63 round-48 CamEdit train pairs (ids in outputs/slider54/camedit_ids.json, chosen on the login node by the
         frozen rule: train split, measured r in [2, 6], first 63 by id), raw files in ~/slider54_raw; centre-cropped
         square, resized to 512 (LANCZOS)
Exclusion: render pairs unmeasurable or r outside [1, 6]. If either condition keeps < 50, both are cut to the smaller
count (first n by id). Writes outputs/slider54/pairs/<cond>/{blur,sharp}/<id>.png and pairs/audit.json.
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/slider54/pairs54.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common54 as K  # noqa: E402
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402

T, E, N, Mx = K.T, K.E, K.N, K.Mx
PO = K.OUT / "pairs"
RAW = Path.home() / "slider54_raw"


def save(cond, cid, sharp, blur):
    for f, a in (("sharp", sharp), ("blur", blur)):
        (PO / cond / f).mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(a).astype(np.uint8)).save(PO / cond / f / f"{cid}.png")


def square512(p):
    im = Image.open(p).convert("RGB")
    w, h = im.size
    m = min(w, h)
    return np.asarray(im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m))
                      .resize((512, 512), Image.LANCZOS))


def main():
    L = N.Ledger()
    L.stage = "A"
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]
    ids = sorted(c for c, v in man.items() if v["subj_area"] >= 0.005 and v["bg_area"] >= 0.02)
    audit = dict(render={}, camedit={})
    for cid in ids:
        d = E.D / "scenes" / cid
        R = Mx.load_regions(d / "regions.npz")
        al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
        y = np.asarray(Image.open(d / "final.png").convert("RGB"))
        b = T.target_of(np.ascontiguousarray(y), al).permute(1, 2, 0).cpu().numpy()
        r = Mx.blur40.TileStack(y.astype(np.float64), R["tiles"]).measure(b.astype(np.float64))["r"] \
            if len(R["tiles"]) >= 2 else float("nan")
        keep = bool(np.isfinite(r) and 1 <= r <= 6)
        audit["render"][cid] = dict(r=float(r), keep=keep, prompt=man[cid]["prompt"])
        if keep:
            save("render", cid, y, b)
    sel = json.loads((K.OUT / "camedit_ids.json").read_text())
    for p in sel:
        cid = p["id"]
        save("camedit", cid, square512(RAW / f"{cid}_s.png"), square512(RAW / f"{cid}_b.png"))
        audit["camedit"][cid] = dict(r_round48=p["r"], near_ratio=p.get("near_ratio"), focal=p.get("focal"), keep=True)
    kr = sorted(c for c, v in audit["render"].items() if v["keep"])
    kc = sorted(c for c, v in audit["camedit"].items() if v["keep"])
    n = min(len(kr), len(kc))
    if n < 50 or len(kr) != len(kc):
        for cond, keep in (("render", kr), ("camedit", kc)):
            for cid in keep[n:]:
                for f in ("sharp", "blur"):
                    (PO / cond / f / f"{cid}.png").unlink()
                audit[cond][cid]["keep"] = False
                audit[cond][cid]["cut_to_equal_count"] = True
    rr = [v["r"] for v in audit["render"].values() if v["keep"]]
    rc = [v["r_round48"] for v in audit["camedit"].values() if v["keep"]]
    audit["summary"] = dict(n_per_condition=n, render_candidates=len(ids), render_kept=len(kr),
                            render_r_median=float(np.median(rr)), render_r_p10_p90=list(np.percentile(rr, [10, 90])),
                            camedit_r_median=float(np.median(rc)), camedit_r_p10_p90=list(np.percentile(rc, [10, 90])),
                            camedit_near_ratio_median=float(np.median([v["near_ratio"] for v in audit["camedit"].values()
                                                                       if v["keep"] and v["near_ratio"] is not None])))
    (PO / "audit.json").write_text(json.dumps(audit, indent=1, default=float))
    L.tick()
    K.log("pairs54", f"audit {json.dumps(audit['summary'], default=float)}")


if __name__ == "__main__":
    main()
