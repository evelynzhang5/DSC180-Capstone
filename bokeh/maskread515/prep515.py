"""Study 15 Queue 0/1 preparation (README: Manifests).
usage: python prep515.py data        download DIS5K (TR, VD) and AM-2k, apply the frozen manifest rule, write
                                      <D>/<set>/{input,ref}/<id>.png and manifests515.json
       (then BokehDiff prepare_data.py --root <D>/<set>: Depth Anything V2 Base + BiRefNet -> depth/, mask/)
       python prep515.py downstream  first 60 test images with >= 4 behind tiles (regions40 rules, reference mask)
       python prep515.py validate    mask-metric validation on development reference masks (CPU)
"""
import glob
import io
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, shift as ndshift

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common515 as C  # noqa: E402


def index(repo, pattern):
    """[(file, row-in-file)] for every row, from parquet metadata only (no image bytes loaded)."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    p = snapshot_download(repo, repo_type="dataset", allow_patterns=[pattern])
    idx = []
    for f in sorted(glob.glob(f"{p}/{pattern}")):
        idx += [(f, i) for i in range(pq.ParquetFile(f).metadata.num_rows)]
    return idx


def fetch(pairs):
    """load only the requested rows, one file at a time."""
    import pyarrow.parquet as pq
    out, byfile = {}, {}
    for k, (f, i) in pairs:
        byfile.setdefault(f, []).append((k, i))
    for f, lst in byfile.items():
        t = pq.read_table(f)
        for k, i in lst:
            out[k] = t.slice(i, 1).to_pylist()[0]
        del t
    return out


def data():
    spec = {"train": ("nobg/DIS5K", "data/DIS_TR-*.parquet", "image", "label", "image_name"),
            "dev": ("nobg/DIS5K", "data/DIS_VD-*.parquet", "image", "label", "image_name"),
            "test": ("nobg/am2k-rgba", "data/train-*.parquet", "image", "mask", "id")}
    man = dict(rule="README Manifests: default_rng(515) permutation of row index; first N non-ambiguous", sets={})
    for s, (repo, pat, ik, mk, nk) in spec.items():
        idx = index(repo, pat)
        n = C.SETS[s] if not C.SMOKE else 4
        order = np.random.default_rng(515).permutation(len(idx))
        R = fetch([(int(j), idx[int(j)]) for j in order[:int(n * 1.6) + 10]])
        os.makedirs(f"{C.D}/{s}/input", exist_ok=True)
        os.makedirs(f"{C.D}/{s}/ref", exist_ok=True)
        keep, amb = [], []
        for j in order:
            if int(j) not in R:
                R.update(fetch([(int(j), idx[int(j)])]))
            r = R[int(j)]
            img = Image.open(io.BytesIO(r[ik]["bytes"]))
            msk = Image.open(io.BytesIO(r[mk]["bytes"]))
            if msk.mode in ("RGBA", "LA"):
                msk = msk.getchannel("A")
            x, m = C.prep_pair(img, msk)
            ref = np.asarray(m) >= 128
            sid = f"{s[:2]}{int(j):04d}"
            if C.ambiguous(ref):
                amb.append(dict(id=sid, source=str(r[nk]), frac=float(ref.mean())))
                continue
            x.save(f"{C.D}/{s}/input/{sid}.png")
            Image.fromarray((ref * 255).astype(np.uint8)).save(f"{C.D}/{s}/ref/{sid}.png")
            if s == "test":
                m.save(f"{C.D}/{s}/ref/{sid}_alpha.png")
            keep.append(dict(id=sid, source=str(r[nk]), row=int(j)))
            if len(keep) == n:
                break
        man["sets"][s] = dict(source=f"{repo}:{pat}", n_rows=len(idx), ids=keep, ambiguous_skipped=amb)
        print(s, len(keep), "kept;", len(amb), "ambiguous skipped", flush=True)
    srcs = [(s, q["source"]) for s, v in man["sets"].items() for q in v["ids"]]
    assert len({q["id"] for v in man["sets"].values() for q in v["ids"]}) == len(srcs), "id collision"
    dis = {q["source"] for s in ("train", "dev") for q in man["sets"][s]["ids"]}
    assert len(dis) == sum(len(man["sets"][s]["ids"]) for s in ("train", "dev")), "DIS train/dev overlap"
    C.jdump(man, f"{C.D}/manifests515.json")


def downstream():
    """first 60 test images (manifest order) with >= 4 behind tiles: regions40 rules with the reference mask."""
    man = C.jload(f"{C.D}/manifests515.json")
    TILE, STRIDE, GAP, TEX, MARGIN = 64, 32, 0.15, 4.0, 24
    out, info = [], {}
    for q in man["sets"]["test"]["ids"]:
        sid = q["id"]
        x = np.asarray(Image.open(f"{C.D}/test/input/{sid}.png").convert("RGB")).astype(float)
        H, W = x.shape[:2]
        ref = C.load_ref("test", sid)
        disp = np.load(f"{C.D}/test/depth/{sid}_pred.npy").astype(np.float64)
        disp = np.asarray(Image.fromarray(disp.astype(np.float32)).resize((W, H), resample=Image.BILINEAR)).astype(np.float64)
        f = float(np.median(disp[ref]))
        dout = distance_transform_edt(~ref)
        lum = x @ np.array([0.2126, 0.7152, 0.0722])
        gy, gx = np.gradient(lum)
        grad = np.hypot(gx, gy)
        cands = []
        for y in range(0, H - TILE + 1, STRIDE):
            for xx in range(0, W - TILE + 1, STRIDE):
                if dout[y:y + TILE, xx:xx + TILE].min() < MARGIN:
                    continue
                g = float(np.percentile(np.abs(disp[y:y + TILE, xx:xx + TILE] - f), 10))
                t = float(grad[y:y + TILE, xx:xx + TILE].mean())
                if g >= GAP and t >= TEX and np.median(disp[y:y + TILE, xx:xx + TILE]) > f:
                    cands.append((t, y, xx))
        cands.sort(reverse=True)
        pick = []
        for t, y, xx in cands:
            if len(pick) < 8 and all(abs(y - a) >= TILE or abs(xx - b) >= TILE for a, b in pick):
                pick.append((y, xx))
        info[sid] = dict(n_behind=len(pick), tiles=[dict(y=a, x=b) for a, b in pick], focus_disp_ref=f, size=[H, W])
        if len(pick) >= 4 and len(out) < (2 if C.SMOKE else 60):
            out.append(sid)
    C.jdump(dict(rule="first 60 test ids with >= 4 behind tiles (regions40 rules, reference mask, DA-V2 Base)", ids=out,
                 regions=info), f"{C.D}/downstream515.json")
    print("downstream", len(out), "of", len(man["sets"]["test"]["ids"]), flush=True)


def validate():
    man = C.jload(f"{C.D}/manifests515.json")
    disk = lambda r: np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r  # noqa: E731
    res = []
    for q in man["sets"]["dev"]["ids"]:
        ref = C.load_ref("dev", q["id"])
        row = {"id": q["id"], "identity": C.metrics(ref, ref)}
        for k in (2, 4, 8):
            row[f"ero{k}"] = C.metrics(binary_erosion(ref, structure=disk(k)), ref)
            row[f"dil{k}"] = C.metrics(binary_dilation(ref, structure=disk(k)), ref)
        row["nothin"] = C.metrics(ref & ~C.thin_part(ref), ref)
        row["shift3"] = C.metrics(ndshift(ref.astype(float), (3, 3), order=0) > 0.5, ref)
        res.append(row)
    ok = {}
    ok["identity"] = np.mean([r["identity"]["iou"] == 1 and r["identity"]["bf"] == 1 and
                              (np.isnan(r["identity"]["thin_recall"]) or r["identity"]["thin_recall"] == 1) for r in res])
    ok["iou_monotone"] = np.mean([r["ero2"]["iou"] >= r["ero4"]["iou"] >= r["ero8"]["iou"] and
                                  r["dil2"]["iou"] >= r["dil4"]["iou"] >= r["dil8"]["iou"] for r in res])
    ok["fn_up_on_erosion"] = np.mean([r["ero4"]["fn"] > r["identity"]["fn"] for r in res])
    ok["fp_up_on_dilation"] = np.mean([r["dil4"]["fp"] > r["identity"]["fp"] for r in res])
    th = [r for r in res if not np.isnan(r["identity"]["thin_recall"])]
    ok["thin_removal"] = np.mean([r["nothin"]["thin_recall"] <= 0.1 and r["nothin"]["iou"] >= 0.9 for r in th]) if th else float("nan")
    ok["shift_lowers_bf"] = np.mean([r["shift3"]["bf"] < 1 for r in res])
    valid = {k: bool(v >= 0.95) for k, v in ok.items() if not np.isnan(v)}
    C.jdump(dict(rates={k: float(v) for k, v in ok.items()}, valid=valid, n=len(res), n_thin=len(th), rows=res),
            f"{C.OUT}/Q1/metric_validation.json")
    print("metric validation", {k: round(float(v), 3) for k, v in ok.items()}, valid, flush=True)


if __name__ == "__main__":
    {"data": data, "downstream": downstream, "validate": validate}[sys.argv[1]]()
