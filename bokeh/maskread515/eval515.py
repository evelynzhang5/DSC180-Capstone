"""Study 15 Q3 (README): runs only after the development gate passes.
usage: OUT515=<out> python eval515.py masks       test-set mask predictions and metrics (all arms vs AM-2k reference)
       OUT515=<out> python eval515.py syninputs   copy synthetic opaque-object inputs into <D>/syn/input (for prepare_data/features)
       OUT515=<out> python eval515.py jobs        BD-monotone job list for the downstream test scenes (deployed pipeline:
                                                  DA-V2 Base depth, BiRefNet focus, round 45 controller); identical for all arms
       OUT515=<out> python eval515.py downstream  restoration arms R0-R4 scored against reference regions; decisions
"""
import os
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "general513"))
import common515 as C  # noqa: E402

G = None


def gate():
    global G
    G = C.jload(f"{C.OUT}/Q2/gate.json")
    return G


def readout(name):
    m = C.models()[name]().cuda().eval()
    m.load_state_dict(torch.load(f"{C.OUT}/Q2/{name}.pt"))
    return m


def predict(model, s, sid, shape):
    f = {k: torch.from_numpy(np.load(f"{C.OUT}/feat/{s}/{sid}_{k}.npy")).cuda().float()[None] for k in C.LOCS}
    x = torch.from_numpy(np.asarray(Image.open(f"{C.D}/{s}/input/{sid}.png").convert("RGB")).copy()).permute(2, 0, 1).cuda().float()[None] / 255.0
    with torch.no_grad():
        p = torch.sigmoid(F.interpolate(model(f, x), size=shape, mode="bilinear", align_corners=False))
    return p[0, 0].cpu().numpy()


def arm_masks(s, sid, shape, models):
    g = G["arms"]
    out = {"BRN": np.asarray(Image.open(f"{C.D}/{s}/mask/{sid}.png").convert("L").resize(shape[::-1])) / 255.0 >= g["BRN"]["threshold"]}
    for name in ("RGB", G["gate"]["D_star"]):
        out[name] = predict(models[name], s, sid, shape) >= g[name]["threshold"]
    return out


def masks():
    gate()
    man = C.jload(f"{C.D}/manifests515.json")["sets"]["test"]["ids"]
    D = G["gate"]["D_star"]
    models = {n: readout(n) for n in ("RGB", D)}
    rows = []
    for q in man:
        ref = C.load_ref("test", q["id"])
        for a, m in arm_masks("test", q["id"], ref.shape, models).items():
            rows.append(dict(id=q["id"], arm=a, **C.metrics(m, ref)))
    summ = {a: {k: float(np.nanmean([r[k] for r in rows if r["arm"] == a])) for k in ("iou", "bf", "fn", "fp", "thin_recall")}
            for a in ("BRN", "RGB", D)}
    C.jdump(dict(summary=summ, rows=rows), f"{C.OUT}/Q3/test_masks.json")
    print("test masks", summ, flush=True)


def syninputs():
    X12 = os.environ["X12"]
    os.makedirs(f"{C.D}/syn/input", exist_ok=True)
    os.makedirs(f"{C.D}/syn/ref", exist_ok=True)
    for s in ["d0", "d1", "d2", "d3"] + [f"t{k:02d}" for k in range(1, 13)]:
        shutil.copy(f"{X12}/data/input/{s}_P.png", f"{C.D}/syn/input/sy{s}.png")
        z = np.load(f"{X12}/data/layers/{s}.npz")
        Image.fromarray(((z["pane"][32:-32, 32:-32] > 0.5) * 255).astype(np.uint8)).save(f"{C.D}/syn/ref/sy{s}.png")


def jobs():
    os.environ["OUT513"] = os.environ.get("G13", "")
    import jobs513 as J13
    ds = C.jload(f"{C.D}/downstream515.json")
    reg = C.jload(f"{C.D}/test/regions40.json")              # BiRefNet-based regions (deployed controller's gap)
    sys.path.insert(0, os.path.join(HERE, "..", "general513"))
    import prep513  # noqa: F401  (for the prepared-map rule)
    J = []
    os.makedirs(f"{C.D}/test/maps", exist_ok=True)
    for sid in ds["ids"]:
        d = J13.prepared(f"{C.D}/test/depth/{sid}_pred.npy")
        m = np.array(Image.open(f"{C.D}/test/mask/{sid}.png").resize((d.shape[1], d.shape[0]), resample=Image.LANCZOS).convert("L")) / 255.0
        f = float(np.median(d[m > 0.5]))
        np.save(f"{C.D}/test/maps/{sid}_base.npy", (1 - d).astype(np.float32))
        rg = reg if reg.get(sid, {}).get("tiles") else {sid: dict(size=ds["regions"][sid]["size"], tiles=ds["regions"][sid]["tiles"])}
        g = J13.gap(sid, rg, f"{C.D}/test/depth/{sid}_pred.npy", f"{C.D}/test/mask/{sid}.png")
        km = J13.kmono(g)
        for r in ([4.0] if C.SMOKE else [4.0, 8.0, 12.0]):
            J.append(dict(tag=f"bd/{sid}_r{r:g}", input=f"{C.D}/test/input/{sid}.png", map=f"{C.D}/test/maps/{sid}_base.npy",
                          focus=1 - f, K=float(km[f"{r:g}"][0]), seed=0, scene=sid, r=r, gap=g,
                          gap_tiles="birefnet_regions" if rg is reg else "reference_regions_fallback"))
    C.jdump(J, f"{C.OUT}/Q3/bd_jobs.json")
    print(len(J), "BD-monotone jobs", flush=True)


def downstream():
    gate()
    sys.path.insert(0, os.path.join(HERE, "..", "preserve514"))
    import common514 as P14
    C13 = P14.C13
    D = G["gate"]["D_star"]
    models = {n: readout(n) for n in ("RGB", D)}
    ds = C.jload(f"{C.D}/downstream515.json")
    X12, OUT514 = os.environ["X12"], os.environ["OUT514"]
    rows = []
    cases = [("real", sid) for sid in ds["ids"]] + [("syn", s) for s in (["d0"] if C.SMOKE else ["d0", "d1", "d2", "d3"] + [f"t{k:02d}" for k in range(1, 13)])]
    for kind, s in cases:
        if kind == "real":
            x = C13.img(f"{C.D}/test/input/{s}.png")
            ref = C.load_ref("test", s)
            tiles = ds["regions"][s]["tiles"]
            bd = lambda r: C13.img(f"{C.OUT}/render/bd/{s}_r{r:g}.png")  # noqa: E731
            sset, sid = "test", s
        else:
            x = C13.img(f"{X12}/data/input/{s}_P.png")
            ref = C.load_ref("syn", f"sy{s}")
            dout = distance_transform_edt(~ref)
            z = np.load(f"{X12}/data/layers/{s}.npz")
            db = distance_transform_edt(~(z["mid_a"][32:-32, 32:-32] > 0.01))
            tiles = [dict(y=y, x=xx) for y in range(32, ref.shape[0] - 96 + 1, 64) for xx in range(32, ref.shape[1] - 96 + 1, 64)
                     if db[y:y + 64, xx:xx + 64].min() >= 40 and dout[y:y + 64, xx:xx + 64].min() >= 40]
            bd = (lambda r: C13.img(f"{X12}/render/{s}/PBD_r{r:g}_s0.png")) if s.startswith("t") else \
                 (lambda r: C13.img(f"{OUT514}/render/syn/{s}/PBD_r{r:g}.png"))
            sset, sid = "syn", f"sy{s}"
        din = distance_transform_edt(ref)
        far_bg = distance_transform_edt(~ref) > 3
        inner = din >= 3
        st = C13.blur40.TileStack(x, tiles) if len(tiles) >= 2 else None
        am = arm_masks(sset, sid, ref.shape, models)
        am["REF"] = ref
        for r in ([4.0] if C.SMOKE else [4.0, 8.0, 12.0]):
            b = bd(r)
            for arm, m in [("R0", None)] + [(f"R{k}", am[a]) for k, a in ((1, "BRN"), (2, "RGB"), (3, D), (4, "REF"))]:
                if m is None:
                    y, W = b, np.zeros(ref.shape)
                else:
                    W = gaussian_filter(m.astype(float), 2.0)
                    xl, bl = C13.lin(x), C13.lin(b)
                    y = np.clip(np.round(C13.srgb255(W[..., None] * xl + (1 - W[..., None]) * bl)), 0, 255)
                rh = st.measure(y)["r"] if st else float("nan")
                p = C13.M40.preservation(x, y, ref)
                q = dict(kind=kind, scene=s, r=r, arm=arm, r_hat=rh, on_target=C13.on_target(rh, r), hf=p["hf_ratio"],
                         preserved=C13.preserved(p, P14.TH13), copied_bg=float((W[far_bg] > 0.5).mean()),
                         missed=float((W[inner] < 0.5).mean()))
                q["joint"] = bool(q["on_target"] and q["preserved"])
                if kind == "syn":
                    R = np.load(f"{X12}/ref/{s}_P_r{int(r)}.npy").astype(np.float64)
                    e = np.abs(C13.lin(y) - R).mean(-1) * 255
                    band = (din > 0) & (din <= 16) | ((distance_transform_edt(~ref) > 0) & (distance_transform_edt(~ref) <= 16))
                    q["band_err"] = float(e[band].mean())
                rows.append(q)
        print("downstream", kind, s, flush=True)

    def sm(a, key, kind="real"):
        ss = sorted({q["scene"] for q in rows if q["kind"] == kind})
        return [float(np.mean([q[key] for q in rows if q["arm"] == a and q["scene"] == x])) for x in ss]

    boot = C13.boot
    use = boot([a - b for a, b in zip(sm("R3", "joint"), sm("R2", "joint"))])
    jr = float(np.mean(sm("R3", "joint")) - np.mean(sm("R1", "joint")))
    cb = boot([a - b for a, b in zip(sm("R3", "copied_bg"), sm("R1", "copied_bg"))])
    ms = boot([a - b for a, b in zip(sm("R3", "missed"), sm("R1", "missed"))])
    dec = dict(D_star=D, editing_usefulness_vs_RGB=use, useful=bool(use["est"] >= 0.10 and use["lo"] > 0),
               joint_R3_minus_R1=jr, copied_bg_R3_minus_R1=cb, missed_R3_minus_R1=ms,
               practical=bool(jr >= -0.05 and (cb["hi"] < 0 or ms["hi"] < 0)))
    summ = {k: {a: dict(joint=float(np.mean(sm(a, "joint", k))), on_target=float(np.mean(sm(a, "on_target", k))),
                        preserved=float(np.mean(sm(a, "preserved", k))), copied_bg=float(np.mean(sm(a, "copied_bg", k))),
                        missed=float(np.mean(sm(a, "missed", k))),
                        **({"band_err": float(np.median([q["band_err"] for q in rows if q["arm"] == a and q["kind"] == "syn"]))} if k == "syn" else {}))
                for a in ("R0", "R1", "R2", "R3", "R4")} for k in ("real", "syn")}
    C.jdump(dict(decision=dec, summary=summ, rows=rows), f"{C.OUT}/Q3/downstream.json")
    print("decision", dec, flush=True)
    print("summary", summ, flush=True)


if __name__ == "__main__":
    {"masks": masks, "syninputs": syninputs, "jobs": jobs, "downstream": downstream}[sys.argv[1]]()
