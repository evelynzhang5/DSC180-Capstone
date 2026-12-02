"""Study 15 Q2 (GPU): train LIN / DEC / RGB readouts on cached features (train), select checkpoint and threshold on
development, score BiRefNet's development threshold, and apply the frozen development gate (README Q2).
usage: OUT515=<out> python train515.py   -> <OUT>/Q2/{LIN,DEC,RGB}.pt, <OUT>/Q2/gate.json
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common515 as C  # noqa: E402

dev = "cuda"
man = C.jload(f"{C.D}/manifests515.json")["sets"]
GRID = np.round(np.arange(0.20, 0.801, 0.05), 2)


def load(s, sid):
    f = {k: torch.from_numpy(np.load(f"{C.OUT}/feat/{s}/{sid}_{k}.npy")) for k in C.LOCS}
    x = torch.from_numpy(np.asarray(Image.open(f"{C.D}/{s}/input/{sid}.png").convert("RGB")).copy()).permute(2, 0, 1).half()
    y = torch.from_numpy(C.load_ref(s, sid).astype(np.float32))
    return f, x, y


def batchify(item, flip):
    f, x, y = item
    f = {k: v.to(dev).float()[None] for k, v in f.items()}
    x = (x.to(dev).float()[None] / 255.0)
    y = y.to(dev)[None, None]
    if flip:
        f = {k: v.flip(-1) for k, v in f.items()}
        x, y = x.flip(-1), y.flip(-1)
    return f, x, y


def predict(model, item):
    f, x, y = batchify(item, False)
    with torch.no_grad():
        lg = model(f, x)
        p = torch.sigmoid(F.interpolate(lg, size=y.shape[-2:], mode="bilinear", align_corners=False))
    return p[0, 0].cpu().numpy()


def iou(p, ref, t):
    m = p >= t
    u = (m | ref).sum()
    return (m & ref).sum() / u if u else 1.0


def boot_se(v, n=10000):
    v = np.asarray(v, float)
    rng = np.random.default_rng(0)
    b = [np.mean(rng.choice(v, len(v))) for _ in range(n)]
    return float(np.std(b))


if __name__ == "__main__":
    os.makedirs(f"{C.OUT}/Q2", exist_ok=True)
    tr_ids = [q["id"] for q in man["train"]["ids"]]
    dv_ids = [q["id"] for q in man["dev"]["ids"]]
    t0 = time.time()
    TR = [load("train", s) for s in tr_ids]
    DV = [load("dev", s) for s in dv_ids]
    refs = [C.load_ref("dev", s) for s in dv_ids]
    print("loaded", len(TR), len(DV), f"{time.time() - t0:.0f}s", flush=True)
    M = C.models()
    res = {}
    epochs = 2 if C.SMOKE else 30
    for name in ("LIN", "DEC", "RGB"):
        torch.manual_seed(0)
        model = M[name]().to(dev)
        npar = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        rng = np.random.default_rng(0)
        best, best_ep, hist = -1, -1, []
        torch.cuda.reset_peak_memory_stats()
        ts = time.time()
        for ep in range(epochs):
            model.train()
            order = rng.permutation(len(TR))
            opt.zero_grad()
            for k, i in enumerate(order):
                f, x, y = batchify(TR[i], bool(rng.random() < 0.5))
                lg = F.interpolate(model(f, x), size=y.shape[-2:], mode="bilinear", align_corners=False)
                p = torch.sigmoid(lg)
                dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
                loss = (F.binary_cross_entropy_with_logits(lg, y) + dice) / 8
                loss.backward()
                if (k + 1) % 8 == 0 or k == len(order) - 1:
                    opt.step()
                    opt.zero_grad()
            model.eval()
            P = [predict(model, it) for it in DV]
            d_iou = float(np.mean([iou(p, r, 0.5) for p, r in zip(P, refs)]))
            hist.append(d_iou)
            if d_iou > best:
                best, best_ep = d_iou, ep
                torch.save(model.state_dict(), f"{C.OUT}/Q2/{name}.pt")
            print(name, "epoch", ep, "dev IoU@0.5", round(d_iou, 4), flush=True)
        train_s = time.time() - ts
        model.load_state_dict(torch.load(f"{C.OUT}/Q2/{name}.pt"))
        model.eval()
        P = [predict(model, it) for it in DV]
        thr = float(max(GRID, key=lambda t: np.mean([iou(p, r, t) for p, r in zip(P, refs)])))
        tr = time.time()
        for it in DV[:20]:
            predict(model, it)
        readout_s = (time.time() - tr) / 20
        res[name] = dict(params=int(npar), best_epoch=best_ep, dev_iou_hist=hist, threshold=thr, train_s=train_s,
                         readout_s_per_image=readout_s, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                         per_image=[C.metrics(p >= thr, r) for p, r in zip(P, refs)])
    # BiRefNet (prepare_data's mask, soft 0-255) at its development threshold
    B = [np.asarray(Image.open(f"{C.D}/dev/mask/{s}.png").convert("L").resize(r.shape[::-1])) / 255.0 for s, r in zip(dv_ids, refs)]
    thr = float(max(GRID, key=lambda t: np.mean([iou(p, r, t) for p, r in zip(B, refs)])))
    res["BRN"] = dict(params=0, threshold=thr, per_image=[C.metrics(p >= thr, r) for p, r in zip(B, refs)])
    for k, v in res.items():
        v["mean"] = {m: float(np.nanmean([q[m] for q in v["per_image"]])) for m in v["per_image"][0]}
    # frozen gate
    D = max(("LIN", "DEC"), key=lambda a: res[a]["mean"]["iou"])
    dI = lambda a, b: [p["iou"] - q["iou"] for p, q in zip(res[a]["per_image"], res[b]["per_image"])]  # noqa: E731
    se_r, se_b = boot_se(dI(D, "RGB")), boot_se(dI(D, "BRN"))
    ft = C.jload(f"{C.OUT}/feat_trdev.json")
    feat_s = float(np.median([r["seconds"] for r in ft["rows"]]))
    tim = C.jload(f"{C.OUT}/Q2/brn_timing.json") if os.path.exists(f"{C.OUT}/Q2/brn_timing.json") else {}
    brn_s = tim.get("birefnet_s", float("nan"))
    d_cost = feat_s + res[D]["readout_s_per_image"]
    g = dict(D_star=D, rgb_margin=max(0.03, 2 * se_r), dIoU_vs_RGB=float(np.mean(dI(D, "RGB"))), se_vs_RGB=se_r,
             dIoU_vs_BRN=float(np.mean(dI(D, "BRN"))), se_vs_BRN=se_b, bf_D=res[D]["mean"]["bf"], bf_BRN=res["BRN"]["mean"]["bf"],
             D_end_to_end_s=d_cost, BRN_s=brn_s)
    g["meaningful_vs_RGB"] = bool(g["dIoU_vs_RGB"] >= g["rgb_margin"])
    mv = C.jload(f"{C.OUT}/Q1/metric_validation.json")["valid"]     # README Q1: a metric failing validation is descriptive only
    g["bf_usable"] = bool(mv.get("shift_lowers_bf", False))
    g["plausible_vs_BRN_quality"] = bool(g["dIoU_vs_BRN"] >= -max(0.01, se_b) or (g["bf_usable"] and g["bf_D"] >= g["bf_BRN"]))
    g["plausible_vs_BRN_cost"] = bool(np.isfinite(brn_s) and d_cost < brn_s)
    g["pass"] = bool(g["meaningful_vs_RGB"] and (g["plausible_vs_BRN_quality"] or g["plausible_vs_BRN_cost"]))
    C.jdump(dict(gate=g, arms={k: {kk: vv for kk, vv in v.items() if kk != "per_image"} for k, v in res.items()},
                 per_image={k: v["per_image"] for k, v in res.items()}), f"{C.OUT}/Q2/gate.json")
    print("dev means", {k: {m: round(v["mean"][m], 3) for m in ("iou", "bf", "fn", "fp", "thin_recall")} for k, v in res.items()})
    print("GATE", g, flush=True)
