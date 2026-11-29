"""Study 3 E3: train the reference-conditioned added-defocus predictor (configurations C1-C3; README E3).
Resumable (latest checkpoint per configuration); one ledger (outputs/steer51/d/ledger.json, stage Dtrain, cap 1.5 GPU-h;
each configuration capped at 0.45 GPU-h of its own training time). Train split, 63 eligible scenes only.

usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/steer51/train51.py
"""
import json
import random
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "steer50"))
sys.path.insert(0, str(HERE))
import night50 as N   # noqa: E402  (ledger, paths)
import numpy as np    # noqa: E402
import torch          # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
import ops51 as O     # noqa: E402

C, Mx = N.C, N.Mx
D = N.P48L.parent / "steer51" / "d"
N.OUT = D
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(Ddata=2.0, Dtrain=1.5), 3.5, 0.0
TOUT = D / "train"
SOURCES = ["final", "u10", "u20", "u30", "u37", "u40", "u43", "u49", "g37", "g43", "g49"]
CONFIGS = {"C1": dict(diff=False, p_nuis=0.3), "C2": dict(diff=True, p_nuis=0.3), "C3": dict(diff=True, p_nuis=0.5)}
CFG_CAP_H, BATCH, LR, CKPT_EVERY = 0.45, 16, 1e-3, 500
DEV = "cuda"


def log(msg):
    C.log(f"[train51] {msg}")


def eligible_train():
    man = json.loads((D / "manifest.json").read_text())["scenes"]
    return sorted(c for c, v in man.items() if v["subj_area"] >= 0.005 and v["bg_area"] >= 0.02)


class Data:
    def __init__(self, ids):
        self.ids = ids
        self.img, self.alpha = [], []
        for c in ids:
            d = D / "scenes" / c
            self.img.append(torch.stack([torch.from_numpy(np.asarray(Image.open(d / f"{s}.png").convert("RGB"))).permute(2, 0, 1)
                                         for s in SOURCES]).to(DEV))                    # (11,3,512,512) uint8
            R = Mx.load_regions(d / "regions.npz")
            self.alpha.append(torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(DEV))
        log(f"loaded {len(ids)} scenes x {len(SOURCES)} sources")

    def sample(self, rng, p_nuis):
        i = rng.randrange(len(self.ids))
        y = self.img[i][rng.randrange(len(SOURCES))].float()
        al = self.alpha[i]
        bgm = al < 0.5
        r = 0.0 if rng.random() < 0.2 else (rng.uniform(0.25, 2) if rng.random() < 0.5 else rng.uniform(2, 6))
        rs = rng.uniform(0.5, 4) if rng.random() < 0.2 else 0.0

        def defocus(x):
            b = O.disk_sub(x, r) if r > 0 else x
            s = O.disk_sub(x, rs) if rs > 0 else x
            return al * s + (1 - al) * b

        ops = []
        if rng.random() < p_nuis:
            c, reg = rng.uniform(0.5, 1.3), rng.random() < 0.5
            ops.append(lambda x, c=c, reg=reg: (al * x + (1 - al) * O.contrast(x, c, bgm)) if reg else O.contrast(x, c))
        if rng.random() < p_nuis:
            k = rng.choice([3, 5])
            ops.append(lambda x, k=k: O.median(x, k))
        if rng.random() < p_nuis:
            a = rng.uniform(0.3, 1.0)
            ops.append(lambda x, a=a: O.unsharp(x, a))
        if rng.random() < p_nuis:
            b = rng.uniform(-20, 20)
            ops.append(lambda x, b=b: O.brightness(x, b))
        rng.shuffle(ops)
        ops.insert(rng.randrange(len(ops) + 1), defocus)
        x = y
        for op in ops:
            x = O.q8(op(x))
        lab = (1 - al) * r + al * rs
        w = ((al <= 0.05) | (al >= 0.95)).float()
        w64 = F.avg_pool2d(w[None, None], 8)[0, 0]
        lab64 = F.avg_pool2d((lab * w)[None, None], 8)[0, 0] / w64.clamp(min=1e-6)
        return y / 255, x / 255, lab64, w64


def train_cfg(name, cfg, data, L):
    od = TOUT / name
    od.mkdir(parents=True, exist_ok=True)
    if (od / "final.pt").exists():
        log(f"{name}: final.pt exists, skipping")
        return
    torch.manual_seed(0)
    net = O.RefNet(diff=cfg["diff"]).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    state = dict(it=0, train_h=0.0, losses=[])
    ck = sorted(od.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if ck:
        s = torch.load(ck[-1], map_location=DEV)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); state = s["state"]
        log(f"{name}: resumed at it {state['it']} ({state['train_h']:.2f} h)")
    rng = random.Random(1000 + state["it"])
    est_total = None
    t_last = time.time()
    while state["train_h"] < CFG_CAP_H and L.left("Dtrain") > 0:
        frac = min(state["train_h"] / CFG_CAP_H, 1.0)
        for g in opt.param_groups:
            g["lr"] = LR * 0.5 * (1 + np.cos(np.pi * frac))
        ys, xs, ls, ws = zip(*[data.sample(rng, cfg["p_nuis"]) for _ in range(BATCH)])
        ref, cand, lab, w = torch.stack(ys), torch.stack(xs), torch.stack(ls), torch.stack(ws)
        pred = net(ref, cand)
        loss = (F.huber_loss(pred, lab, reduction="none", delta=0.5) * w).sum() / w.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        state["it"] += 1
        now = time.time()
        state["train_h"] += (now - t_last) / 3600
        t_last = now
        if state["it"] % 50 == 0:
            state["losses"].append((state["it"], float(loss)))
        if state["it"] % CKPT_EVERY == 0:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), state=state, cfg=cfg), od / f"ckpt_{state['it']}.pt")
            L.tick()
            log(f"{name}: it {state['it']} loss {np.mean([l for _, l in state['losses'][-10:]]):.4f} "
                f"({state['train_h']:.2f} h of {CFG_CAP_H})")
    torch.save(dict(net=net.state_dict(), state=state, cfg=cfg), od / "final.pt")
    (od / "log.json").write_text(json.dumps(state, indent=1))
    L.tick()
    log(f"{name}: final at it {state['it']} ({state['train_h']:.2f} h)")


def smoke():
    """Operator and speed checks before training (not counted as a configuration)."""
    ids = eligible_train()
    data = Data(ids[:4])
    y = data.img[0][0].float()
    ch = {r: float((O.disk_sub(y, r) - y).abs().mean()) for r in (0.01, 0.1, 0.25, 0.5, 0.75, 1, 2, 3)}
    res = dict(sub_change_by_r={str(k): v for k, v in ch.items()},
               sub_monotone=bool(all(np.diff(list(ch.values())) > 0)),
               sub_r0p01_near_identity=bool(ch[0.01] < 0.05 * ch[1]),
               disk_eval_r0p5_identity=float((O.disk_eval(y, 0.5) - y).abs().mean()),
               sub_vs_eval_r3=float((O.disk_sub(y, 3.0) - O.disk_eval(y, 3.0)).abs().mean()),
               eval_change_r3=float((O.disk_eval(y, 3.0) - y).abs().mean()),
               sub_r0_identity=float((O.disk_sub(y, 0.0) - y).abs().mean()))
    rng = random.Random(0)
    t0 = time.time()
    for _ in range(BATCH):
        a, b, lab, w = data.sample(rng, 0.3)
    torch.cuda.synchronize()
    res["s_per_batch_sampling"] = time.time() - t0
    res["label_range"] = [float(lab.min()), float(lab.max())]
    res["weight_mean"] = float(w.mean())
    net = O.RefNet(diff=True).to(DEV)
    t0 = time.time()
    out = net(torch.stack([a] * BATCH), torch.stack([b] * BATCH))
    out.sum().backward()
    torch.cuda.synchronize()
    res["s_per_batch_model"] = time.time() - t0
    res["out_shape"] = list(out.shape)
    (TOUT).mkdir(parents=True, exist_ok=True)
    (TOUT / "smoke.json").write_text(json.dumps(res, indent=1))
    log(f"smoke: {json.dumps(res)}")
    ok = res["sub_monotone"] and res["sub_r0p01_near_identity"] and res["sub_r0_identity"] == 0 \
        and res["sub_vs_eval_r3"] < 0.25 * res["eval_change_r3"] and res["out_shape"] == [BATCH, 64, 64]
    if not ok:
        raise SystemExit("smoke check failed")


def main():
    smoke()
    L = N.Ledger()
    L.stage = "Dtrain"
    ids = eligible_train()
    assert len(ids) == 63, len(ids)
    (TOUT).mkdir(parents=True, exist_ok=True)
    (TOUT / "scenes.json").write_text(json.dumps(ids))
    data = Data(ids)
    for name, cfg in CONFIGS.items():
        train_cfg(name, cfg, data, L)
    L.tick()
    (TOUT / "DONE").write_text(f"{L.d['stage_h'].get('Dtrain', 0):.2f} GPU-h\n")
    log("training done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
