"""Night 50 staging helper (CPU pod with the course workspace): shrink outputs/pareto48/narfm/acts.pt (1.4 GB) to what
E1 and E3 read, so the A30 pod's home quota (~10 GB) can hold the inputs.

Kept: y, splits, sids, lat (the latents for the shuffled-label NA filters), and for each stored layer:
  std  = H[train].float().std(0) + 1e-8            (exactly as night50.e1)
  d    = the direction from pareto48L/narfm/directions.pt (stored so E1 can verify it is the same tensor)
  proj_d, proj_draw = H.float() @ unit(d), H.float() @ unit(std * d)   for every row
E1's AUC / paired accuracy are computed from these projections with the same functions as before.

usage: python slim50.py <pareto48 dir> <pareto48L dir> <out file>
"""
import sys

import numpy as np
import torch


def unit(v):
    return v / v.norm()


def main(p48, p48l, out):
    acts = torch.load(f"{p48}/narfm/acts.pt", map_location="cpu")
    dirs = {k: v.float() for k, v in torch.load(f"{p48l}/narfm/directions.pt", map_location="cpu").items()}
    sp = np.array(acts["splits"])
    tr = np.flatnonzero(sp == "train")
    res = dict(y=acts["y"], splits=acts["splits"], sids=acts["sids"], lat=acts["lat"], layers={})
    for l, d in dirs.items():
        H = acts[f"H_{l}"]
        d = d.flatten()
        std = H[tr].float().std(0) + 1e-8
        d_raw = unit(std * d)
        X = H.float()
        res["layers"][l] = dict(std=std, d=d, hook_dim=int(H.shape[1]),
                                proj_d=(X @ unit(d)), proj_draw=(X @ d_raw))
        print(l, "dim", d.numel(), "hook_dim", H.shape[1], "cos(d,d_raw)", float(torch.dot(unit(d), d_raw)), flush=True)
        del H, X
    torch.save(res, out)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
