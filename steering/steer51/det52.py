"""G2 smoke-failure diagnostic (not part of any result): is guided sampling run-to-run deterministic?
On train scene t01a: target51.sample(g3) twice; anchor52.sample(lam 0, g3) once; then target51.sample(g3) twice with
torch deterministic algorithms on. Reports mean / max |delta| and the fraction of pixels differing. Ledger stage G2.
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/steer51/det52.py
"""
import json
import os
import sys
from pathlib import Path

os.environ["UPDATE"] = "tfg"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor52 as G  # noqa: E402
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402

T, E, N = G.T, G.E, G.N


def diff(a, b):
    d = np.abs(a.astype(float) - b.astype(float))
    return dict(mean=float(d.mean()), max=float(d.max()), frac=float((d > 0).mean()))


def main():
    L = N.Ledger()
    L.stage = "G2"
    rn = N.RN.Ctx()
    sd = rn.sd
    A = E.Asc(sd, rn.M)
    m = json.loads((E.D / "manifest.json").read_text())["scenes"]["t01a"]
    R = N.Mx.load_regions(E.D / "scenes" / "t01a" / "regions.npz")
    al = torch.from_numpy(N.Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
    y = np.asarray(Image.open(E.D / "scenes" / "t01a" / "final.png").convert("RGB"))
    tgt01 = (T.target_of(np.ascontiguousarray(y), al) / 255)[None]
    run = lambda: T.sample(sd, A, m["prompt"], m["seed"], tgt01, G.ETA)[0]
    a, b = run(), run()
    c = G.sample(sd, A, m["prompt"], m["seed"], tgt01, G.ETA)[0]
    out = dict(t51_twice=diff(a, b), anchor_lam0_vs_t51=diff(c, a))
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.use_deterministic_algorithms(True, warn_only=True)
    d1, d2 = run(), run()
    out.update(det_twice=diff(d1, d2), det_vs_default=diff(d1, a))
    (E.D / "anchor" / "det.json").write_text(json.dumps(out, indent=1))
    L.tick()
    G.log(f"det {json.dumps(out)}")


if __name__ == "__main__":
    main()
