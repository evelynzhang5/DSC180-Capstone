"""Study 3 E4 follow-up: diagnose the select-split ascent failure (select split ONLY; the test split is not read).

Selection (selection.json) gave ascent success 0.02-0.04 at target 3, almost all 'off_target', while every static check
passed. Before the one-shot gate, separate a measurement bug from predictor exploitation, using eval51's own code:
  (a) known blur: comp(subject, y0, disk_sub(y0, T)) on the VAE round-tripped start y0, measured exactly as an ascent
      output (TileStack r, P of the selected checkpoint);
  (b) the selected checkpoint's ascents at T = 3, per case (r, P, steps, preservation), plus saved images;
  (c) oracle ascent (latent ascent toward the known-blur target) at T = 3, measured the same way.
Writes outputs/steer51/d/eval/diag_select.json and diag_select/*.png. Ledger stage Ddiag, cap 0.2 GPU-h.
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/steer51/diag51.py
"""
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval51 as E    # noqa: E402
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402
import ops51 as O     # noqa: E402

N = E.N
N.CAP, N.CAP_TOTAL = dict(N.CAP, Ddiag=0.2), N.CAP_TOTAL + 0.2
OUT = E.EO / "diag_select"


def main():
    L = N.Ledger()
    L.stage = "Ddiag"
    rn = N.RN.Ctx()
    A = E.Asc(rn.sd, rn.M)
    last = {}
    _m = A.measure

    def measure(y0, out, R, T, p):
        last["out"] = out
        return _m(y0, out, R, T, p)
    A.measure = measure
    sel = json.loads((E.EO / "selection.json").read_text())["selected"]
    pred = E.Pred(E.D / "train" / sel / "final.pt")
    cids, _ = E.scenes("select")
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(selected=sel, scenes=cids, known=[], ascent=[], oracle=[])
    for cid in cids:
        d, R, al, m64 = E.load_scene("select", cid)
        for s in E.STATES50:
            if not (d / f"{s}.png").exists():
                continue
            z0 = A.encode(E.img(d, s))
            y01 = A.dec01(z0).detach()
            y0 = A.u8(y01)
            for T in (1.5, 3.0, 4.5):
                x = O.q8(E.comp(al, y01[0] * 255, O.disk_sub(y01[0] * 255, T)))
                with torch.no_grad():
                    p = float(pred.read(y01, (x / 255)[None], m64))
                m = A.measure(y0, x.permute(1, 2, 0).cpu().numpy(), R, T, p)
                res["known"].append(dict(case=cid, src=s, T=T, P=p, **m))
            with torch.enable_grad():
                c = A.run(pred, z0, m64, R, 3.0)
                out_c = last["out"]
                o = A.run(None, z0, m64, R, 3.0, oracle=True)
                out_o = last["out"]
            res["ascent"].append(dict(case=cid, src=s, **c))
            res["oracle"].append(dict(case=cid, src=s, **o))
            if s == "u40":
                for a, tag in ((y0, "start"), (out_c, "ascent"), (out_o, "oracle")):
                    Image.fromarray(np.asarray(a).astype(np.uint8)).save(OUT / f"{cid}_{s}_{tag}.png")
        L.tick()
        E.log(f"diag {cid} done")
        (E.EO / "diag_select.json").write_text(json.dumps(res, indent=1, default=float))

    def summ(rows):
        r = np.array([x["r"] for x in rows], float)
        return dict(n=len(rows), r_median=float(np.nanmedian(r)), r_q25=float(np.nanpercentile(r, 25)),
                    r_q75=float(np.nanpercentile(r, 75)), on_target=float(np.mean([x["on_target"] for x in rows])),
                    preserved=float(np.mean([x["preserved"] for x in rows])),
                    success=float(np.mean([E.success(dict(reached=x.get("reached", True), **x)) for x in rows])))
    res["summary"] = dict(known={str(T): summ([x for x in res["known"] if x["T"] == T]) for T in (1.5, 3.0, 4.5)},
                          ascent=summ(res["ascent"]), oracle=summ(res["oracle"]),
                          ascent_P_median=float(np.median([x["P"] for x in res["ascent"]])),
                          ascent_steps_median=float(np.median([x["steps"] for x in res["ascent"]])))
    (E.EO / "diag_select.json").write_text(json.dumps(res, indent=1, default=float))
    E.log(f"diag summary {json.dumps(res['summary'])}")
    L.tick()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
