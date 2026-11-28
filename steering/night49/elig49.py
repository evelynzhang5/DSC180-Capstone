"""Stage 2 coverage check (night 49 follow-up): baseline-only measurability of the CamEdit val pairs.

For every val pair in sha1 order, the unedited immediate reference at k_c and its DDIM continuation are built exactly
as in Stage 2, and only these are measured:
- texture tiles in the blur region (measurable = enough good tiles for the disk fit);
- known disk blur r = 1 and r = 3 added to the immediate reference;
- the real CamEdit blurred counterpart, noised with the same epsilon.

No steering edit is run, so no intervention outcome is seen. Pairs 1-10 reproduce Stage 2's logged controls (a
determinism check); pairs 11-12 answer whether the original 12-pair test can reach >= 10 measurable pairs; the rest
give a pre-outcome eligibility list for an amended test, if one is needed.

usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/night49/elig49.py
"""
import json
import time

import numpy as np

import night49 as N

OUT = N.OUTN / "elig"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()                       # same ledger: this GPU time counts against the 8-hour budget
    L.stage = "elig"
    if L.total() >= N.CAP_TOTAL:
        (OUT / "DONE").write_text(json.dumps(dict(skipped="8 GPU-hour budget spent", total_h=L.total())))
        N.log("elig skipped: budget spent")
        return
    ctx = N.RN.Ctx()
    D = N.Diag(ctx)
    kc, sig = N.k_collect(ctx.sd)
    val = [p for p in N.camedit_pairs() if p["split"] == "val"]
    val.sort(key=lambda p: N.hashlib.sha1(p["id"].encode()).hexdigest())
    planned = {p["id"] for p in N.diag_pairs()}
    rows = []
    t0 = time.time()
    for i, p in enumerate(val):
        sh, bl = N.load_pair(p["id"])
        blur, focus = N.pair_regions(sh, bl)
        zt = D.noised(sh, p["id"], kc)
        zb = D.noised(bl, p["id"], kc)
        imm0, fin0, _ = D.run(zt, kc, None, persist=False)
        mi = N.PairMeter(ctx.M, imm0, blur, focus)
        mf = N.PairMeter(ctx.M, fin0, blur, focus)
        immb, _, _ = D.run(zb, kc, None, persist=False)
        r = dict(rank=i + 1, pair=p["id"], planned=p["id"] in planned, blur_px=int(blur.sum()),
                 focus_px=int(focus.sum()), tiles_imm=len(mi.tiles), tiles_final=len(mf.tiles),
                 disk1=mi(N.Mx.disk_blur(imm0, 1.0))["r"], disk3=mi(N.Mx.disk_blur(imm0, 3.0))["r"],
                 camedit_blurred=mi(immb)["r"])
        r["measurable"] = bool(np.isfinite(r["disk1"]) and np.isfinite(r["disk3"]))
        r["controls_ok"] = bool(r["measurable"] and abs(r["disk1"] - 1) <= 0.5 and abs(r["disk3"] - 3) <= 1.0)
        rows.append(r)
        L.tick()
        N.log(f"elig {i + 1}/{len(val)} {p['id']}: tiles {r['tiles_imm']}, disk1 {r['disk1']:.2f}, "
              f"disk3 {r['disk3']:.2f}, camedit {r['camedit_blurred']:.2f}")
        (OUT / "elig.json").write_text(json.dumps(dict(k_c=kc, sigma_kc=sig[kc], rows=rows), default=float, indent=1))
    first12 = rows[:12]
    summ = dict(k_c=kc, sigma_kc=sig[kc], n_val=len(rows),
                original12=dict(measurable=sum(r["measurable"] for r in first12),
                                controls_ok=sum(r["controls_ok"] for r in first12),
                                camedit_ok=sum(np.isfinite(r["camedit_blurred"]) and r["camedit_blurred"] >= 0.5
                                               for r in first12),
                                pairs_11_12=[dict(pair=r["pair"], measurable=r["measurable"], tiles=r["tiles_imm"])
                                             for r in first12[10:12]]),
                all_val=dict(measurable=sum(r["measurable"] for r in rows),
                             controls_ok=sum(r["controls_ok"] for r in rows)),
                gpu_h=(time.time() - t0) / 3600)
    L.stage = None
    L.tick()
    (OUT / "elig.json").write_text(json.dumps(dict(summary=summ, rows=rows), default=float, indent=1))
    (OUT / "DONE").write_text(json.dumps(summ, default=float))
    N.log(f"##### elig done: {json.dumps(summ, default=float)}")


if __name__ == "__main__":
    main()
