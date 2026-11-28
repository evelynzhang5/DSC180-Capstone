"""Complete Stage 2 with exactly the two remaining planned pairs (11 and 12), then compute the frozen verdict over
all 12 planned pairs. Same checkpoint, GPU type (GTX 1080 Ti), settings, controls and scoring (`s2_pair`,
`decide_s2`). Runtime is counted on the night-49 ledger. No other stage is run.

usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/night49/s2finish49.py
"""
import json
import shutil

import night49 as N

OUT = N.OUTN / "s2"


def main():
    st = N.jload(N.stage_file("s2"))
    assert st and st["status"] == "capped" and st["n_pairs"] == 10, st
    assert (N.OUTN / "elig" / "DONE").exists()
    L = N.Ledger()
    L.stage = "s2_finish"
    if L.total() >= N.CAP_TOTAL:
        N.log("s2 finish skipped: 8 GPU-hour budget spent")
        return
    planned = N.diag_pairs()
    d = json.loads((OUT / "rows.json").read_text())
    done_ids = [c["pair"] for c in d["controls"]]
    assert done_ids == [p["id"] for p in planned[:10]], done_ids
    if not (OUT / "rows_first10.json").exists():
        shutil.copy(OUT / "rows.json", OUT / "rows_first10.json")
    layers = N.jload(N.stage_file("s1"))["top_layers"]
    ctx = N.RN.Ctx()
    D = N.Diag(ctx)
    kc, sig = N.k_collect(ctx.sd)
    rows, checks, ctrl = d["rows"], d["checks"], d["controls"]
    for i, p in enumerate(planned[10:12], start=11):
        r_, k_, c_, _ = N.s2_pair(ctx, D, kc, p, layers)
        rows += r_
        checks += k_
        ctrl.append(c_)
        L.tick()
        N.log(f"s2 pair {i}/12 {p['id']}: tiles {c_['n_tiles']}, controls {c_}")
        (OUT / "rows.json").write_text(json.dumps(dict(rows=rows, checks=checks, controls=ctrl), default=float))
    res = N.decide_s2(rows, checks, ctrl, layers)
    res.update(k_c=kc, sigma_kc=sig[kc], sigma_collect=N.C.SIG_COLLECT, n_pairs=12,
               measurable_pairs=[c["pair"] for c in ctrl if c["disk1"] == c["disk1"] and c["disk3"] == c["disk3"]],
               unmeasurable_pairs=[dict(pair=c["pair"], n_tiles=c["n_tiles"]) for c in ctrl
                                   if not (c["disk1"] == c["disk1"] and c["disk3"] == c["disk3"])],
               note="pairs 1-10 ran in the night-49 driver (capped); pairs 11-12 completed by s2finish49.py on the "
                    "same GPU type; the frozen decide_s2 applied unchanged to all 12")
    L.stage = None
    L.tick()
    N.finish("s2_complete", status="done", **res)
    N.log(f"##### s2 complete: valid={res['valid']} credible={res['credible']} total {L.total():.2f} GPU h")
    (OUT / "FINISH_DONE").write_text(json.dumps(dict(total_h=L.total()), default=float))


if __name__ == "__main__":
    main()
