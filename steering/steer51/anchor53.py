"""Study 3 G2b: the strength grid, controls and selection the mentor review asked for (README G2b; frozen before any
output of this script, after G2's results were seen — disclosed).

Same 21 reused development scenes, masks, target, anchoring (lam 1, steps 34-49, unsteered state after the same step),
restoration and scoring as G2 (anchor52). New:
  grid      guidance strength eta in {0.009, 0.018, 0.036} for both sampling arms (A0 none, A1 latent); A2 restores
            each A0 output (no extra generation); A3 post-processing has no strength. eta 0.009 = G2's runs, reused
            (G2's noise control: 0/21 outcome flips between independent runs).
  controls  on train scenes t01a, t01b, t02a (never evaluated):
            (1) guidance off, anchoring off reproduces the stored reference;
            (2) an unsteered run anchored to its own trajectory changes nothing;
            (3) full-image anchoring (m = 1) with g3 guidance reproduces the unsteered trajectory (max |delta z| over
                steps 34-49) and final image, in the same process. Stop if any mean |delta| > 0.5 or (3)'s max |dz| > 1e-3.
Scoring: pres52 (G1 thresholds, unchanged). The log prints progress only. Outputs: d/anchor/grid.json, images under
d/anchor/scenes/<id>/<arm>@<eta>.png. Ledger stage G2b (cap 0.6 GPU-h); incomplete configurations are recorded.
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/steer51/anchor53.py
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["UPDATE"] = "tfg"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import anchor52 as G  # noqa: E402
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402

T, E, N, Pm, Mx = G.T, G.E, G.N, G.Pm, G.Mx
N.CAP, N.CAP_TOTAL = dict(N.CAP, G2b=0.6), N.CAP_TOTAL + 0.6
AO = G.AO
ETAS = (0.009, 0.018, 0.036)
NEW = (0.018, 0.036)


def log(msg):
    E.C.log(f"[anchor53] {msg}")


def controls(sd, A, L):
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]
    out = []
    for cid in ("t01a", "t01b", "t02a"):
        m = man[cid]
        d = E.D / "scenes" / cid
        R = Mx.load_regions(d / "regions.npz")
        al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(E.DEV)
        y = np.asarray(Image.open(d / "final.png").convert("RGB")).astype(np.float64)
        tgt01 = (T.target_of(np.ascontiguousarray(y.astype(np.uint8)), al) / 255)[None]
        ref, zref = G.sample(sd, A, m["prompt"], m["seed"], None, 0.0, record=True)
        selfa, _ = G.sample(sd, A, m["prompt"], m["seed"], None, 0.0, lam=1.0, m64=G.m64_of(al), zref=zref)
        full, zf = G.sample(sd, A, m["prompt"], m["seed"], tgt01, G.ETA, lam=1.0,
                            m64=torch.ones(1, 1, 64, 64, device=E.DEV), zref=zref, record=True)
        c = dict(case=cid, off_vs_stored=float(np.abs(ref - y).mean()),
                 self_anchor_vs_ref=float(np.abs(selfa.astype(float) - ref).mean()),
                 full_anchor_final_vs_ref=float(np.abs(full.astype(float) - ref).mean()),
                 full_anchor_traj_maxdz=float(max((zf[k].float() - zref[k].float()).abs().max() for k in G.ANCHOR)))
        out.append(c)
        L.tick()
        log(f"control {cid} done")
    ok = all(c["off_vs_stored"] <= 0.5 and c["self_anchor_vs_ref"] <= 0.5 and c["full_anchor_final_vs_ref"] <= 0.5
             and c["full_anchor_traj_maxdz"] <= 1e-3 for c in out)
    return out, ok


def score(P, th, y, x, R, al):
    s = P.score(y, x, R, al)
    s["subject_ok"] = bool(s["int_dino"] >= th["int_dino"]["lo"] and
                           th["int_hf"]["lo"] <= s["int_hf"] <= th["int_hf"]["hi"] and s["int_ssim"] >= th["int_ssim"]["lo"])
    s["bg_ok"] = bool(s["bg_struct"] >= th["bg_struct"]["lo"])
    s["on_target"] = bool(np.isfinite(s["r"]) and abs(s["r"] - T.T_BLUR) <= T.TOL)
    s["success"] = bool(s["on_target"] and s["subject_ok"] and s["bg_ok"])
    return s


def main():
    L = N.Ledger()
    L.stage = "G2b"
    rn = N.RN.Ctx()
    sd = rn.sd
    A = E.Asc(sd, rn.M)
    P = Pm.Pres(A, rn.M)
    th = json.loads((E.D / "pres" / "pres.json").read_text())["thresholds"]
    g2 = json.loads((AO / "anchor.json").read_text())["scenes"]
    store = AO / "grid.json"
    res = json.loads(store.read_text()) if store.exists() else dict(etas=ETAS, scenes={})
    if "controls" not in res:
        res["controls"], ok = controls(sd, A, L)
        store.write_text(json.dumps(res, indent=1, default=float))
        if not ok:
            raise SystemExit("implementation controls failed")
    cases = [(s, c) for s in ("select", "test") for c in E.scenes(s)[0]]
    assert len(cases) == 21
    for i, (split, cid) in enumerate(cases):
        rec = res["scenes"].setdefault(cid, dict(split=split, scores={}))
        todo = [e for e in NEW if f"A0_none@{e}" not in rec["scores"]]
        if not todo:
            continue
        if L.left("G2b") <= 0:
            log("budget reached; remaining configurations recorded as incomplete")
            res["incomplete"] = True
            break
        t0 = time.time()
        for a in ("A0_none", "A1_latent", "A2_restore"):
            rec["scores"][f"{a}@0.009"] = g2[cid]["scores"][a]            # G2's runs (eta 0.009), reused
        man = json.loads((E.D / split / "manifest.json").read_text())["scenes"][cid]
        d, R, al, _ = E.load_scene(split, cid)
        y = np.asarray(Image.open(d / "final.png").convert("RGB")).astype(np.float64)
        tgt01 = (T.target_of(np.ascontiguousarray(y.astype(np.uint8)), al) / 255)[None]
        ref, zref = G.sample(sd, A, man["prompt"], man["seed"], None, 0.0, record=True)
        rec["ref_vs_stored"] = float(np.abs(ref - y).mean())
        od = AO / "scenes" / cid
        for eta in todo:
            a0, _ = G.sample(sd, A, man["prompt"], man["seed"], tgt01, eta)
            a1, _ = G.sample(sd, A, man["prompt"], man["seed"], tgt01, eta, lam=1.0, m64=G.m64_of(al), zref=zref)
            arms = {"A0_none": a0.astype(np.float64), "A1_latent": a1.astype(np.float64)}
            arms["A2_restore"] = G.restore(y, arms["A0_none"], al)
            for a, x in arms.items():
                Image.fromarray(x.astype(np.uint8)).save(od / f"{a}@{eta}.png")
                rec["scores"][f"{a}@{eta}"] = score(P, th, y, x, R, al)
        rec["seconds"] = time.time() - t0
        store.write_text(json.dumps(res, indent=1, default=float))
        L.tick()
        log(f"{i + 1}/21 {cid} ({rec['seconds']:.0f} s; G2b {L.d['stage_h'].get('G2b', 0):.2f} GPU-h)")
    else:
        res["incomplete"] = False
    store.write_text(json.dumps(res, indent=1, default=float))
    L.tick()
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
