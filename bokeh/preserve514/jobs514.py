"""Study 14 job lists (CPU).
  python jobs514.py      -> <OUT>/jobs/vae.json (Stage A P2 paths), <OUT>/jobs/bd.json (new BokehDiff renders):
     synthetic dev t01-t12 P: zero request (B0 = Experiment A's existing PBD renders);
     synthetic confirmation d0-d3 P: zero + PBD at 4/8/12 (Experiment A's benchmark K, true single depth);
     real confirmation (11): zero + BD-monotone at 4/8/12 (round 45 controller; Study 13 maps and focus).
Real development scenes reuse Study 13's BDzero / BDmono renders.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common514 as C  # noqa: E402

os.environ["OUT513"] = C.G13
sys.path.insert(0, os.path.join(HERE, "..", "general513"))
import jobs513 as J13  # noqa: E402

dec = C.jload(f"{HERE}/focus514.json")["decisions"]
sp = C.jload(f"{C.G13}/data/splits513.json")
cal = C.jload(f"{C.X12}/A0/calib512.json")["K"]
reg = C.jload(f"{C.G13}/data/regions40.json")
foc = C.jload(f"{C.G13}/data/maps/focus_base.json")
keep = lambda s: dec[s]["decision"] != "exclude"  # noqa: E731
audit = [s for s in C.AUDIT if keep(s)]
vae = [dict(scene=s, input=f"{C.G13}/data/input/{s}.png") for s in audit] + \
      [dict(scene=s, input=f"{C.X12}/data/input/{s}_P.png") for s in C.SYN_DEV[:4]]
bd, bdc = [], []


def job(tag, inp, mp, f, K, conf=False, **kw):
    (bdc if conf else bd).append(dict(tag=tag, input=inp, map=mp, focus=float(f), K=float(K), seed=0, **kw))


lv = C.LEVELS[:1] if C.SMOKE else C.LEVELS
syn_dev = C.SYN_DEV[:1] if C.SMOKE else C.SYN_DEV
syn_conf = C.SYN_CONF[:1] if C.SMOKE else C.SYN_CONF
real_conf = [s for s in sp["confirm"] if keep(s)]
real_conf = real_conf[:1] if C.SMOKE else real_conf
for s in syn_dev:
    job(f"syn/{s}/zero", f"{C.X12}/data/input/{s}_P.png", f"{C.X12}/data/maps/{s}_A.npy", 0.95, 0.0, scene=s)
for s in syn_conf:
    job(f"syn/{s}/zero", f"{C.X12}/data/input/{s}_P.png", f"{C.X12}/data/maps/{s}_A.npy", 0.95, 0.0, conf=True, scene=s)
    for r in lv:
        job(f"syn/{s}/PBD_r{r:g}", f"{C.X12}/data/input/{s}_P.png", f"{C.X12}/data/maps/{s}_A.npy", 0.95,
            cal[f"{r:g}"], conf=True, scene=s, r=r)
for s in real_conf:
    g = J13.gap(s, reg, f"{C.G13}/data/depth/{s}_pred.npy", f"{C.G13}/data/mask/{s}.png")
    km = J13.kmono(g)
    job(f"real/{s}/BDzero", f"{C.G13}/data/input/{s}.png", f"{C.G13}/data/maps/{s}_base.npy", foc[s], 0.0, conf=True, scene=s)
    for r in lv:
        job(f"real/{s}/BDmono_r{r:g}", f"{C.G13}/data/input/{s}.png", f"{C.G13}/data/maps/{s}_base.npy", foc[s],
            km[f"{r:g}"][0], conf=True, scene=s, r=r, gap=g)
C.jdump(vae, f"{C.OUT}/jobs/vae.json")
C.jdump(bd, f"{C.OUT}/jobs/bd_dev.json")
C.jdump(bdc, f"{C.OUT}/jobs/bd_conf.json")
print(len(vae), "VAE jobs,", len(bd), "dev and", len(bdc), "confirmation BokehDiff jobs; audit real", audit, flush=True)
