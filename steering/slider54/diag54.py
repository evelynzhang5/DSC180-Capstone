"""Study 4 Stage B diagnostic (not a result): why the post-training sign check was unmeasurable everywhere.
Train scene t01a, render slider, all steps, s in {0.5, 1, 2, -2}: first step with a non-finite latent, image saved,
added background blur r. Then the same with the LoRA branch computed in fp32 (inputs upcast, output cast back to fp16;
the UNet itself unchanged) to test fp16 overflow. Writes outputs/slider54/diag/diag.json and PNGs.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common54 as K  # noqa: E402
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402

E, N, C, T = K.E, K.N, K.C, K.T
DO = K.OUT / "diag"


@torch.no_grad()
def sample_trace(sd, net, prompt, seed, s):
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    first_bad = None
    K.set_mult(net, s)
    for k, t in enumerate(sd.ts):
        out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
        if first_bad is None and not torch.isfinite(out).all():
            first_bad = k
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + C.CFG * (ec - eu)
        a = sd.alpha_at(k)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        z = T.step(sd, k, t, zf, e, x0, x0, "tfg").to(sd.dt)
    K.set_mult(net, 0.0)
    return sd.to_uint8(z), first_bad


def fp32_branch(net):
    for lo in net.unet_loras:
        lo.lora_down.float()
        lo.lora_up.float()

        def fwd(x, lo=lo):
            return lo.org_forward(x) + (lo.lora_up(lo.lora_down(x.float())) * lo.multiplier * lo.scale).to(x.dtype)
        lo.forward = fwd
        lo.org_forward.__self__.forward = fwd


def main():
    DO.mkdir(parents=True, exist_ok=True)
    rec = json.loads((K.OUT / "train.json").read_text())
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]["t01a"]
    R = K.Mx.load_regions(E.D / "scenes" / "t01a" / "regions.npz")
    y = np.asarray(Image.open(E.D / "scenes" / "t01a" / "final.png").convert("RGB")).astype(np.float64)
    st = K.Mx.blur40.TileStack(y, R["tiles"])
    out = dict(n_tiles=len(R["tiles"]))
    for mode in ("fp16", "fp32branch"):
        rn = N.RN.Ctx()
        sd = rn.sd
        net = K.load_slider(sd, rec["render"]["weights"])
        if mode == "fp32branch":
            fp32_branch(net)
        for s in (0.0, 0.5, 1.0, 2.0, -2.0):
            img, bad = sample_trace(sd, net, man["prompt"], man["seed"], s)
            x = np.asarray(img).astype(np.float64)
            Image.fromarray(np.asarray(img).astype(np.uint8)).save(DO / f"{mode}_s{s:+g}.png")
            m = st.measure(x)
            out[f"{mode}/{s:+g}"] = dict(first_nonfinite_step=bad, r=float(m["r"]), n_good=m.get("n_good"),
                                         mean_abs_vs_ref=float(np.abs(x - y).mean()), img_mean=float(x.mean()))
            K.log("diag54", f"{mode} s={s:+g} {json.dumps(out[f'{mode}/{s:+g}'], default=float)}")
        del net, sd, rn
        torch.cuda.empty_cache()
    (DO / "diag.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
