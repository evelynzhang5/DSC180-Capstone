"""Study 4 shared setup: round-51 tools, this round's ledger, slider loading and the slider sampler."""
import os
import sys
from pathlib import Path

os.environ.setdefault("UPDATE", "tfg")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "steer51"))
import target51 as T  # noqa: E402
import torch          # noqa: E402

E, N, C = T.E, T.N, T.C
Mx = N.Mx
OUT = REPO / "outputs" / "slider54"
N.OUT = OUT                                   # this round's own ledger (outputs/slider54/ledger.json)
N.CAP, N.CAP_TOTAL, N.RESERVE = dict(A=0.3, B=1.0, C=1.2, D=0.5, E=0.5), 3.5, 0.0
SLIDERS = REPO / "downloads" / "sliders"
COMMIT = "710c995c34652371444ce041c4890e821d0a7a91"
RANK, ALPHA, METHOD = 4, 1.0, "noxattn"


def log(tag, msg):
    C.log(f"[{tag}] {msg}")


def load_slider(sd, path):
    """Attach a trained image slider (recipe's LoRANetwork) to our sampler's UNet; multiplier starts at 0."""
    sys.path.insert(0, str(SLIDERS / "trainscripts" / "imagesliders"))
    import lora
    from safetensors.torch import load_file
    # the recipe's c3lier config (train_lora-scale.py lines 59-61) extends the shared target list in place
    for m in lora.UNET_TARGET_REPLACE_MODULE_CONV:
        if m not in lora.DEFAULT_TARGET_REPLACE:
            lora.DEFAULT_TARGET_REPLACE.append(m)
    net = lora.LoRANetwork(sd.unet, rank=RANK, multiplier=0.0, alpha=ALPHA, train_method=METHOD)
    assert len(net.unet_loras) == 150, len(net.unet_loras)
    missing, unexpected = net.load_state_dict(load_file(str(path)), strict=False)
    assert not unexpected and not [m for m in missing if "lora" in m], (missing[:5], unexpected[:5])
    net.to(E.DEV, dtype=sd.dt)
    set_mult(net, 0.0)
    return net


def set_mult(net, v):
    for lo in net.unet_loras:
        lo.multiplier = float(v)


@torch.no_grad()
def sample(sd, net, prompt, seed, s, start=0):
    """Round-51 reference arithmetic (DDIM 50, CFG 7.5, fp16 state); slider multiplier s at steps >= start, else 0."""
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    for k, t in enumerate(sd.ts):
        if net is not None:
            set_mult(net, s if k >= start else 0.0)
        out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + C.CFG * (ec - eu)
        a = sd.alpha_at(k)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        z = T.step(sd, k, t, zf, e, x0, x0, "tfg").to(sd.dt)
    if net is not None:
        set_mult(net, 0.0)
    return sd.to_uint8(z)
