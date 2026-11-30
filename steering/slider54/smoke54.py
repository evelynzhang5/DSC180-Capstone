"""Study 4 Stage B smoke (README Stage B, amendment 1): the recipe's own training loop, run in-process for 20 iterations
on the render pairs, instrumented. Every check must pass before full training.
  1 backbone unchanged   every UNet, text-encoder and VAE tensor bit-identical before and after training
  2 LoRA only            the optimizer holds only LoRA parameters; module count and locations as the pinned recipe
                         produces (amendment 1c): config network.type c3lier makes train_lora-scale.py lines 59-61
                         extend the shared target list in place with ResnetBlock2D / Downsample2D / Upsample2D, so the
                         adapter covers attn1 q/k/v/out (64) plus 86 ResNet / resampler convolutions and ResNet
                         time-embedding projections = 150 modules, 2,906,880 parameters at rank 4; no attn2
  3 gradients            LoRA gradients finite in every step and nonzero in at least one; parameter updates finite and
                         nonzero
  4 effect               after training, slider strength 1 changes the denoiser output (recipe's own UNet, bf16)
  5 save / reload        zeroing the LoRA restores the strength-0 output; reloading the saved file restores the
                         strength-1 output exactly
  6 sign                 by code: scale +1 is trained on folders[scales == +1] = 'blur' (asserted from the arguments)
  7 our sampler          the saved slider loaded into the round-51 sampler (fp16): s = 0 reproduces the stored t01a
                         reference exactly; s = 1 changes it
Writes outputs/slider54/smoke.json.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common54 as K  # noqa: E402
import numpy as np    # noqa: E402
import torch          # noqa: E402
from PIL import Image  # noqa: E402

E, N = K.E, K.N


def run(run_src, cfg, models):
    sys.path.insert(0, str(run_src))
    spec = importlib.util.spec_from_file_location("slidertrain", run_src / "train_lora-scale.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cap = {}
    orig_load = mod.model_util.load_models

    def load_models(*a, **k):
        out = orig_load(*a, **k)
        tok, te, unet, sch, vae = out
        cap["models"] = dict(unet=unet, te=te, vae=vae)
        return out
    mod.model_util.load_models = load_models
    Base = mod.LoRANetwork

    class Net(Base):
        def __init__(self, *a, **k):
            # snapshot after the recipe has cast and moved the models, before the LoRA is attached
            cap["before"] = {n: {k_: v.detach().cpu().clone() for k_, v in m.state_dict().items()}
                             for n, m in cap["models"].items()}
            super().__init__(*a, **k)
            cap["net"] = self
            cap["init"] = {n: p.detach().cpu().clone() for n, p in self.named_parameters()}
            cap["grads"] = []

            def hook(g):
                cap["grads"].append((bool(torch.isfinite(g).all()), float(g.float().norm())))
                return g
            for p in self.parameters():
                p.register_hook(hook)
    mod.LoRANetwork = Net
    orig_opt = mod.train_util.get_optimizer

    def get_optimizer(name):
        cls = orig_opt(name)

        def make(params, *a, **k):
            cap["opt_params"] = [p for g in params for p in (g["params"] if isinstance(g, dict) else [g])]
            return cls(params, *a, **k)
        return make
    mod.train_util.get_optimizer = get_optimizer
    args = argparse.Namespace(config_file=str(cfg), name="smoke54", attributes=None, alpha=1.0, rank=K.RANK, device=0,
                              folders="blur, sharp", scales="1, -1", folder_main=str(K.OUT / "pairs" / "render") + "/",
                              stylecheck=None)
    f, s = [x.strip() for x in args.folders.split(",")], [int(x) for x in args.scales.split(",")]
    sign_ok = f[s.index(1)] == "blur"
    mod.main(args)
    net, M = cap["net"], cap["models"]
    unchanged = all(torch.equal(v, M[n].state_dict()[k_].detach().cpu()) for n, sd_ in cap["before"].items()
                    for k_, v in sd_.items())
    names = [lo.lora_name for lo in net.unet_loras]
    lora_ids = {id(p) for p in net.parameters()}
    opt_only_lora = all(id(p) in lora_ids for p in cap["opt_params"]) and len(cap["opt_params"]) > 0
    n_par = sum(p.numel() for p in net.parameters())
    upd = {n: (p.detach().cpu() - cap["init"][n]) for n, p in net.named_parameters()}
    upd_finite = all(bool(torch.isfinite(u).all()) for u in upd.values())
    upd_nonzero = sum(float(u.float().norm()) for u in upd.values()) > 0
    grads_finite = all(fi for fi, _ in cap["grads"])
    grads_nonzero = any(g > 0 for _, g in cap["grads"])
    # 4-5: denoiser output with the recipe's UNet (bf16)
    unet = M["unet"]
    g = torch.Generator(device="cpu").manual_seed(0)
    z = torch.randn(1, 4, 32, 32, generator=g).to(unet.device, unet.dtype)
    emb = M["te"](torch.zeros(1, 77, dtype=torch.long, device=unet.device) + 49407)[0].to(unet.dtype)
    t = torch.tensor(500, device=unet.device)

    def eps(scale):
        net.set_lora_slider(scale)
        with torch.no_grad(), net:
            return unet(z, t, encoder_hidden_states=emb).sample.float().cpu()
    e0, e1 = eps(0.0), eps(1.0)
    w = sorted((models / "smoke54_alpha1.0_rank4_noxattn").glob("*_last.safetensors"))[-1]
    saved = {k_: v.clone() for k_, v in net.state_dict().items()}
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    ez = eps(1.0)
    from safetensors.torch import load_file
    net.load_state_dict({k_: v.to(unet.device, unet.dtype) for k_, v in load_file(str(w)).items()}, strict=False)
    er = eps(1.0)
    reload_exact = bool(torch.equal(er, e1))
    del saved
    res = dict(backbone_unchanged=bool(unchanged), optimizer_lora_only=bool(opt_only_lora), n_modules=len(names),
               n_attn1=sum("attn1" in n for n in names), any_attn2=any("attn2" in n for n in names),
               n_other_ok=sum(("resnets" in n or "samplers" in n) for n in names if "attn1" not in n), n_params=int(n_par), grads_finite=grads_finite,
               grads_nonzero=grads_nonzero, n_grad_calls=len(cap["grads"]), updates_finite=upd_finite,
               updates_nonzero=upd_nonzero, effect_s1_vs_s0=float((e1 - e0).abs().mean()),
               zeroed_equals_s0=bool(torch.equal(ez, e0)), reload_exact=reload_exact, sign_plus_is_blur=sign_ok,
               weights=str(w), module_names_sample=names[:4])
    del cap, mod, net, M, unet
    torch.cuda.empty_cache()
    return res, w


def ours(w):
    rn = N.RN.Ctx()
    sd = rn.sd
    net = K.load_slider(sd, w)
    m = json.loads((E.D / "manifest.json").read_text())["scenes"]["t01a"]
    y = np.asarray(Image.open(E.D / "scenes" / "t01a" / "final.png").convert("RGB")).astype(float)
    t0 = time.time()
    a0 = K.sample(sd, net, m["prompt"], m["seed"], 0.0).astype(float)
    t1 = time.time()
    a1 = K.sample(sd, net, m["prompt"], m["seed"], 1.0).astype(float)
    return dict(s0_mean=float(np.abs(a0 - y).mean()), s0_max=float(np.abs(a0 - y).max()),
                s1_mean=float(np.abs(a1 - y).mean()), infer_s=t1 - t0)


def passed(r):
    return (r["backbone_unchanged"] and r["optimizer_lora_only"] and r["n_modules"] == 150 and r["n_attn1"] == 64
            and not r["any_attn2"] and r["n_other_ok"] == 86 and r["n_params"] == 2906880 and r["grads_finite"] and r["grads_nonzero"] and r["updates_finite"]
            and r["updates_nonzero"] and r["effect_s1_vs_s0"] > 0 and r["zeroed_equals_s0"] and r["reload_exact"]
            and r["sign_plus_is_blur"] and r["s0_max"] == 0 and r["s1_mean"] > 0)
