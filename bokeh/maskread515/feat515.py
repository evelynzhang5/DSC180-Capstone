"""Study 15 (GPU, BokehDiff repo as cwd): zero-request BokehDiff pass with feature capture (README Q1).

Each job: image + Depth Anything V2 Base disparity (BokehDiff preprocessing, training convention); K = 0 (coc 0);
torch.manual_seed(0) + generator seed 0 before every pass (round 37: PISA draws random numbers at inference).
Hooks: a forward pre-hook on the UNet reads the tile offset from the sample view's storage offset
(latent_model_input[..., ch:ch+64, cw:cw+64] of a contiguous (1, 4, Hl, Wl) tensor -> offset = ch * Wl + cw);
forward hooks on mid_block, up_blocks[0], up_blocks[2] upsample each tile's output to the tile's latent size
(nearest), weight it with the pipeline's own Gaussian tile kernel and accumulate at latent resolution; the stitched
map is average-pooled back to the location's resolution (latent / 4, / 2, / 1) and saved as fp16.
Modes (env MODE515): extract (default) | checks (H1: with vs without hooks; H2: repeat with hooks).
usage: JOBS515=<json> OUT515=<out> RUN515=<name> python feat515.py --test_data_dir <png with depth> --output_dir <u> ...
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view as sw
from PIL import Image

sys.path.insert(0, os.getcwd())
import inference_hf as I  # noqa: E402
import PISA_attn_processor as P  # noqa: E402

OUT, JOBS, RUN = os.environ["OUT515"], json.load(open(os.environ["JOBS515"])), os.environ["RUN515"]
MODE = os.environ.get("MODE515", "extract")
_orig_val = I.log_validation
_orig_attn = P.customized_scaled_dot_product_attention


def _f(t):
    return t.float() if torch.is_tensor(t) else t


def attn_fp32(query, key, value, weight_matrix=None, disp_coc=None, attn_mask=None, dropout_p=0.0, is_causal=False,
              scale=None, hard=1.0, train=True, occ_map=None):            # = bd512 (fp32 PISA)
    with torch.autocast("cuda", enabled=False):
        out = _orig_attn(_f(query), _f(key), _f(value), _f(weight_matrix), _f(disp_coc), attn_mask=attn_mask,
                         dropout_p=dropout_p, is_causal=is_causal, scale=scale, hard=hard, train=train, occ_map=_f(occ_map))
    assert out.dtype == torch.float32
    return out.to(value.dtype)


P.customized_scaled_dot_product_attention = attn_fp32


def proc_size(w, h):
    s = 1024 / min(w, h) if min(w, h) < 1024 else 1.0
    return int(round(w * s / 64)) * 64, int(round(h * s / 64)) * 64


def _mm(d, fn):
    return fn(sw(np.pad(d, 1, mode="edge"), (3, 3)), axis=(-2, -1))


def disparity(p):                                                    # = bd45.prepared_disp (flip), focus irrelevant at K = 0
    d = np.load(p).astype(np.float32)
    d = (d - d.min()) / (d.max() - d.min())
    dm = _mm(_mm(d, np.min), np.max)
    return 1 - np.clip((d - dm.min()) / (dm.max() - dm.min()), 0, 1)


class Capture:
    LOC = {"mid": "mid_block", "up0": "up_blocks.0", "up2": "up_blocks.2"}

    def __init__(self, unet):
        self.unet = getattr(unet, "module", unet)
        self.h = []
        self.Wl = self.Hl = None
        self.acc, self.wsum, self.off = {}, None, (0, 0)

    def start(self, Hl, Wl, dev):
        self.Hl, self.Wl = Hl, Wl
        self.acc = {}
        self.wsum = torch.zeros(1, 1, Hl, Wl, device=dev)
        self.ntiles = 0

    def pre(self, mod, args, kwargs):
        s = kwargs.get("sample", args[0] if args else None)
        off = s.storage_offset()
        self.off = (off // self.Wl, off % self.Wl)
        self.tile = s.shape[-2:]
        d = torch.linspace(-2, 2, s.shape[-1], device=s.device)
        dh = torch.linspace(-2, 2, s.shape[-2], device=s.device)
        self.k = torch.exp(-(dh[:, None] ** 2 + d[None] ** 2))[None, None]
        ch, cw = self.off
        self.wsum[..., ch:ch + s.shape[-2], cw:cw + s.shape[-1]] += self.k
        self.ntiles += 1

    def hook(self, name):
        def f(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            o = F.interpolate(o.float(), size=tuple(self.tile), mode="nearest") * self.k
            if name not in self.acc:
                self.acc[name] = torch.zeros(1, o.shape[1], self.Hl, self.Wl, device=o.device)
            ch, cw = self.off
            self.acc[name][..., ch:ch + o.shape[-2], cw:cw + o.shape[-1]] += o
        return f

    def attach(self):
        self.h.append(self.unet.register_forward_pre_hook(self.pre, with_kwargs=True))
        for k, path in self.LOC.items():
            mod = self.unet.get_submodule(path)
            self.h.append(mod.register_forward_hook(self.hook(k)))

    def detach(self):
        for h in self.h:
            h.remove()
        self.h = []

    def result(self):
        out = {}
        for k, a in self.acc.items():
            m = a / self.wsum.clamp_min(1e-8)
            s = {"mid": 4, "up0": 2, "up2": 1}[k]
            out[k] = F.avg_pool2d(m, s) if s > 1 else m
        return out


def hijack(pipeline, seed, train_T, accelerator, validation_prompt="an excellent photo with a large aperture", **kw):
    dev, dt = accelerator.device, pipeline.vae.dtype
    cap = Capture(pipeline.unet)
    rows, checks = [], []

    def run(j, hooks):
        x = Image.open(j["input"]).convert("RGB")
        W2, H2 = proc_size(*x.size)
        xs = np.asarray(x.resize((W2, H2), resample=Image.LANCZOS)).astype(np.float32)
        d = np.asarray(Image.fromarray(disparity(j["depth"])).resize((W2, H2), resample=Image.BILINEAR)).astype(np.float32)
        dc = torch.from_numpy(np.stack([d, np.zeros_like(d)])[None]).to(dev, dt)
        x_in = torch.from_numpy(xs / 255.0 * 2 - 1).permute(2, 0, 1)[None].to(dev, dt)
        cap.start(H2 // 8, W2 // 8, dev)
        if hooks:
            cap.attach()
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            image, _ = _orig_val(pipeline, 0, train_T, accelerator, validation_prompt=validation_prompt,
                                 aif_image=x_in, disp_coc=dc, timeit=True)
        torch.cuda.synchronize()
        dur = time.time() - t0
        cap.detach()
        y = np.asarray(image.resize(x.size, resample=Image.LANCZOS))
        return y, (cap.result() if hooks else None), dur, cap.ntiles

    for j in JOBS:
        if MODE == "checks":
            y0, _, _, _ = run(j, False)
            y1, f1, d1, nt = run(j, True)
            y2, f2, _, _ = run(j, True)
            checks.append(dict(id=j["id"], H1_output_hooks_vs_none_maxdiff=int(np.abs(y0.astype(int) - y1.astype(int)).max()),
                               H2_output_repeat_maxdiff=int(np.abs(y1.astype(int) - y2.astype(int)).max()),
                               H2_feature_repeat_maxdiff={k: float((f1[k] - f2[k]).abs().max()) for k in f1},
                               H3_shapes={k: list(v.shape) for k, v in f1.items()}, tiles=nt, seconds=d1))
            print("check", checks[-1], flush=True)
            continue
        y, f, dur, nt = run(j, True)
        od = f"{OUT}/feat/{j['set']}"
        os.makedirs(od, exist_ok=True)
        for k, v in f.items():
            np.save(f"{od}/{j['id']}_{k}.npy", v[0].half().cpu().numpy())
        rows.append(dict(id=j["id"], set=j["set"], seconds=dur, tiles=nt, shapes={k: list(v.shape) for k, v in f.items()}))
        print(j["set"], j["id"], f"{dur:.2f}s tiles {nt}", flush=True)
    json.dump(dict(mode=MODE, rows=rows, checks=checks, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9),
              open(f"{OUT}/feat_{RUN}.json", "w"), indent=1)
    sys.stdout.flush()
    os._exit(0)


I.log_validation = hijack
if __name__ == "__main__":
    I.main()
