"""Study 14 Stage A (GPU, BokehDiff repo as cwd): P2 = BokehDiff's own VAE encode -> decode, bypassing the UNet.

Uses the pipeline object inference_hf builds (same weights and dtype as every render), the same preprocessing as
bd512 (processing size, [-1, 1]), the same encode as log_validation (latent_dist.mode() x scaling factor), the same
decode as the pipeline (force_upcast handling, / scaling factor, vae.decode, image_processor.postprocess 'pt'), the
same uint8 conversion (np.uint8(255 x), truncation) and the same Lanczos resize back.
  P2       under torch.autocast fp16 (as every render)
  P2fp32   VAE in float32, autocast off (then restored to its dtype)
usage: JOBS514=<json> OUT514=<out> python vae514.py --test_data_dir <png with depth> --output_dir <unused> ...
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.getcwd())
import inference_hf as I  # noqa: E402

OUT, JOBS = os.environ["OUT514"], json.load(open(os.environ["JOBS514"]))


def proc_size(w, h):
    s = 1024 / min(w, h) if min(w, h) < 1024 else 1.0
    return int(round(w * s / 64)) * 64, int(round(h * s / 64)) * 64


def roundtrip(pipe, x_in):
    vae = pipe.vae
    lat = vae.encode(x_in).latent_dist.mode() * vae.config.scaling_factor
    up = vae.dtype == torch.float16 and vae.config.force_upcast
    if up:
        pipe.upcast_vae()
        lat = lat.to(next(iter(vae.post_quant_conv.parameters())).dtype)
    img = vae.decode(lat / vae.config.scaling_factor, return_dict=False)[0]
    if up:
        vae.to(dtype=torch.float16)
    img = pipe.image_processor.postprocess(img, output_type="pt")
    return np.uint8(255 * img[0].permute(1, 2, 0).float().cpu().numpy())


def hijack(pipeline, seed, train_T, accelerator, **kw):
    dev, dt = accelerator.device, pipeline.vae.dtype
    rows = []
    for j in JOBS:
        x = Image.open(j["input"]).convert("RGB")
        W2, H2 = proc_size(*x.size)
        xs = np.asarray(x.resize((W2, H2), resample=Image.LANCZOS)).astype(np.float32)
        x_in = torch.from_numpy(xs / 255.0 * 2 - 1).permute(2, 0, 1)[None].to(dev)
        for tag, fp32 in (("P2", False), ("P2fp32", True)):
            t0 = time.time()
            with torch.no_grad():
                if fp32:
                    pipeline.vae.to(torch.float32)
                    with torch.autocast("cuda", enabled=False):
                        y = roundtrip(pipeline, x_in.float())
                    pipeline.vae.to(dt)
                else:
                    with torch.autocast("cuda", dtype=torch.float16):
                        y = roundtrip(pipeline, x_in.to(dt))
            p = f"{OUT}/render/audit/{j['scene']}/{tag}.png"
            os.makedirs(os.path.dirname(p), exist_ok=True)
            Image.fromarray(y).resize(x.size, resample=Image.LANCZOS).save(p)
            rows.append(dict(scene=j["scene"], path=tag, seconds=time.time() - t0, vae_dtype=str(pipeline.vae.dtype)))
            print(j["scene"], tag, f"{time.time() - t0:.2f}s", flush=True)
    json.dump(dict(rows=rows, vae_dtype=str(dt), force_upcast=bool(pipeline.vae.config.force_upcast)),
              open(f"{OUT}/render/vae514.json", "w"), indent=1)
    sys.stdout.flush()
    os._exit(0)


I.log_validation = hijack
if __name__ == "__main__":
    I.main()
