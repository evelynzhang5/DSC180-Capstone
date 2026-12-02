"""Experiment A (GPU, BokehDiff repo as cwd): render a job list with round 47's driver conventions; check C4.

Driver as bd45/bd47: processing size (short side >= 1024, multiple of 64), disp_coc = [d, |d - f| K / 10] in the
training convention (larger = nearer), fp32 PISA with the in-call assertion, prompt default, output resized back to 768.
Seed s: torch.manual_seed(s) and the pipeline generator seed s. Ledger: stops when the stage clock passes CAP512_S
(env T0_512 = stage start, epoch seconds); a partial run is recorded as such.
usage: JOBS512=<jobs json> RUN512=<name> python bd512.py --test_data_dir <png with depth> --output_dir <unused> ...
"""
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.getcwd())
import inference_hf as I  # noqa: E402
import PISA_attn_processor as P  # noqa: E402

OUT = os.environ["OUT512"]
JOBS = json.load(open(os.environ["JOBS512"]))
RUN = os.environ["RUN512"]
T0, CAP = float(os.environ["T0_512"]), float(os.environ["CAP512_S"])
_orig_val = I.log_validation
_orig_attn = P.customized_scaled_dot_product_attention
CALLS = Counter()


def _f(t):
    return t.float() if torch.is_tensor(t) else t


def attn_fp32(query, key, value, weight_matrix=None, disp_coc=None, attn_mask=None, dropout_p=0.0, is_causal=False,
              scale=None, hard=1.0, train=True, occ_map=None):
    with torch.autocast("cuda", enabled=False):
        out = _orig_attn(_f(query), _f(key), _f(value), _f(weight_matrix), _f(disp_coc), attn_mask=attn_mask,
                         dropout_p=dropout_p, is_causal=is_causal, scale=scale, hard=hard, train=train,
                         occ_map=_f(occ_map))
    assert out.dtype == torch.float32, out.dtype
    CALLS[(str(query.dtype), str(out.dtype))] += 1
    return out.to(value.dtype)


P.customized_scaled_dot_product_attention = attn_fp32


def proc_size(w, h):
    s = 1024 / min(w, h) if min(w, h) < 1024 else 1.0
    return int(round(w * s / 64)) * 64, int(round(h * s / 64)) * 64


def hijack(pipeline, seed, train_T, accelerator, validation_prompt="an excellent photo with a large aperture",
           aif_image=None, disp_coc=None, timeit=False):
    dev, dt = accelerator.device, pipeline.vae.dtype
    rows, partial = [], False
    t_load = time.time() - T0
    for j in JOBS:
        if time.time() - T0 > CAP:
            partial = True
            print("LEDGER CAP reached; stopping", flush=True)
            break
        x = Image.open(j["input"]).convert("RGB")
        W2, H2 = proc_size(*x.size)
        xs = np.asarray(x.resize((W2, H2), resample=Image.LANCZOS)).astype(np.float32)
        d = np.load(j["map"]).astype(np.float32)
        d = np.asarray(Image.fromarray(d).resize((W2, H2), resample=Image.BILINEAR)).astype(np.float32)
        dc = torch.from_numpy(np.stack([d, np.abs(d - j["focus"]) * j["K"] / 10])[None]).to(dev, dt)
        x_in = torch.from_numpy(xs / 255.0 * 2 - 1).permute(2, 0, 1)[None].to(dev, dt)
        torch.manual_seed(j["seed"])
        torch.cuda.manual_seed_all(j["seed"])
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            image, dur = _orig_val(pipeline, j["seed"], train_T, accelerator, validation_prompt=validation_prompt,
                                   aif_image=x_in, disp_coc=dc, timeit=True)
        torch.cuda.synchronize()
        os.makedirs(os.path.dirname(f"{OUT}/render/{j['tag']}"), exist_ok=True)
        image.resize(x.size, resample=Image.LANCZOS).save(f"{OUT}/render/{j['tag']}.png")
        rows.append(dict(j, file=f"{j['tag']}.png", render_s=float(dur), total_s=float(time.time() - t0)))
        print(j["tag"], f"K {j['K']:.2f} f {j['focus']:.3f} seed {j['seed']} {dur:.2f}s", flush=True)
    c4 = {}
    for q in rows:
        if "c4_of" in q:
            a = np.asarray(Image.open(f"{OUT}/render/{q['tag']}.png")).astype(int)
            b = np.asarray(Image.open(f"{OUT}/render/{q['c4_of']}.png")).astype(int)
            c4 = dict(tag=q["tag"], max_diff=int(np.abs(a - b).max()), **{"pass": bool(np.abs(a - b).max() == 0)})
    calls = {"|".join(k): v for k, v in CALLS.items()}
    json.dump(dict(rows=rows, partial=partial, c4=c4, calls=calls, load_s=t_load,
                   pisa_fp32_only=bool(CALLS) and all(k[1] == "torch.float32" for k in CALLS)),
              open(f"{OUT}/render/bd512_{RUN}.json", "w"), indent=1)
    print(f"bd512 {RUN} done: {len(rows)} renders, partial {partial}, C4 {c4}, PISA calls {calls}", flush=True)
    sys.stdout.flush()
    os._exit(0)


I.log_validation = hijack
if __name__ == "__main__":
    I.main()
