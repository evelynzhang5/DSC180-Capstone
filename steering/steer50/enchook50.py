"""Stage A item 5: does an encoder-before-bottleneck hook reach the skip connections?

SD 1.5 (diffusers): down_blocks[3] is the last encoder block (8x8, 1280 ch, no attention). Its output tuple is
(hidden, res_samples); the paper's rationale for this location is that edits "propagate to decoder blocks via skip
connections". Two placements are compared with the pilot's SteerHook (h + w|h| d/|d|, conditional batch-1 call):

  block   down_blocks.3            (hook edits out[0] only)
  resnet  down_blocks.3.resnets.1  (its output is both the main path and the last skip tensor)

Captured, edit off vs on: the tensor entering mid_block, and the skip tensors entering up_blocks[0].
Checks: relative edit size reaching each (expected w = 0.7 where the edit lands, 0 elsewhere), cosine of the change
with d, zero edit bit-identical, disarmed hook bit-identical, and the epsilon change. No images, no scoring.

usage (repo root, GPU pod):  python steering/steer50/enchook50.py
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pareto48"))
import common48 as C  # noqa: E402

OUT = Path("outputs/steer50")
PLACES = {"block": "down_blocks.3", "resnet": "down_blocks.3.resnets.1"}
W = 0.7


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sd = C.SD()
    gpu = torch.cuda.get_device_name(0)
    cap = {}

    def mid_pre(mod, args, kwargs):
        cap["mid_in"] = (args[0] if args else kwargs["hidden_states"]).detach().float().clone()

    def up0_pre(mod, args, kwargs):
        res = kwargs.get("res_hidden_states_tuple", args[2] if len(args) > 2 else None)
        cap["skips"] = [r.detach().float().clone() for r in res]

    h1 = sd.unet.mid_block.register_forward_pre_hook(mid_pre, with_kwargs=True)
    h2 = sd.unet.up_blocks[0].register_forward_pre_hook(up0_pre, with_kwargs=True)
    cond = sd.embed(["a photo of a golden retriever sitting in a flower garden"])
    z = sd.init_latent(1234)
    res = dict(gpu=gpu, w=W, places={})
    for name, path in PLACES.items():
        hk = C.SteerHook(C.resolve(sd.unet, path), name)
        out = {}
        for k in (25, 44):
            t = sd.ts[k]
            with torch.no_grad():
                e_nohook = sd.eps(z, t, cond).float()
                mid0, sk0 = cap["mid_in"], cap["skips"]
                D = mid0[0].numel()
                d = torch.randn(D, generator=torch.Generator().manual_seed(7)).to(sd.dev)
                hk.d, hk.w, hk.rows = d, 0.0, (0, 1)                       # zero edit through the edit path
                e_zero = sd.eps(z, t, cond).float()
                hk.w = W
                e_on = sd.eps(z, t, cond).float()
                mid1, sk1 = cap["mid_in"], cap["skips"]
                hk.d, hk.rows = None, None                                  # disarmed
                e_off = sd.eps(z, t, cond).float()
            dm = (mid1 - mid0).flatten()
            r = dict(
                sigma=sd.sigma_at(k),
                feature_dim=D,
                mid_rel_change=float(dm.norm() / mid0.norm()),
                mid_cos_with_d=float(torch.nn.functional.cosine_similarity(dm, d.float(), dim=0)),
                skip_shapes=[list(s.shape) for s in sk0],
                skip_rel_change=[float((b - a).norm() / (a.norm() + 1e-12)) for a, b in zip(sk0, sk1)],
                last_skip_equals_mid_in=bool(torch.equal(sk1[-1], mid1)),
                eps_rel_change=float((e_on - e_nohook).norm() / e_nohook.norm()),
                zero_edit_bit_identical=bool(torch.equal(e_zero, e_nohook)),
                disarmed_bit_identical=bool(torch.equal(e_off, e_nohook)),
            )
            out[k] = r
            print(name, k, json.dumps(r), flush=True)
        hk.handle.remove()
        res["places"][name] = dict(path=path, by_k=out)
    h1.remove()
    h2.remove()
    rs = res["places"]["resnet"]["by_k"]
    bl = res["places"]["block"]["by_k"]
    res["verdict"] = dict(
        resnet_reaches_mid=all(abs(v["mid_rel_change"] - W) < 0.02 for v in rs.values()),
        resnet_reaches_last_skip=all(abs(v["skip_rel_change"][-1] - W) < 0.02 for v in rs.values()),
        resnet_other_skips_untouched=all(max(v["skip_rel_change"][:-1]) == 0 for v in rs.values()),
        block_reaches_mid=all(abs(v["mid_rel_change"] - W) < 0.02 for v in bl.values()),
        block_skips_untouched=all(max(v["skip_rel_change"]) == 0 for v in bl.values()),
        zero_and_disarmed_exact=all(v["zero_edit_bit_identical"] and v["disarmed_bit_identical"]
                                    for p in res["places"].values() for v in p["by_k"].values()),
    )
    res["seconds"] = time.time() - t0
    (OUT / "enchook.json").write_text(json.dumps(res, indent=1))
    print("VERDICT", json.dumps(res["verdict"]), flush=True)


if __name__ == "__main__":
    main()
