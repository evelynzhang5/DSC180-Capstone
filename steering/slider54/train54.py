"""Study 4 Stage B: train the two image sliders with the published recipe, after a smoke test (README Stage B).

Run copy: trainscripts/imagesliders of rohitgandikota/sliders at 710c995c is copied to outputs/slider54/run_src.
Environment deviations, decided before any output and applied only when needed:
  - `import wandb` (logging disabled in the config): a stub module is added to the run copy if wandb is not installed;
  - `unet.enable_xformers_memory_efficient_attention()`: replaced by `pass` if xformers is not installed (memory-saving
    attention only, same computation).
Config: data/config.yaml with the backbone set to SD 1.5, save path outputs/slider54/models, iterations as below;
prompts: the repo's data/prompts.yaml (empty prompts). Args: --rank 4 --alpha 1 --folders 'blur, sharp' --scales '1, -1'.
Smoke (render pairs): 20 iterations; then in this process, slider at s = 0 on train scene t01a must reproduce the
stored reference exactly; s = 1 must change it. Then 1000 iterations for render and for camedit. Ledger stage B.
usage (repo root, GPU pod):  P48_OUT=outputs/pareto48L python steering/slider54/train54.py
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common54 as K  # noqa: E402
import numpy as np    # noqa: E402
from PIL import Image  # noqa: E402

E, N = K.E, K.N
RUN = K.OUT / "run_src"
MODELS = K.OUT / "models"


def prepare():
    if RUN.exists():
        shutil.rmtree(RUN)
    shutil.copytree(K.SLIDERS / "trainscripts" / "imagesliders", RUN)
    dev = []
    if importlib.util.find_spec("wandb") is None:
        (RUN / "wandb.py").write_text("def init(*a, **k):\n    pass\n\ndef log(*a, **k):\n    pass\n")
        dev.append("wandb stub (logging disabled)")
    if importlib.util.find_spec("xformers") is None:
        p = RUN / "train_lora-scale.py"
        s = p.read_text()
        assert s.count("unet.enable_xformers_memory_efficient_attention()") == 1
        p.write_text(s.replace("unet.enable_xformers_memory_efficient_attention()",
                               "pass  # study 4 deviation: xformers not installed"))
        dev.append("xformers call removed (not installed): attention runs through PyTorch's default kernel instead of "
                   "xformers memory-efficient attention; numerics and memory may differ")
    try:
        from diffusers.utils import randn_tensor  # noqa: F401
    except ImportError:
        p = RUN / "train_util.py"
        s = p.read_text()
        assert s.count("from diffusers.utils import randn_tensor") == 1
        p.write_text(s.replace("from diffusers.utils import randn_tensor",
                               "from diffusers.utils.torch_utils import randn_tensor  # study 4 deviation"))
        dev.append("diffusers >= 0.21 moved randn_tensor to diffusers.utils.torch_utils; import path changed (same "
                   "function)")
    p = RUN / "model_util.py"
    s = p.read_text()
    old = 'TOKENIZER_V1_MODEL_NAME = "CompVis/stable-diffusion-v1-4"'
    assert s.count(old) == 1
    p.write_text(s.replace(old, 'TOKENIZER_V1_MODEL_NAME = "stable-diffusion-v1-5/stable-diffusion-v1-5"  # study 4'))
    dev.append("tokenizer source: SD 1.5's tokenizer instead of the hard-coded SD 1.4 one (same CLIP ViT-L/14 "
               "tokenizer; SD 1.4 is not in the offline cache; prompts are empty)")
    import diffusers
    import torch as _t
    dev.append(f"versions: diffusers {diffusers.__version__}, torch {_t.__version__} (pinned: 0.20.2, 2.0.1)")
    return dev


def config(iters, name):
    src = (K.SLIDERS / "trainscripts" / "imagesliders" / "data" / "config.yaml").read_text()
    rep = {'"CompVis/stable-diffusion-v1-4"': '"stable-diffusion-v1-5/stable-diffusion-v1-5"',
           "iterations: 1000": f"iterations: {iters}", 'path: "./models"': f'path: "{MODELS}"',
           'prompts_file: "trainscripts/imagesliders/data/prompts.yaml"':
               f'prompts_file: "{K.SLIDERS / "trainscripts/imagesliders/data/prompts.yaml"}"'}
    for a, b in rep.items():
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    p = K.OUT / f"config_{name}.yaml"
    p.write_text(src)
    return p


def train(name, cond, iters):
    cfg = config(iters, name)
    cmd = [sys.executable, str(RUN / "train_lora-scale.py"), "--name", name, "--rank", str(K.RANK), "--alpha", "1",
           "--config_file", str(cfg), "--folder_main", str(K.OUT / "pairs" / cond) + "/", "--folders", "blur, sharp",
           "--scales", "1, -1"]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    out = sorted((MODELS / f"{name}_alpha1.0_rank4_noxattn").glob("*_last.safetensors"))
    assert out, "no weights saved"
    return out[-1], time.time() - t0


def sign_check():
    """Empirical sign (reported, not a gate): train scenes t01a, t02a, t03a (never evaluated), each trained slider at
    s = +2 and s = -2 over all steps; added background blur vs the stored reference."""
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    rn = N.RN.Ctx()
    sd = rn.sd
    man = json.loads((E.D / "manifest.json").read_text())["scenes"]
    out = {}
    for cond in ("render", "camedit"):
        net = K.load_slider(sd, json.loads((K.OUT / "train.json").read_text())[cond]["weights"])
        for cid in ("t01a", "t02a", "t03a"):
            R = K.Mx.load_regions(E.D / "scenes" / cid / "regions.npz")
            y = np.asarray(Image.open(E.D / "scenes" / cid / "final.png").convert("RGB")).astype(np.float64)
            st_ = K.Mx.blur40.TileStack(y, R["tiles"]) if len(R["tiles"]) >= 2 else None
            for s in (2.0, -2.0):
                x = K.sample(sd, net, man[cid]["prompt"], man[cid]["seed"], s).astype(np.float64)
                out[f"{cond}/{cid}/{s:+g}"] = float(st_.measure(x)["r"]) if st_ is not None else float("nan")
        del net
        rn = N.RN.Ctx()                             # fresh UNet without this slider attached
        sd = rn.sd
    return out


def main():
    L = N.Ledger()
    L.stage = "B"
    K.OUT.mkdir(parents=True, exist_ok=True)
    st = K.OUT / "train.json"
    rec = json.loads(st.read_text()) if st.exists() else {}
    rec["deviations"] = prepare()
    if "smoke" not in rec:
        import smoke54 as S
        t0 = time.time()
        res, w = S.run(RUN, config(20, "smoke54"), MODELS)
        res["train_s"] = time.time() - t0
        L.tick()
        res.update(S.ours(w))
        res["passed"] = bool(S.passed(res))
        rec["smoke"] = res
        st.write_text(json.dumps(rec, indent=1, default=float))
        L.tick()
        K.log("train54", f"smoke {json.dumps(res, default=float)}")
        if not res["passed"]:
            raise SystemExit("smoke failed")
    for cond in ("render", "camedit"):
        if cond in rec:
            continue
        if L.left("B") <= 0:
            K.log("train54", "budget reached; remaining slider recorded as not trained")
            break
        w, sec = train(f"blur54_{cond}", cond, 1000)
        rec[cond] = dict(weights=str(w), train_s=sec)
        st.write_text(json.dumps(rec, indent=1, default=float))
        L.tick()
        K.log("train54", f"trained {cond} ({sec:.0f} s; B {L.d['stage_h'].get('B', 0):.2f} GPU-h)")
    if "render" in rec and "camedit" in rec and "sign" not in rec:
        rec["sign"] = sign_check()
        st.write_text(json.dumps(rec, indent=1, default=float))
        K.log("train54", f"sign {json.dumps(rec['sign'], default=float)}")
    L.tick()
    K.log("train54", "done")


if __name__ == "__main__":
    main()
