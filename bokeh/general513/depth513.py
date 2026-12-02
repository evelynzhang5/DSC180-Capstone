"""Study 13 (GPU, BokehDiff venv).
  python depth513.py large <s1,s2,...>   Depth Anything V2 Large, prepare_data.py convention (disparity = 1 - minmax(depth))
                                         -> data/depthL/<s>_pred.npy                                 (Q3-D1)
  python depth513.py timing <s1,...>     per-image time of Depth Anything V2 Base and BiRefNet with models loaded
                                         (synchronised), for BokehDiff's and POST's end-to-end runtime -> Q2/prep_timing.json
"""
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common513 as C  # noqa: E402

cmd, scenes = sys.argv[1], sys.argv[2].split(",")
from transformers import pipeline  # noqa: E402

if cmd == "large":
    os.makedirs(f"{C.D}/depthL", exist_ok=True)
    with torch.no_grad():
        pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Large-hf", device=0)
        for s in scenes:
            depth = pipe(Image.open(f"{C.D}/input/{s}.png").convert("RGB"))["predicted_depth"].squeeze().cpu().numpy()
            np.save(f"{C.D}/depthL/{s}_pred.npy", 1 - (depth - depth.min()) / (depth.max() - depth.min()))
            print("large", s, depth.shape, flush=True)
else:
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation
    tim = {"depth_base": [], "birefnet": []}
    with torch.no_grad():
        pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Base-hf", device=0)
        net = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).eval().cuda()
        tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                                 transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        for k, s in enumerate([scenes[0]] + scenes):
            im = Image.open(f"{C.D}/input/{s}.png").convert("RGB")
            torch.cuda.synchronize(); t = time.time()
            pipe(im)
            torch.cuda.synchronize(); a = time.time() - t
            t = time.time()
            net(tf(im).unsqueeze(0).cuda())[-1].sigmoid()
            torch.cuda.synchronize(); b = time.time() - t
            if k:
                tim["depth_base"].append(a)
                tim["birefnet"].append(b)
    C.jdump({k: dict(median_s=float(np.median(v)), n=len(v)) for k, v in tim.items()}, f"{C.OUT}/Q2/prep_timing.json")
    print("timing", {k: float(np.median(v)) for k, v in tim.items()}, flush=True)
