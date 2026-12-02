"""Study 15: BiRefNet per-image time as prepare_data runs it (1024^2 input, sigmoid), models loaded, synchronised.
usage: OUT515=<out> python brn515.py <set>   -> <OUT>/Q2/brn_timing.json (median over the first 20 images, after warm-up)
"""
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common515 as C  # noqa: E402

s = sys.argv[1]
ids = [q["id"] for q in C.jload(f"{C.D}/manifests515.json")["sets"][s]["ids"]][:21]
net = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).eval().cuda()
tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
ts = []
with torch.no_grad():
    for k, sid in enumerate(ids):
        im = Image.open(f"{C.D}/{s}/input/{sid}.png").convert("RGB")
        torch.cuda.synchronize(); t = time.time()
        net(tf(im).unsqueeze(0).cuda())[-1].sigmoid()
        torch.cuda.synchronize()
        if k:
            ts.append(time.time() - t)
C.jdump(dict(birefnet_s=float(np.median(ts)), n=len(ts)), f"{C.OUT}/Q2/brn_timing.json")
print("BiRefNet s/image", float(np.median(ts)), flush=True)
