"""Study 13 (GPU, Bokehlicious repo as cwd, bkl-venv): Bokehlicious small on a job list (round 40 bkl40 settings:
image + f-number only, max_dim 2000 so 1024x768 inputs are not resized; rendering time = synchronised forward).
usage: JOBS513=<json> RUN513=<name> OUT513=<out> python bkl513.py
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.getcwd())
from dataset.util import load_image  # noqa: E402
from method.config import bokehlicious_size_builder  # noqa: E402
from method.model import Bokehlicious  # noqa: E402

OUT, JOBS, RUN = os.environ["OUT513"], json.load(open(os.environ["JOBS513"])), os.environ["RUN513"]
model = Bokehlicious(**bokehlicious_size_builder("small"))
model.load_state_dict(torch.load("./checkpoints/small.pt", map_location="cpu"))
model.to("cuda").eval()
rows = []
for k, j in enumerate([JOBS[0]] + JOBS):                            # first job twice: warm-up, not recorded
    inp = load_image(j["input"], target_av=float(j["av"]), max_dim=2000, device="cuda")
    torch.cuda.synchronize()
    t = time.time()
    with torch.no_grad():
        out = model(**inp)
    torch.cuda.synchronize()
    dur = time.time() - t
    if k == 0:
        continue
    y = np.round(out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    x = Image.open(j["input"])
    assert y.shape[:2] == (x.height, x.width), (y.shape, x.size)
    os.makedirs(os.path.dirname(f"{OUT}/render/{j['tag']}"), exist_ok=True)
    Image.fromarray(y).save(f"{OUT}/render/{j['tag']}.png")
    rows.append(dict(j, render_s=float(dur)))
    print(j["tag"], f"f/{j['av']:.2f} {dur:.3f}s", flush=True)
json.dump(dict(rows=rows), open(f"{OUT}/render/bkl513_{RUN}.json", "w"), indent=1)
print("bkl513", RUN, "done", len(rows), flush=True)
