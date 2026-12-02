"""Experiment A (GPU, BokehDiff venv): CAL's estimated depth, exactly as BokehDiff's prepare_data.py
(Depth Anything V2 Base, disparity = 1 - minmax(depth); larger = farther before the training-convention flip).

usage: python depth512.py <A0|A1>   -> <OUT>/data/depth/<set>_<V>_pred.npy for V in G, P (CAL is not run on N)
"""
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common512 as C  # noqa: E402

os.makedirs(f"{C.OUT}/data/depth", exist_ok=True)
with torch.no_grad():
    pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Base-hf", device=0)
    for sid in C.sets(sys.argv[1]):
        for v in ["G", "P"]:
            depth = pipe(Image.open(f"{C.OUT}/data/input/{sid}_{v}.png").convert("RGB"))["predicted_depth"]
            depth = depth.squeeze().cpu().numpy()
            disp = 1 - (depth - depth.min()) / (depth.max() - depth.min())
            np.save(f"{C.OUT}/data/depth/{sid}_{v}_pred.npy", disp)
            print(sid, v, disp.shape, flush=True)
