"""Study 3 D/E: image operations, labels and the reference-conditioned predictor (shared by training, selection and
the gate). All images are float tensors in [0, 255], shape (3, 512, 512), on one device.

Units: r is the disk-equivalent radius in px at 512 (the disk-fit evaluator's unit). Gaussian blur is a separate,
validation-only family reported by sigma.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pareto48"))
sys.path.insert(0, str(HERE.parents[1] / "bokeh" / "common"))
import measure18  # noqa: E402



# ---------------------------------------------------------------- colour
def to_lin(x):
    x = (x / 255).clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=1e-8) ** (1 / 2.4) - 0.055) * 255


# ---------------------------------------------------------------- defocus operators
def _fft_conv(x, k):
    """x (C,H,W), k (kh,kw) odd; reflect padding; same-size output (circular wrap confined to the padding)."""
    p = k.shape[0] // 2
    xp = F.pad(x[None], (p, p, p, p), mode="reflect")[0]
    H, W = xp.shape[-2:]
    kp = torch.zeros(H, W, device=x.device)
    kp[:k.shape[0], :k.shape[1]] = k
    kp = torch.roll(kp, (-p, -p), (0, 1))
    y = torch.fft.irfft2(torch.fft.rfft2(xp) * torch.fft.rfft2(kp), s=(H, W))
    return y[:, p:H - p, p:W - p]


_KT = {}


def disk_tent_kernel(r, ss=16):
    """Sub-pixel-valid disk kernel: a disk of radius r convolved with the bilinear pixel-reconstruction tent, sampled at
    integer offsets. Exactly the identity at r = 0 and continuous in r (no resampling floor)."""
    key = round(float(r), 3)
    if key in _KT:
        return _KT[key]
    from scipy.signal import fftconvolve
    n = int(np.ceil(r)) + 1
    t = np.arange(-n * ss, n * ss + 1) / ss
    yy, xx = np.meshgrid(t, t, indexing="ij")
    dsk = (yy ** 2 + xx ** 2 <= r * r).astype(np.float64)
    tent = np.maximum(0.0, 1 - np.abs(np.arange(-ss, ss + 1) / ss))
    f = fftconvolve(fftconvolve(dsk, tent[None], mode="same"), tent[:, None], mode="same")
    k = f[::ss, ::ss]
    k = np.clip(k, 0, None)
    k = (k / k.sum()).astype(np.float32)
    if len(_KT) > 4096:
        _KT.clear()
    _KT[key] = k
    return k


def disk_sub(img, r):
    """Training and validation defocus operator (README E3 amendment): disk (x) tent kernel in linear light, at 512."""
    if r <= 1e-6:
        return img.clone()
    k = torch.from_numpy(disk_tent_kernel(r)).to(img.device)
    return to_srgb(_fft_conv(to_lin(img), k))


def disk_eval(img, r):
    """The evaluator's own disk operator (metrics48.disk_blur): identity at r <= 0.5 (part C defect)."""
    if r <= 1e-6:
        return img.clone()
    k = torch.from_numpy(measure18.disk(float(r))).float().to(img.device)
    return to_srgb(_fft_conv(to_lin(img), k))


def gauss(img, s, linear=True):
    if s <= 1e-6:
        return img.clone()
    n = int(math.ceil(3.5 * s))
    t = torch.arange(-n, n + 1, device=img.device, dtype=torch.float32)
    g = torch.exp(-t ** 2 / (2 * s * s))
    k = (g[:, None] * g[None]) / g.sum() ** 2
    if linear:
        return to_srgb(_fft_conv(to_lin(img), k))
    return _fft_conv(img, k)


# ---------------------------------------------------------------- nuisance operators (label contribution 0)
def contrast(img, c, region=None):
    """region: (H,W) bool mask for the mean (background), or None for the whole image."""
    mu = img[:, region].mean(1)[:, None, None] if region is not None and region.any() else img.mean((1, 2), keepdim=True)
    return mu + c * (img - mu)


def median(img, k):
    p = k // 2
    x = F.pad(img[None], (p, p, p, p), mode="reflect")
    u = F.unfold(x, k)                                         # (1, 3*k*k, H*W)
    u = u.view(3, k * k, -1).median(1).values
    return u.view(img.shape)


def unsharp(img, amount, s=1.0):
    return img + amount * (img - gauss(img, s, linear=False))


def brightness(img, b):
    return img + b


def bilateral(img, s_s=3.0, s_r=25.0):
    """Validation-only edge-preserving texture removal (windowed, radius 2 s_s)."""
    n = int(math.ceil(2 * s_s))
    x = F.pad(img[None], (n, n, n, n), mode="reflect")[0]
    num = torch.zeros_like(img)
    den = torch.zeros_like(img[:1])
    H, W = img.shape[-2:]
    for dy in range(-n, n + 1):
        for dx in range(-n, n + 1):
            sh = x[:, n + dy:n + dy + H, n + dx:n + dx + W]
            w = math.exp(-(dx * dx + dy * dy) / (2 * s_s ** 2)) * torch.exp(
                -((sh - img) ** 2).sum(0, keepdim=True) / (2 * s_r ** 2))
            num += w * sh
            den += w
    return num / den


def q8(img):
    return img.clamp(0, 255).round()


# ---------------------------------------------------------------- predictor
class Res(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=dil, dilation=dil)
        self.b = nn.Conv2d(c, c, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)

    def forward(self, x):
        return x + self.b(F.silu(self.n2(self.a(F.silu(self.n1(x))))))


class RefNet(nn.Module):
    """Round-48 BlurNet body; input (reference, candidate[, candidate - reference]) at 256; LINEAR head -> (B,64,64)
    map of additional disk radius in px at 512."""

    def __init__(self, diff=True, c=96):
        super().__init__()
        self.diff = diff
        cin = 9 if diff else 6
        self.stem = nn.Sequential(nn.Conv2d(cin, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
                                  nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                                  nn.Conv2d(64, c, 3, stride=2, padding=1))
        self.body = nn.Sequential(*[Res(c, d) for d in (1, 2, 4, 8, 1, 2)])
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, ref01, cand01):
        """ref01, cand01: (B,3,512,512) in [0,1]."""
        a = F.avg_pool2d(ref01 * 2 - 1, 2)
        b = F.avg_pool2d(cand01 * 2 - 1, 2)
        x = torch.cat([a, b, b - a] if self.diff else [a, b], 1)
        return self.head(F.silu(self.body(self.stem(x))))[:, 0]


def bg_mean(mapb, m64):
    """mapb (B,64,64), m64 (64,64) bool -> (B,) background mean."""
    return mapb[:, m64].mean(1)


def mask64(bg512):
    m = F.avg_pool2d(torch.as_tensor(bg512, dtype=torch.float32)[None, None], 8)[0, 0] > 0.5
    return m if m.any() else torch.ones_like(m)
