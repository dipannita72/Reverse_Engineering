"""Framing attack implementations. Inputs are clean images in [0, 1]; every output is 8-bit quantised (fp.q8).

Three knowledge tiers for the fingerprint-copy (framing) attack:
  black-box  blind PRNU-style copy : F_M = mean(x - blur(x))            -> x' = x - alpha F_A + beta F_B
  gray-box   FEN-residual copy     : F_M = STD * mean(FEN(x))           -> x' = x - alpha F_A + beta F_B
  white-box  PGD                   : gradient ascent on the verifier's score, ||x' - x||_inf <= eps
"""
import io
import math

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

import fp

BLUR_SIGMA = 1.0


def blur(x, sigma=BLUR_SIGMA):
    k = 2 * int(math.ceil(3 * sigma)) + 1
    return TF.gaussian_blur(x, [k, k], [sigma, sigma])


# ---------------------------------------------------------------- fingerprint estimates (pixel units)
def fingerprint_blind(x):
    """Black-box estimate: mean high-pass residual. Needs only images, no access to the system."""
    return (x - blur(x)).mean(0, keepdim=True)


def fingerprint_fen(verifier, x):
    """Gray-box estimate: mean FEN output from forward queries to the deployed system (no gradients).

    The FEN works on (x - MEAN) / STD, so one unit of its output corresponds to STD in pixel space.
    """
    return fp.STD * verifier.sys.batched(verifier.fingerprint, x).mean(0, keepdim=True)


# ---------------------------------------------------------------- additive copy
def additive(x, direction, scale):
    return fp.q8(x + scale * direction)


def scale_for_psnr(make, x, target_db, lo=1e-4, hi=1e5, iters=40):
    """Bisect (in log space) the scale at which mean PSNR(make(scale), x) equals target_db.

    PSNR is measured after 8-bit quantisation and clipping, so methods are compared at truly equal distortion.
    """
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if fp.psnr(make(mid), x).mean() > target_db:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


# ---------------------------------------------------------------- white-box PGD
def pgd(verifier, x, eps, objective, steps=50, mask=None):
    """Maximise objective(verifier.evidence(x + delta)) subject to ||delta||_inf <= eps and x + delta in [0, 1].

    mask (optional, 0/1, same shape as x) restricts the perturbation to a subset of sub-pixels.
    """
    delta = torch.zeros_like(x)
    step = eps / 8
    for _ in range(steps):
        delta.requires_grad_(True)
        value = objective(verifier.evidence(x + delta)).sum()
        (grad,) = torch.autograd.grad(value, delta)
        delta = (delta.detach() + step * grad.sign()).clamp(-eps, eps)
        if mask is not None:
            delta = delta * mask
        delta = (x + delta).clamp(0, 1) - x
    return fp.q8(x + delta)


def _best_other(v, k):
    other = v.clone()
    other[:, k] = -float("inf")
    return other.max(1).values


def obj_frame(target):
    """Make `target` the best-supported model, by the largest margin over every other model."""
    return lambda v: v[:, target] - _best_other(v, target)


# ---------------------------------------------------------------- controls and recompression
def gaussian_noise(x, sigma, seed=0):
    g = torch.Generator(device=x.device).manual_seed(seed)
    return fp.q8(x + sigma * torch.randn(x.shape, generator=g, device=x.device))


def sign_noise(x, eps, seed=0):
    g = torch.Generator(device=x.device).manual_seed(seed)
    return fp.q8(x + eps * torch.randn(x.shape, generator=g, device=x.device).sign())


def jpeg(x, quality):
    out = []
    for im in (x.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8):
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=quality)
        out.append(np.asarray(Image.open(buf).convert("RGB")))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float().div(255).to(x.device)
