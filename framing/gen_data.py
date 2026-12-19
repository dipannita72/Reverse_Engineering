"""Generate images from one pretrained CelebA-HQ-256 generator and store them at 64x64 uint8.

This is the only script here that needs diffusers (and network access to download the three generators);
run it in a separate env if you want to keep the evaluation env minimal.

  A = pgan : ProGAN, facebookresearch/pytorch_GAN_zoo, celebAHQ-256 (EMA generator)
  B = ddpm : google/ddpm-celebahq-256, native ancestral sampler (1000 steps)
  C = ldm  : CompVis/ldm-celebahq-256, DDIM (200 steps, eta=0, as on its model card)

Two sampler pitfalls found by looking at the images (both would have contaminated the experiment):
  * DDPM sampled with deterministic DDIM (50 or 200 steps) has a green cast (mean G-R = +5 vs -15 for the
    native sampler), so the native 1000-step sampler is used.
  * diffusers' LDMPipeline divides latents by vqvae.config.scaling_factor, which silently defaults to 0.18215
    because this checkpoint's config has none; the original model uses 1.0. Left unfixed, every image is
    blown out. The factor is set to 1.0 below.

Each image is clamped, quantised to uint8 at 256x256 and then resized ONCE to 64x64 with the same
operation the model-parsing system applies to every input (torchvision Resize((64, 64)) on a PIL image).

Shards (--start/--n) let several GPUs work on one model; --merge concatenates them.
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SHARDS = os.path.join(DATA, "shards")
SEED_BASE = {"pgan": 1000, "ddpm": 2000, "ldm": 3000}
STEPS = {"ddpm": 1000, "ldm": 200}
_resize = transforms.Resize((64, 64))


def to_u8(x01):
    """float NHWC in [0,1] -> uint8 NHWC."""
    return np.clip(np.rint(x01 * 255.0), 0, 255).astype(np.uint8)


def to64(u8):
    return np.stack([np.asarray(_resize(Image.fromarray(im))) for im in u8])


class _AdamFloatBetas(torch.optim.Adam):
    """pytorch_GAN_zoo builds Adam with betas=[0, 0.99]; torch >= 2.5 rejects the int 0."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), **kw):
        super().__init__(params, lr=lr, betas=tuple(float(b) for b in betas), **kw)


def batches_pgan(n, bs, seed):
    adam, torch.optim.Adam = torch.optim.Adam, _AdamFloatBetas       # runtime shim; hub code is left untouched
    try:
        model = torch.hub.load("facebookresearch/pytorch_GAN_zoo:hub", "PGAN", model_name="celebAHQ-256",
                               pretrained=True, useGPU=True, trust_repo=True)
    finally:
        torch.optim.Adam = adam
    torch.manual_seed(seed)
    done = 0
    while done < n:
        b = min(bs, n - done)
        noise, _ = model.buildNoiseData(b)
        with torch.no_grad():
            img = model.test(noise, getAvG=True, toCPU=True)          # NCHW in [-1, 1]
        yield ((img.float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).numpy()
        done += b


def batches_diffusers(kind, n, bs, seed):
    from diffusers import DDPMPipeline, LDMPipeline
    if kind == "ddpm":
        pipe = DDPMPipeline.from_pretrained("google/ddpm-celebahq-256")
        kw = {"num_inference_steps": STEPS["ddpm"]}
    else:
        pipe = LDMPipeline.from_pretrained("CompVis/ldm-celebahq-256")
        pipe.vqvae.register_to_config(scaling_factor=1.0)             # see module docstring
        kw = {"num_inference_steps": STEPS["ldm"], "eta": 0.0}
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    g = torch.Generator(device="cpu").manual_seed(seed)
    done = 0
    while done < n:
        b = min(bs, n - done)
        with torch.no_grad():
            out = pipe(batch_size=b, generator=g, output_type="np", **kw).images
        yield np.asarray(out, dtype=np.float32)                        # NHWC in [0, 1]
        done += b


def generate(model, start, n, bs):
    os.makedirs(SHARDS, exist_ok=True)
    seed = SEED_BASE[model] + start
    it = batches_pgan(n, bs, seed) if model == "pgan" else batches_diffusers(model, n, bs, seed)
    out64, t0, first256 = [], time.time(), None
    for x in it:
        u8 = to_u8(x)
        assert u8.shape[1:] == (256, 256, 3), u8.shape
        if first256 is None:
            first256 = u8[:16].copy()
        out64.append(to64(u8))
        k = sum(len(a) for a in out64)
        print(f"[{model} +{start}] {k}/{n}  {time.time() - t0:.0f}s", flush=True)
    arr = np.concatenate(out64)
    np.save(os.path.join(SHARDS, f"{model}_{start:04d}.npy"), arr)
    if start == 0:                                                     # 256x256 contact sheet for a visual check
        sheet = first256.reshape(2, 8, 256, 256, 3).transpose(0, 2, 1, 3, 4).reshape(512, 2048, 3)
        Image.fromarray(sheet).save(os.path.join(DATA, f"{model}_samples_256.png"))
    print(f"[{model} +{start}] done: {arr.shape} in {time.time() - t0:.0f}s", flush=True)


def merge(model, expect):
    files = sorted(glob.glob(os.path.join(SHARDS, f"{model}_*.npy")))
    arr = np.concatenate([np.load(f) for f in files])
    assert arr.shape == (expect, 64, 64, 3) and arr.dtype == np.uint8, (arr.shape, arr.dtype)
    np.save(os.path.join(DATA, f"{model}_64.npy"), arr)
    print(f"{model}: merged {len(files)} shard(s) -> {arr.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(SEED_BASE))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=50)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge(a.model, a.n) if a.merge else generate(a.model, a.start, a.n, a.bs)
