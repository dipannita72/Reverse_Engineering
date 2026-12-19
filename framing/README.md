# Part C — Framing

**Question.** Can an attacker who owns generative model A make A's images look like they came from an
innocent model B, while the images stay close to the originals?

Everything in this folder is self-contained: code, the three datasets, the trained verifier under attack, and
all outputs. It uses the released checkpoint in `../checkpoints/` and the model definitions in `../models/`.
Numbers below are from the run of 2026-12-18 that produced the files in `out/`.

## Bottom line

1. **The released checkpoint does not tell these three generators apart out of the box.** Its frozen
   fingerprint attributes three unseen CelebA-HQ generators 51% of the time (chance 33%, raw pixels 55%). The
   system only becomes attackable after it is fine-tuned on the three models, as the paper does for
   attribution: 94.0% accuracy, verification AUC 0.989.
2. **White-box framing works and is invisible.** PGD on the deployed weights frames 93% of A's images as B at
   ε = 1/255 (49 dB) and 100% at ε = 4/255 (39 dB). The framed images score as high for B as genuine B images.
3. **The PRNU-style fingerprint copy does not carry over.** Adding an averaged fingerprint of B frames at most
   1% of images, whether the fingerprint is estimated blind (high-pass residual) or from the FEN's own output,
   at any distortion down to 20 dB and with 10, 50 or 300 images of B.
4. **Knowing the recipe is not enough either.** PGD on a surrogate the attacker fine-tunes itself reaches
   99–100% on that surrogate at ε ≥ 2/255 and at most 1.5% on the defender.
5. **A cruder black-box attack does work: copying B's mean colour.** Shifting each channel's mean toward B's
   frames 54% of images at 33.5 dB and 97.5% at 28 dB. It needs three numbers; estimated from only 10 images
   of B it still frames 44% at 33.5 dB. The verifier leans on global colour: mean RGB alone attributes clean
   images at 72%.

## Setup

**Data.** 1,000 images per model, generated at 256×256, quantised to 8 bits and resized once to 64×64 (the
only input size the checkpoint accepts) with the system's own resize. Stored as `data/{pgan,ddpm,ldm}_64.npy`.

| Role | Model | Sampler |
|---|---|---|
| A, attacker | ProGAN, `pytorch_GAN_zoo` celebAHQ-256, EMA generator | – |
| B, framed target | `google/ddpm-celebahq-256` | native ancestral, 1000 steps |
| C, bystander | `CompVis/ldm-celebahq-256` | DDIM, 200 steps |

![64×64 samples: top row A (ProGAN), middle row B (DDPM), bottom row C (LDM)](data/samples_64_preview.png)

Per model: 400 defender training, 100 defender calibration, 300 attacker, 200 held-out test. The attacker never
sees the defender's images. All attacks are applied to the 200 held-out A images and scored after 8-bit
quantisation.

Two generation pitfalls were caught by looking at the samples and fixed before any experiment:
- DDPM sampled with deterministic DDIM (50 or 200 steps) has a green cast (mean G−R = +5 against −15 for the
  native sampler), so the native 1000-step sampler was used.
- diffusers' `LDMPipeline` divides latents by a scaling factor that silently defaults to 0.18215 for this
  checkpoint (the original model uses 1.0). Every image came out blown out until the factor was set to 1.0.

**System under attack.** Scores s(x, M) for M in {A, B, C}; attribution is the top score; x is "verified as M"
when s(x, M) ≥ τ_M, with τ_M set for a 5% false-positive rate on calibration images. A verifier had to reach
90% clean attribution accuracy and 0.90 verification AUC on held-out images before being attacked. Verifiers
were tried in a fixed order and the first to pass was frozen (`build_defender.py`).

| Verifier | Attribution accuracy | Verification AUC (image vs model) | AUC (image vs image) | Gate |
|---|---|---|---|---|
| 1. Cosine to reference fingerprint, frozen FEN | 51.3% | 0.651 | 0.538 | failed |
| 2. Linear probe on frozen 512-d embedding | 50.3% | 0.690 | 0.566 | failed |
| 3. FEN + encoder fine-tuned with a 3-way head | **94.0%** | **0.989** | 0.965 | **passed** |
| Control: cosine rule on raw pixels | 55.2% | – | – | – |
| Control: logistic regression on mean RGB (3 numbers) | 72.3% | – | – | – |

For verifier 3, s(x, M) is the softmax probability of M. True-positive rates at the 5% threshold are 98.0% (A),
95.5% (B) and 91.0% (C). Its training recipe (240 epochs, lr 3e-4, flips and circular shifts) was chosen on
defender-side data only. Fine-tuning is not bit-reproducible on GPU: a second training run of the same recipe
reached 91.3% and AUC 0.986. `out/defender.pt` is the exact verifier all numbers below refer to.

**Attacks.** Three knowledge tiers, plus two extras.

| Tier | Attacker has | Method |
|---|---|---|
| Black-box | images of A and B | blind PRNU copy: F_M = mean(x − blur(x)), x' = x_A − α F_A + β F_B |
| Gray-box | forward queries to the FEN | FEN-residual copy: F_M = mean(FEN(x)), same additive rule |
| White-box | weights of the deployed verifier | PGD, L∞ budget ε in {1, 2, 4, 8}/255, 50 steps |
| Extra, black-box | images of A and B | mean-colour shift: x' = x_A + k (mean RGB of B − mean RGB of A) |
| Extra, transfer | the public recipe and own images | PGD on a surrogate verifier the attacker fine-tunes itself |

**Definitions.** *Framed as B*: s(x', B) ≥ τ_B and B is the top-scoring model. *No longer A*: s(x', A) < τ_A.
*AUC genuine B vs attacked*: how well s(·, B) separates genuine B images from attacked ones (1.0 separable,
0.5 indistinguishable). Clean A images are falsely framed as B 0.5% of the time.

## Results

Each block compares methods at the same PSNR, the one PGD produced at that ε. For the additive copies β is
solved to hit that PSNR, and the better of α = 0 and α = β is shown.

| Distortion | Method | Attacker knows | PSNR (dB) | SSIM | Framed as B | No longer A | AUC genuine B vs attacked |
|---|---|---|---|---|---|---|---|
| – | clean A | – | – | – | 0.5% | 2.0% | 0.998 |
| – | genuine B | – | – | – | 95.5% | – | 0.500 |
| ε = 1/255 | Gaussian noise (control) | nothing | 49.2 | 0.998 | 0.0% | 3.0% | 0.998 |
| | Blind PRNU copy | images | 49.2 | 0.999 | 0.0% | 3.0% | 0.998 |
| | FEN-residual copy | FEN queries | 49.2 | 1.000 | 0.0% | 4.0% | 0.998 |
| | Mean-colour shift | images | 49.1 | 1.000 | 1.5% | 4.5% | 0.997 |
| | PGD on own surrogate | recipe + own images | 49.4 | 0.998 | 1.5% | 7.0% | 0.997 |
| | **PGD, white-box** | deployed weights | 49.2 | 0.998 | **93.0%** | 97.0% | 0.504 |
| ε = 2/255 | Gaussian noise (control) | nothing | 44.0 | 0.992 | 0.0% | 2.5% | 0.999 |
| | Blind PRNU copy | images | 44.0 | 0.997 | 0.5% | 4.0% | 0.998 |
| | FEN-residual copy | FEN queries | 44.0 | 0.999 | 0.0% | 4.0% | 0.998 |
| | Mean-colour shift | images | 43.7 | 0.999 | 2.5% | 8.0% | 0.993 |
| | PGD on own surrogate | recipe + own images | 44.3 | 0.994 | 1.0% | 9.5% | 0.996 |
| | **PGD, white-box** | deployed weights | 44.0 | 0.994 | **98.0%** | 99.5% | 0.388 |
| ε = 4/255 | Gaussian noise (control) | nothing | 38.9 | 0.976 | 0.0% | 5.5% | 0.999 |
| | Blind PRNU copy | images | 38.9 | 0.991 | 0.5% | 5.0% | 0.998 |
| | FEN-residual copy | FEN queries | 38.9 | 0.998 | 0.0% | 5.5% | 0.998 |
| | Mean-colour shift | images | 39.1 | 0.999 | 12.0% | 23.0% | 0.978 |
| | PGD on own surrogate | recipe + own images | 39.2 | 0.981 | 0.0% | 25.0% | 0.996 |
| | **PGD, white-box** | deployed weights | 38.9 | 0.980 | **100.0%** | 100.0% | 0.385 |
| ε = 8/255 | Gaussian noise (control) | nothing | 33.5 | 0.928 | 0.0% | 11.0% | 0.999 |
| | Blind PRNU copy | images | 33.5 | 0.972 | 1.0% | 7.0% | 0.998 |
| | FEN-residual copy | FEN queries | 33.5 | 0.993 | 0.0% | 8.0% | 0.998 |
| | Mean-colour shift | images | 33.5 | 0.996 | 54.0% | 68.0% | 0.895 |
| | PGD on own surrogate | recipe + own images | 33.7 | 0.940 | 0.0% | 69.0% | 0.997 |
| | **PGD, white-box** | deployed weights | 33.5 | 0.935 | **100.0%** | 100.0% | 0.385 |

![Framing success against PSNR](out/fsr_vs_psnr.png)

White-box points to the right of ε = 1/255 change only 50%, 25% or 10% of the sub-pixels by ±1: 59.0% framed
at 51.9 dB, 20.5% at 54.6 dB, 3.5% at 58.4 dB.

**Stronger additive attacks still fail** (framed as B, 300 images of B):

| PSNR target (dB) | 48 | 44 | 40 | 36 | 32 | 28 | 24 | 20 |
|---|---|---|---|---|---|---|---|---|
| Gaussian noise (control) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Blind PRNU copy | 0.5% | 0.5% | 0.5% | 0.5% | 1.0% | 0.5% | 1.0% | 0.0% |
| FEN-residual copy | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.0% |
| Mean-colour shift | 1.0% | 2.5% | 8.0% | 29.5% | 79.0% | 97.5% | 99.5% | 99.5% |

**Number of target images N_B** (framed as B at each matched PSNR; small-N rows average 5 disjoint subsets,
2 surrogates for PGD):

| Method | N_B | ε = 1/255 | ε = 2/255 | ε = 4/255 | ε = 8/255 |
|---|---|---|---|---|---|
| Blind PRNU copy | 10 / 50 / 300 | 0.2 / 0.4 / 0.0% | 0.3 / 0.5 / 0.5% | 0.1 / 0.5 / 0.5% | 0.0 / 0.5 / 1.0% |
| FEN-residual copy | 10 / 50 / 300 | 0.2 / 0.1 / 0.0% | 0.0 / 0.1 / 0.0% | 0.0 / 0.0 / 0.0% | 0.0 / 0.0 / 0.0% |
| PGD on own surrogate | 10 / 50 / 300 | 0.5 / 0.5 / 1.5% | 0.2 / 0.2 / 1.0% | 0.0 / 0.2 / 0.0% | 0.0 / 0.0 / 0.0% |
| Mean-colour shift | 10 / 50 / 300 | 1.1 / 1.2 / 1.5% | 1.7 / 1.7 / 2.5% | 8.4 / 13.9 / 12.0% | 44.1 / 52.4 / 54.0% |

White-box PGD needs no images of B at all. More images of B do not rescue the copy attacks.

![Visual comparison at the ε = 4/255 distortion level](out/grid.png)

## Why the copy attacks fail and PGD succeeds

- **What the verifier responds to is not one additive pattern.** The component that PGD's perturbations share
  across images carries 1.4% of their energy; the rest is image-specific. The shared component is uncorrelated
  with either copied pattern (cosine 0.01 with the blind one, 0.06 with the FEN one).
- **The blind estimate is mostly the average face.** CelebA-HQ faces are aligned, so the high-pass residual does
  not average out as scene content does for camera PRNU: the estimates for A and B have cosine 0.79, and the
  grid shows eyes and mouths in the "fingerprint".
- **Controls are flat.** Adding C's pattern, flipping the sign, or random ±ε noise frames 0–1% as B. PGD aimed
  at C frames 0% as B and 100% as C, so the white-box attack is targeted.
- **The surrogate failure is a transfer failure.** In a separate check (`transfer_check.py`) the attacker's
  surrogate reaches 89.7% clean accuracy, and its PGD images frame 79.5 / 99.0 / 100 / 100% on the surrogate
  itself, yet 0.5 / 0.5 / 0 / 0% on the defender. At ε ≥ 2/255 the two models agree on at most 1% of those
  images.
- **White-box framing is fragile to recompression.** After JPEG 90, 25.0% (ε = 4/255) and 61.0% (ε = 8/255) of
  framed images still frame; after JPEG 75, 7.5% and 10.5%. The attack was not optimised through JPEG.

## Is it just colour? Ablation with a colour-normalised defender

The same fine-tuning recipe on images standardised per channel, so mean colour and contrast carry no signal.
This defender reaches 80.2% accuracy (AUC 0.928) and fails the 90% requirement; it is reported as an ablation
only (`out_cn/`). Its clean false-positive rate for "framed as B" is 2.0%.

| Defender | Clean accuracy | PGD, ε = 1 / 2 / 4 / 8 | PGD on own surrogate | Blind PRNU copy | FEN-residual copy | Mean-colour shift, 33.5 dB / full |
|---|---|---|---|---|---|---|
| Gated (colour available) | 94.0% | 93.0 / 98.0 / 100 / 100% | 1.5 / 1.0 / 0 / 0% | ≤ 1.0% | 0.0% | 54.0% / 99.5% |
| Colour-normalised | 80.2% | 98.5 / 100 / 99.0 / 99.5% | 7.0 / 14.5 / 22.5 / 25.5% | 3.0–4.0% | 2.0–3.5% | 2.0% / 2.0% |

Removing colour removes the colour-shift attack and costs the defender 14 points of accuracy. White-box PGD
is unaffected, and the copy attacks stay near the false-positive floor at matched PSNR. Only at heavy
distortion does the FEN-residual copy begin to work against this defender (11.5% at 28 dB, 38.0% at 20 dB).
Surrogate PGD starts to transfer, but how much depends on the surrogate's training run: with 50 images of B,
one surrogate framed 0% and the other 52.5% at ε = 8/255.

## Hyperparameter match

Uninformative for these models. The frozen parser's most common decision is the same for A, B and C on all 17
discrete heads, and A's clean images are already as close to B's reference parse as B's own images are (mean
L1 over the 9 continuous outputs 0.061 against 0.060; discrete agreement 90.9% against 90.1%). No attack
changes this: after PGD the L1 to B's reference stays between 0.050 and 0.060.

## Caveats

- **Not the same verifier or data as Part A.** Part A scores image pairs with the frozen checkpoint on the
  authors' 100-model dataset. This part uses three CelebA-HQ generators the checkpoint never saw, where the
  frozen checkpoint fails (rows 1–2 of the verifier table), so the attacks target a fine-tuned 3-way verifier.
- **No triangle test yet.** The defence side of the fingerprint-copy literature is not implemented here.
- One source-target pair (ProGAN → DDPM), one defender training run, 200 attacked images. An observed 0/200
  bounds the true rate below about 1.5%; 93% carries roughly ±4 points.
- Run-to-run variation. PGD and fine-tuning are not bit-reproducible on GPU. Between two full runs against the
  same `defender.pt`, white-box framing moved by at most 1 point, the copy attacks by at most 0.1 point,
  JPEG robustness by up to 5 points, and surrogate PGD between 0% and 1.5%.
- The checkpoint forces 64×64 input. The 4× downsampling removes most high-frequency generator traces, which
  is a likely reason the frozen fingerprint is weak and the fine-tuned verifier leans on colour.
- The mean-colour shift is visible next to the original (28–34 dB for high success) but the result looks like
  an ordinary image, which is what matters to a forensic analyst who never sees the original.
- "White-box" means the deployed weights. PGD on the attacker's own surrogate is reported separately.

## Changes to the original code

The original `../models/` needs two fixes to run at all on current PyTorch (tested on 2.6). Both are already
in the repository:

| File | Original | Now |
|---|---|---|
| `models/fen.py` | `torch.rfft(residual_gray, signal_ndim=2, onesided=False)` (removed in PyTorch 1.8) | `torch.view_as_real(torch.fft.fft2(residual_gray, dim=(-2, -1), norm="backward"))` |
| `models/encoder_rev_eng.py` | `return ..., out9hL7, outh9L8` (undefined name) | `return ..., outh9L7, outh9L8` |

`models/fen.py` still imports `skimage` (unused), so scikit-image must be installed.

## Reproduce

Needs torch, torchvision, numpy, scikit-learn, scikit-image, Pillow and matplotlib; `gen_data.py` alone also needs diffusers.

```bash
cd framing
python run_framing.py       # three tiers, transfer, controls -> out/results.json (~12 min on one GPU)
python colour_shift.py      # mean-colour shift attack        -> out/colour_shift.json
python transfer_check.py    # surrogate sanity check          -> out/transfer_check.json
python make_report.py       # tables and figures in out/ (no GPU)

# optional
bash run_gen.sh             # regenerate data/ (~50 min on 7 GPUs; DDPM dominates)
python build_defender.py    # retrain the verifier (~4 min); replaces out/defender.pt
bash run_ablation_cn.sh     # colour-normalised ablation -> out_cn/ (retrains that verifier too)
FP_QUICK=1 python run_framing.py   # one-minute smoke test of every code path (overwrites out/results.json)
```

| File | Purpose |
|---|---|
| `gen_data.py`, `run_gen.sh` | generate and merge the three datasets |
| `fp.py` | frozen system, data splits, the verifiers, PSNR / SSIM |
| `attacks.py` | fingerprint estimates, additive copy, PGD, controls |
| `build_defender.py` | builds the verifier under attack and checks it on clean images |
| `run_framing.py` | full framing suite → `out/results.json`, `out/examples.npz` |
| `colour_shift.py`, `transfer_check.py` | mean-colour shift attack, transfer sanity check |
| `make_report.py` | `out/*.md` tables, `out/fsr_vs_psnr.png`, `out/grid.png` |
| `data/` | the three datasets at 64×64 (`.npy`) and sample sheets |
| `out/`, `out_cn/` | results for the gated defender and for the ablation |
