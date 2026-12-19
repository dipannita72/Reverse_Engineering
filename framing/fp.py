"""Shared library for the framing experiments (part C): the frozen model-parsing system, data splits, the
verifier under attack, and image-quality metrics.

Needs only torch, torchvision, numpy, scikit-learn and Pillow. Images are float tensors in [0, 1], shape
(N, 3, 64, 64).
"""
import copy
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from models import encoder_rev_eng, fen  # noqa: E402  (the repo's own model definitions)

CKPT = os.path.join(REPO, "checkpoints", "11_model_set_1.pickle")
DATA = os.environ.get("FP_DATA", os.path.join(HERE, "data"))   # FP_DATA overrides, for dry runs only
OUT = os.environ.get("FP_OUT", os.path.join(HERE, "out"))
MEAN, STD = 0.6490, 0.1269                      # the system's input normalisation (reverse_eng_test.py)

MODELS = ["pgan", "ddpm", "ldm"]
NAMES = {"pgan": "A (PGAN)", "ddpm": "B (DDPM)", "ldm": "C (LDM)"}
A, B, C = 0, 1, 2                               # attacker's model, framed target, bystander

# Disjoint per-model index ranges. The defender never sees the attacker's images and vice versa.
SPLIT = {
    "ref": slice(0, 400),      # defender: reference fingerprints / verifier training
    "cal": slice(400, 500),    # defender: threshold calibration (and validation while tuning the recipe)
    "atk": slice(500, 800),    # attacker: fingerprint estimation and surrogate verifier
    "test": slice(800, 1000),  # held out: clean gate metrics, and the images that get attacked
}
FPR = 0.05                                      # operating point of the same-source verifier


def q8(x):
    """Clip to [0, 1] and round to 8-bit levels: every attacked image is scored only after this."""
    return torch.round(x.clamp(0, 1) * 255) / 255


def load_data(dev):
    """-> tensor (3 models, 1000, 3, 64, 64) in [0, 1]."""
    xs = [torch.from_numpy(np.load(os.path.join(DATA, f"{m}_64.npy"))).permute(0, 3, 1, 2).float().div(255)
          for m in MODELS]
    return torch.stack(xs).to(dev)


class System:
    """The pretrained fingerprint estimation network (FEN) + parsing encoder, frozen."""

    def __init__(self, dev):
        sd = torch.load(CKPT, map_location="cpu", weights_only=True)
        self.fen = fen.DnCNN().to(dev).eval()
        self.fen.load_state_dict(sd["state_dict_cnn"])
        self.enc = encoder_rev_eng.encoder(num_hidden=512).to(dev).eval()
        self.enc.load_state_dict(sd["state_dict_class"])
        for p in list(self.fen.parameters()) + list(self.enc.parameters()):
            p.requires_grad_(False)
        self.dev = dev

    def fingerprint(self, x01):
        """Images -> fingerprint (N, 3, 64, 64). Identical to the `residual` output of DnCNN.forward."""
        return self.fen.layers((x01 - MEAN) / STD)

    def embed(self, x01):
        """512-d encoder embedding (the layer every hyperparameter head hangs off)."""
        e = self.enc
        o = e.layer5(e.layer4(e.layer3(e.layer2(e.layer1(self.fingerprint(x01)))))).flatten(1)
        return e.relu(e.fc1(o))

    def parse(self, x01):
        """Model-parsing output: (9 continuous architecture params, 17 discrete decisions)."""
        outs = self.enc(self.fingerprint(x01))
        return outs[0], torch.stack([o.argmax(1) for o in outs[1:]], 1)

    @torch.no_grad()
    def batched(self, fn, x, bs=500):
        res = [fn(x[i:i + bs]) for i in range(0, len(x), bs)]
        if isinstance(res[0], tuple):
            return tuple(torch.cat(r) for r in zip(*res))
        return torch.cat(res)


class Verifier:
    """Same-source verifier and attributor over the known models.

    scores(x)   -> (N, n_models), the quantity that is thresholded. Attribution is argmax_M scores(x, M) and x is
                   "verified as M" when scores(x, M) >= tau_M.
    evidence(x) -> a differentiable, per-model monotone transform of the scores that gradient attacks climb.
    fingerprint(x) -> the fingerprint image the deployed system extracts (what a gray-box attacker can query).

    Built from the defender's images it is the system under attack; built from the attacker's images it is the
    attacker's surrogate. `refs` is a sequence with one image tensor per model (lengths may differ).
    """

    tau = None
    sys = None

    def evidence(self, x01):
        raise NotImplementedError

    def scores(self, x01):
        return self.evidence(x01)

    def fingerprint(self, x01):
        return self.sys.fingerprint(x01)

    def scores_nograd(self, x01):
        return self.sys.batched(self.scores, x01)

    def state(self):
        """Tensors that define this verifier (so the gated defender can be reloaded exactly)."""
        raise NotImplementedError

    def restore(self, state):
        for k, v in state.items():
            setattr(self, k, v.to(self.sys.dev))

    def calibrate(self, cal):
        """tau_M = the score that only FPR of the other models' calibration images reach against M."""
        n_models = len(cal)
        tau = []
        for m in range(n_models):
            imp = torch.cat([self.scores_nograd(cal[k])[:, m] for k in range(n_models) if k != m])
            tau.append(torch.quantile(imp, 1 - FPR))
        self.tau = torch.stack(tau)
        return self.tau


class CosineVerifier(Verifier):
    """Rung 1, the frozen system as released: s(x, M) = cos(f(x) - mu, Fbar_M - mu).

    f is the flattened FEN fingerprint, Fbar_M the mean fingerprint of M's reference images, mu the mean Fbar_M.
    """

    name = "cosine to reference fingerprint (frozen FEN)"

    def __init__(self, system, refs):
        self.sys = system
        fbar = torch.stack([system.batched(system.fingerprint, r).mean(0).flatten() for r in refs])
        self.mu = fbar.mean(0, keepdim=True)
        self.R = F.normalize(fbar - self.mu, dim=1)

    def state(self):
        return {"mu": self.mu, "R": self.R}

    def evidence(self, x01):
        f = self.sys.fingerprint(x01).flatten(1)
        return F.normalize(f - self.mu, dim=1) @ self.R.T


class ProbeVerifier(Verifier):
    """Rung 2: multinomial logistic regression on the frozen 512-d encoder embedding. s(x, M) = P(M | x)."""

    name = "linear probe on the frozen 512-d encoder embedding"

    def __init__(self, system, refs, C=1.0):
        from sklearn.linear_model import LogisticRegression
        self.sys = system
        e = torch.cat([system.batched(system.embed, r) for r in refs])
        y = torch.cat([torch.full((len(r),), i) for i, r in enumerate(refs)])
        self.m, self.s = e.mean(0, keepdim=True), e.std(0, keepdim=True).clamp_min(1e-6)
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
        clf.fit(((e - self.m) / self.s).cpu().numpy(), y.numpy())
        self.W = torch.tensor(clf.coef_, dtype=e.dtype, device=e.device)
        self.b = torch.tensor(clf.intercept_, dtype=e.dtype, device=e.device)

    def state(self):
        return {"m": self.m, "s": self.s, "W": self.W, "b": self.b}

    def evidence(self, x01):
        z = ((self.sys.embed(x01) - self.m) / self.s) @ self.W.T + self.b
        return z.log_softmax(1)

    def scores(self, x01):
        return self.evidence(x01).exp()


class FinetunedVerifier(Verifier):
    """Rung 3: the released FEN and encoder trunk fine-tuned end-to-end with a new n-way head (cross-entropy).

    This is how the paper itself builds attribution models: the FEN is trained jointly with a classifier on the
    models to be told apart. s(x, M) = P(M | x). `fingerprint` is the fine-tuned FEN's output.
    """

    name = "FEN + encoder fine-tuned end-to-end with a 3-way head"
    # Recipe chosen on defender-side data only (train on "ref", validate on "cal"); see README.md.
    EPOCHS, LR, WD, BS, SHIFT = 240, 3e-4, 1e-4, 64, 8

    def _fresh(self, n_models):
        self.fen, self.enc = copy.deepcopy(self.sys.fen), copy.deepcopy(self.sys.enc)
        self.head = torch.nn.Linear(512, n_models).to(self.sys.dev)

    def state(self):
        return {"fen": self.fen.state_dict(), "enc": self.enc.state_dict(), "head": self.head.state_dict()}

    def restore(self, state):
        self._fresh(state["head"]["weight"].shape[0])
        for name in ("fen", "enc", "head"):
            getattr(self, name).load_state_dict(state[name])
        self.fen.eval()
        self.enc.eval()

    def __init__(self, system, refs, seed=0, log=None):
        self.sys = system
        dev = system.dev
        g = torch.Generator(device="cpu").manual_seed(seed)
        torch.manual_seed(seed)
        self._fresh(len(refs))
        params = list(self.fen.parameters()) + list(self.enc.parameters()) + list(self.head.parameters())
        for p in params:
            p.requires_grad_(True)
        x = torch.cat(list(refs))
        y = torch.cat([torch.full((len(r),), i) for i, r in enumerate(refs)]).to(dev)
        w = (len(y) / (len(refs) * torch.bincount(y).float()))               # balance unequal class sizes
        opt = torch.optim.Adam(params, lr=self.LR, weight_decay=self.WD)
        steps = self.EPOCHS * math.ceil(len(x) / self.BS)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.LR, total_steps=steps, pct_start=0.1)
        for epoch in range(self.EPOCHS):
            self.fen.train()
            self.enc.train()
            perm = torch.randperm(len(x), generator=g).to(dev)
            for i in range(0, len(x), self.BS):
                idx = perm[i:i + self.BS]
                if len(idx) < 2:
                    continue
                xb = x[idx]
                flip = torch.rand(len(idx), generator=g).to(dev) < 0.5       # horizontal flip augmentation
                xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
                if self.SHIFT:                                               # random circular shift of the batch
                    dy, dx = torch.randint(-self.SHIFT, self.SHIFT + 1, (2,), generator=g).tolist()
                    xb = xb.roll((dy, dx), (2, 3))
                loss = F.cross_entropy(self._logits(xb, train=True), y[idx], weight=w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            if log:
                log(epoch, float(loss))
        self.fen.eval()
        self.enc.eval()
        for p in params:
            p.requires_grad_(False)

    def fingerprint(self, x01):
        return self.fen.layers((x01 - MEAN) / STD)

    def _logits(self, x01, train=False):
        e = self.enc
        o = e.layer5(e.layer4(e.layer3(e.layer2(e.layer1(self.fingerprint(x01)))))).flatten(1)
        if train:
            o = e.drop_out(o)
        return self.head(e.relu(e.fc1(o)))

    def evidence(self, x01):
        return self._logits(x01).log_softmax(1)

    def scores(self, x01):
        return self.evidence(x01).exp()


class ColourNormVerifier(FinetunedVerifier):
    """Ablation of rung 3: each image is standardised per channel before the FEN, so the global colour of an
    image (mean and contrast of each channel) carries no information for the verifier."""

    name = "fine-tuned FEN + encoder on per-channel standardised images (colour-normalised ablation)"

    def fingerprint(self, x01):
        m = x01.mean((2, 3), keepdim=True)
        s = x01.std((2, 3), keepdim=True).clamp_min(1e-3)
        return self.fen.layers(2.0 * (x01 - m) / s)          # 2.0 ~ the usual input scale after (x - MEAN) / STD


RUNGS = {"cosine": CosineVerifier, "probe": ProbeVerifier, "finetune": FinetunedVerifier,
         "finetune_cn": ColourNormVerifier}
# Pre-declared order in which build_defender.py tries verifiers; FP_LADDER overrides it for ablations only.
LADDER = os.environ.get("FP_LADDER", "cosine,probe,finetune").split(",")


def build_verifier(rung, system, refs, **kw):
    return RUNGS[rung](system, refs, **kw)


def save_verifier(verifier, rung, path):
    torch.save({"rung": rung, "tau": verifier.tau, "state": verifier.state()}, path)


def load_verifier(system, path):
    blob = torch.load(path, map_location=system.dev, weights_only=True)
    v = RUNGS[blob["rung"]].__new__(RUNGS[blob["rung"]])
    v.sys = system
    v.restore(blob["state"])
    v.tau = blob["tau"].to(system.dev)
    return v


def psnr(x, y):
    """Per-image PSNR in dB for images in [0, 1] (capped at 100 dB for identical images)."""
    mse = (x - y).pow(2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1 / mse)


def ssim(x, y, win=11, sigma=1.5):
    """Per-image SSIM (Gaussian window, standard constants), averaged over pixels and channels."""
    g = torch.arange(win, dtype=x.dtype, device=x.device) - win // 2
    g = torch.exp(-g.pow(2) / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :]).expand(3, 1, win, win).contiguous()
    conv = lambda t: F.conv2d(t, k, groups=3)                    # noqa: E731
    mx, my = conv(x), conv(y)
    vx, vy, cxy = conv(x * x) - mx * mx, conv(y * y) - my * my, conv(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return s.flatten(1).mean(1)


def auc(pos, neg):
    """ROC AUC of scores: P(pos > neg) + 0.5 P(tie)."""
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos.detach().cpu().numpy(), neg.detach().cpu().numpy()]))
