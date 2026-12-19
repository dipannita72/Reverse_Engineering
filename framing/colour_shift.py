"""Black-box framing by copying the target's global colour: is the gated verifier reading colour?

1. How well does logistic regression on per-channel colour statistics alone attribute clean images?
2. Does matching A's per-channel colour statistics to B's (a blind, content-preserving colour transfer) frame
   the image as B?
3. The same mean-colour shift at partial strength, swept over the PSNR levels used for the other attacks, and
   with the target's mean colour estimated from only N_B images.

Reads out/defender.pt and out/results.json (for the PSNR levels); writes out/colour_shift.json and
out/colour_examples.npz.
"""
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import attacks as atk
import fp
from run_framing import N_B, PSNR_GRID, REPS, Evaluator

A, B = fp.A, fp.B


def colour_stats(x):
    """Per-channel mean and standard deviation of each image -> (N, 6)."""
    return torch.cat([x.mean((2, 3)), x.std((2, 3))], 1)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system = fp.System(dev)
    data = fp.load_data(dev)
    ref, pool, test = (data[:, fp.SPLIT[k]] for k in ("ref", "atk", "test"))
    dfd = fp.load_verifier(system, os.path.join(fp.OUT, "defender.pt"))
    out = {}

    # 1. attribution from colour statistics alone (trained on the defender's training images)
    n = len(fp.MODELS)
    y_tr = torch.arange(n).repeat_interleave(ref.shape[1]).numpy()
    y_te = torch.arange(n).repeat_interleave(test.shape[1]).numpy()
    for name, cols in (("mean_rgb", slice(0, 3)), ("mean_and_std_rgb", slice(0, 6))):
        f_tr = torch.cat([colour_stats(r) for r in ref])[:, cols].cpu().numpy()
        f_te = torch.cat([colour_stats(t) for t in test])[:, cols].cpu().numpy()
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(f_tr, y_tr)
        out[f"colour_only_accuracy_{name}"] = float(clf.score(f_te, y_te))

    # 2. blind colour transfer A -> B, using global statistics of the attacker's own images
    x = test[A]
    ev = Evaluator(system, dfd, x, test, ref)
    stats = lambda imgs: (imgs.mean((0, 2, 3), keepdim=True), imgs.std((0, 2, 3), keepdim=True))   # noqa: E731
    (m_a, s_a), (m_b, s_b) = stats(pool[A]), stats(pool[B])
    out["colour_transfer_mean_only"] = ev(fp.q8(x - m_a + m_b))
    out["colour_transfer_mean_and_std"] = ev(fp.q8((x - m_a) / s_a * s_b + m_b))
    out["clean"] = ev(x)

    # 3. partial mean-colour shift x' = x + k (mean_B - mean_A), k chosen to hit each PSNR level
    with open(os.path.join(fp.OUT, "results.json")) as fh:
        matched = json.load(fh)["meta"]["pgd_psnr"]
    levels = [(int(e), v) for e, v in matched.items()] + [(None, float(v)) for v in PSNR_GRID]

    def shift_to(mean_b, target_db):
        d = (mean_b - m_a).expand_as(x)
        k = atk.scale_for_psnr(lambda sc: atk.additive(x, d, sc), x, target_db)
        return atk.additive(x, d, k), k

    sweep, examples = [], {}
    for e, p in levels:
        xa, k = shift_to(m_b, p)
        sweep.append({"matched_eps": e, "target_psnr": p, "strength": k, **ev(xa)})
        examples[f"colour|{p:g}"] = (xa[:12].permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
    out["colour_shift_sweep"] = sweep
    out["mean_rgb_255"] = {"A": (m_a.flatten() * 255).tolist(), "B": (m_b.flatten() * 255).tolist()}
    np.savez_compressed(os.path.join(fp.OUT, "colour_examples.npz"), **examples)

    # the same shift when the target's mean colour comes from only N_B images (disjoint subsets, averaged)
    by_n = {}
    for n in N_B:
        by_n[n] = {}
        for e, p in levels[:len(matched)]:
            fr = [ev(shift_to(pool[B][r * n:(r + 1) * n].mean((0, 2, 3), keepdim=True), p)[0])["framed_B"]
                  for r in range(REPS[n])]
            by_n[n][e] = float(np.mean(fr))
    out["colour_shift_by_n_b"] = by_n

    with open(os.path.join(fp.OUT, "colour_shift.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("attribution accuracy from colour statistics alone:",
          {k: round(v, 4) for k, v in out.items() if k.startswith("colour_only")})
    rows = [(k, out[k]) for k in ("colour_transfer_mean_only", "colour_transfer_mean_and_std")]
    rows += [(f"colour shift, strength {r['strength']:.3f}", r) for r in out["colour_shift_sweep"]]
    for k, r in rows:
        print(f"{k:32s} PSNR {r['psnr']:.1f} SSIM {r['ssim']:.3f} framed as B {r['framed_B']:.3f} "
              f"no longer A {r['not_A']:.3f} mean score for B {r['s_B']:.3f}")


if __name__ == "__main__":
    main()
