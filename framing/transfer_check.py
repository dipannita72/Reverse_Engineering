"""Sanity check for the transfer tier: is "0% framed" a transfer failure or an optimisation failure?

Builds one attacker surrogate (public recipe, attacker's 300 images per model), runs PGD on it, and scores
the same attacked images against BOTH the surrogate itself and the defender. Writes out/transfer_check.json.
"""
import json
import os

import torch

import attacks as atk
import fp
from run_framing import EPS, pgd

A, B = fp.A, fp.B


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system = fp.System(dev)
    data = fp.load_data(dev)
    cal, pool, test = (data[:, fp.SPLIT[k]] for k in ("cal", "atk", "test"))
    dfd = fp.load_verifier(system, os.path.join(fp.OUT, "defender.pt"))
    with open(os.path.join(fp.OUT, "defender.json")) as fh:
        rung = json.load(fh)["rung"]
    sur = fp.build_verifier(rung, system, [pool[m] for m in range(3)], seed=100)
    sur.calibrate(cal)                      # thresholds only so the surrogate can be scored the same way
    acc = lambda v: float(torch.cat([v.scores_nograd(test[m]).argmax(1) == m for m in range(3)]).float().mean())  # noqa: E731
    out = {"clean_accuracy": {"surrogate": acc(sur), "defender": acc(dfd)}, "pgd_on_surrogate": []}
    print("clean 3-way accuracy on held-out test:", out["clean_accuracy"])
    x = test[A]
    framed = lambda v, xa: float(((v.scores_nograd(xa)[:, B] >= v.tau[B]) & (v.scores_nograd(xa).argmax(1) == B)).float().mean())  # noqa: E731
    for e in EPS:
        xa = pgd(sur, x, e, atk.obj_frame(B))
        agree = float((sur.scores_nograd(xa).argmax(1) == dfd.scores_nograd(xa).argmax(1)).float().mean())
        r = {"eps": e, "framed_on_surrogate": framed(sur, xa), "framed_on_defender": framed(dfd, xa),
             "verdict_agreement": agree}
        out["pgd_on_surrogate"].append(r)
        print(r)
    with open(os.path.join(fp.OUT, "transfer_check.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
