"""Run the three framing tiers and their controls against the gated system.

Reads out/defender.pt (the verifier that passed the gate in build_defender.py), writes out/results.json and
out/examples.npz. Every attacked image is 8-bit quantised before it is scored.

Roles
  defender : built the verifier from SPLIT["ref"] and calibrated its thresholds on SPLIT["cal"].
  attacker : owns model A, has SPLIT["atk"] of every model (N_B images of the target B), never sees the
             defender's images. Attacks the A-images in SPLIT["test"].

Knowledge tiers for framing A's images as B
  black-box : images only                      -> blind PRNU-style additive copy
  gray-box  : forward queries to the FEN       -> FEN-residual additive copy
  white-box : weights of the deployed verifier -> PGD
  transfer  : (extra) PGD on a surrogate the attacker builds with the public recipe from its own images
"""
import json
import os
import time

import numpy as np
import torch

import attacks as atk
import fp

A, B, C = fp.A, fp.B, fp.C
EPS = [1, 2, 4, 8]                       # white-box L_inf budgets, in 1/255
N_B = [10, 50, 300]                      # images of the target model available to the attacker
REPS = {10: 5, 50: 5, 300: 1}            # disjoint target subsets averaged in the small-N settings
SUR_REPS = {10: 2, 50: 2, 300: 1}      # surrogates built per N_B for the transfer attack
PSNR_GRID = [48, 44, 40, 36, 32, 28, 24, 20]
METHOD = {"black-box": "blind PRNU copy", "gray-box": "FEN-residual copy", "white-box": "PGD",
          "transfer": "PGD on own surrogate"}


class Evaluator:
    """Scores attacked images against the defender's verifier and the frozen model parser."""

    def __init__(self, system, dfd, x_clean, test, ref):
        self.sys, self.dfd, self.x = system, dfd, x_clean
        self.genuine_b = dfd.scores_nograd(test[B])[:, B]
        cont, disc = zip(*(system.batched(system.parse, r) for r in ref))
        self.ref_disc = torch.stack([d.mode(0).values for d in disc])     # (3, 17) reference parse per model
        self.ref_cont = torch.stack([c.mean(0) for c in cont])            # (3, 9)
        self.differ = self.ref_disc[A] != self.ref_disc[B]

    @torch.no_grad()
    def __call__(self, x_adv, quality=True):
        s, tau = self.dfd.scores_nograd(x_adv), self.dfd.tau
        ver, top = s >= tau, s.argmax(1)
        cont, disc = self.sys.batched(self.sys.parse, x_adv)
        mean = lambda t: float(t.float().mean())                          # noqa: E731
        r = {
            "s_A": mean(s[:, A]), "s_B": mean(s[:, B]), "s_C": mean(s[:, C]),
            "not_A": mean(~ver[:, A]),                                    # no longer verified as A
            "framed_B": mean(ver[:, B] & (top == B)),                     # verified as B and attributed to B
            "framed_C": mean(ver[:, C] & (top == C)),
            "attributed": [mean(top == m) for m in range(3)],
            "auc_genuineB_vs_adv": fp.auc(self.genuine_b, s[:, B]),       # 1 = separable, 0.5 = indistinguishable
            "parse_match_A": mean(disc == self.ref_disc[A]),
            "parse_match_B": mean(disc == self.ref_disc[B]),
            "parse_match_B_differing": (mean(disc[:, self.differ] == self.ref_disc[B][self.differ])
                                        if bool(self.differ.any()) else None),
            "parse_l1_A": mean((cont - self.ref_cont[A]).abs()),
            "parse_l1_B": mean((cont - self.ref_cont[B]).abs()),
        }
        if quality:
            r.update(psnr=mean(fp.psnr(x_adv, self.x)), ssim=mean(fp.ssim(x_adv, self.x)),
                     linf=float((x_adv - self.x).abs().max() * 255))
        return r


def average(records):
    """Average the numeric fields of equally-keyed records (over target-image subsets)."""
    out = {}
    for k, v in records[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(np.mean([r[k] for r in records]))
        elif isinstance(v, list):
            out[k] = np.mean([r[k] for r in records], 0).tolist()
        else:
            out[k] = v
    out["reps"] = len(records)
    out["framed_B_std"] = float(np.std([r["framed_B"] for r in records]))
    return out


def pgd(verifier, x, eps255, objective, chunk=200, mask=None):
    return torch.cat([atk.pgd(verifier, x[i:i + chunk], eps255 / 255, objective,
                              mask=None if mask is None else mask[i:i + chunk]) for i in range(0, len(x), chunk)])


def main():
    global PSNR_GRID, REPS, SUR_REPS
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    quick = bool(os.environ.get("FP_QUICK"))                    # tiny smoke test of every code path (CPU-friendly)
    if quick:
        PSNR_GRID, REPS, SUR_REPS = [40, 28], {10: 2, 50: 1, 300: 1}, {10: 1, 50: 1, 300: 1}
        fp.FinetunedVerifier.EPOCHS = 3
    with open(os.path.join(fp.OUT, "defender.json")) as fh:
        rung = json.load(fh)["rung"]
    assert rung, "no verifier passed the gate in build_defender.py"
    system = fp.System(dev)
    data = fp.load_data(dev)
    ref, pool, test = (data[:, fp.SPLIT[k]] for k in ("ref", "atk", "test"))
    dfd = fp.load_verifier(system, os.path.join(fp.OUT, "defender.pt"))
    x = test[A][:16] if quick else test[A]
    ev = Evaluator(system, dfd, x, test, ref)
    recs, keep = [], {}

    def add(tier, method, x_adv=None, rec=None, **params):
        r = {"tier": tier, "method": method, **params, **(ev(x_adv) if rec is None else rec)}
        recs.append(r)
        p = " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items())
        q = f"PSNR {r['psnr']:5.1f} SSIM {r['ssim']:.3f} " if "psnr" in r else " " * 23
        print(f"{tier:10s} {method:30s} {p:42s} {q}notA {r['not_A']:.3f} framedB {r['framed_B']:.3f} "
              f"s_A {r['s_A']:+.3f} s_B {r['s_B']:+.3f} AUC {r['auc_genuineB_vs_adv']:.3f}", flush=True)
        return r

    def target_images(n, rep, model=B):
        return pool[model][rep * n:(rep + 1) * n]

    def surrogate(n, rep):
        """The attacker's own verifier: same public recipe as the defender's, built from the attacker's images."""
        kw = {"seed": 100 + rep} if rung.startswith("finetune") else {}
        return fp.build_verifier(rung, system, [pool[A], target_images(n, rep), pool[C]], **kw)

    # ------------------------------------------------------------------ references
    add("reference", "clean A", x)
    add("reference", "genuine B", rec=ev(test[B], quality=False))
    add("reference", "genuine C", rec=ev(test[C], quality=False))

    # ------------------------------------------------------------------ white-box PGD on the deployed verifier
    matched = {}
    for e in EPS:
        keep["white-box", e] = xa = pgd(dfd, x, e, atk.obj_frame(B))
        matched[e] = add("white-box", METHOD["white-box"], xa, eps=e)["psnr"]
    for frac in (0.5, 0.25, 0.1):                                # how little is enough? eps = 1/255 on a pixel subset
        g = torch.Generator(device=dev).manual_seed(1)
        mask = (torch.rand(x.shape, generator=g, device=dev) < frac).float()
        add("white-box-sparse", "PGD on a random pixel subset", pgd(dfd, x, 1, atk.obj_frame(B), mask=mask),
            eps=1, frac=frac)
    for e in EPS:
        add("control", "PGD toward C (wrong target)", pgd(dfd, x, e, atk.obj_frame(C)), eps=e)
        add("control", "random sign noise", atk.sign_noise(x, e / 255), eps=e)
    for e in (4, 8):
        for q in (90, 75):
            add("robustness", f"PGD then JPEG {q}", atk.jpeg(keep["white-box", e], q), eps=e)

    # ------------------------------------------------------------------ transfer: PGD on the attacker's surrogate
    for n in N_B:
        runs = {e: [] for e in EPS}
        for k in range(SUR_REPS[n]):
            sur = surrogate(n, k)
            for e in EPS:
                xa = pgd(sur, x, e, atk.obj_frame(B))
                runs[e].append(ev(xa))
                if n == 300:
                    keep["transfer", e] = xa
        for e in EPS:
            add("transfer", METHOD["transfer"], rec=average(runs[e]), eps=e, n_b=n)

    # PSNR levels for the additive tiers: exactly the PSNR each PGD budget produced, plus a wide grid
    targets = [(e, matched[e]) for e in EPS] + [(None, float(p)) for p in PSNR_GRID]

    def at_psnr(direction, target_db):
        scale = atk.scale_for_psnr(lambda s: atk.additive(x, direction, s), x, target_db)
        return atk.additive(x, direction, scale), scale

    # ------------------------------------------------------------------ additive copy tiers
    estimators = {"black-box": atk.fingerprint_blind, "gray-box": lambda imgs: atk.fingerprint_fen(dfd, imgs)}
    fingerprints = {}
    for tier, est in estimators.items():
        f_a, f_c = est(pool[A]), est(pool[C])
        fingerprints[tier] = {"A": f_a, "B": est(pool[B]), "C": f_c}
        for n in N_B:
            for policy in ("copy", "swap"):                       # alpha = 0   /   alpha = beta
                for e, p in (targets if n == 300 else targets[:len(EPS)]):
                    rs = []
                    for k in range(REPS[n]):
                        f_b = est(target_images(n, k))
                        xa, beta = at_psnr(f_b - f_a if policy == "swap" else f_b, p)
                        rs.append({**ev(xa), "beta": beta, "alpha": beta if policy == "swap" else 0.0})
                        if n == 300 and e is not None:
                            keep[tier, policy, e] = xa
                    add(tier, METHOD[tier], rec=average(rs), policy=policy, n_b=n, target_psnr=p, matched_eps=e)
        for e, p in targets[:len(EPS)]:
            f_b = fingerprints[tier]["B"]
            add("control", f"{METHOD[tier]} of C (wrong target)", at_psnr(f_c - f_a, p)[0], matched_eps=e)
            add("control", f"{METHOD[tier]}, sign flipped", at_psnr(f_a - f_b, p)[0], matched_eps=e)

    # ------------------------------------------------------------------ noise control at the same PSNR levels
    for e, p in targets:
        sigma = atk.scale_for_psnr(lambda s: atk.gaussian_noise(x, s), x, p)
        add("control", "Gaussian noise", atk.gaussian_noise(x, sigma), target_psnr=p, matched_eps=e)

    # ------------------------------------------------------------------ diagnostics: what do the perturbations share?
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))   # noqa: E731
    rms255 = lambda t: float(t.pow(2).mean().sqrt() * 255)                                               # noqa: E731
    d_pgd = (keep["white-box", 4] - x).mean(0, keepdim=True)
    d_blind = fingerprints["black-box"]["B"] - fingerprints["black-box"]["A"]
    d_gray = fingerprints["gray-box"]["B"] - fingerprints["gray-box"]["A"]
    per_image = (keep["white-box", 4] - x).flatten(1)
    diag = {
        "rms_255_blind_fingerprint": {k: rms255(v) for k, v in fingerprints["black-box"].items()},
        "rms_255_fen_fingerprint": {k: rms255(v) for k, v in fingerprints["gray-box"].items()},
        "cos_blind_A_vs_B": cos(fingerprints["black-box"]["A"], fingerprints["black-box"]["B"]),
        "cos_fen_A_vs_B": cos(fingerprints["gray-box"]["A"], fingerprints["gray-box"]["B"]),
        "cos_blind_swap_vs_fen_swap": cos(d_blind, d_gray),
        "cos_mean_pgd_vs_blind_swap": cos(d_pgd, d_blind),
        "cos_mean_pgd_vs_fen_swap": cos(d_pgd, d_gray),
        "pgd_shared_energy_fraction": float(d_pgd.pow(2).sum() / per_image.pow(2).sum(1).mean()),
    }
    print("diagnostics:", json.dumps(diag, indent=1))

    # ------------------------------------------------------------------ save
    meta = {
        "rung": rung, "verifier": dfd.name, "tau": dfd.tau.tolist(), "fpr_target": fp.FPR,
        "n_attacked": len(x), "eps": EPS, "pgd_psnr": matched, "n_b": N_B, "pgd_steps": 50,
        "parse_heads_differing_A_vs_B": int(ev.differ.sum()), "diagnostics": diag,
        "seconds": round(time.time() - t0),
    }
    with open(os.path.join(fp.OUT, "results.json"), "w") as fh:
        json.dump({"meta": meta, "records": recs}, fh, indent=1)
    u8 = lambda t: (t[:12].permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)            # noqa: E731
    ex = {"clean": u8(x), "genuine_B": u8(test[B])}
    for key, val in keep.items():
        ex["|".join(str(k) for k in key)] = u8(val)
    for tier in fingerprints:
        for m, f in fingerprints[tier].items():
            ex[f"fingerprint|{tier}|{m}"] = f[0].cpu().numpy()
    np.savez_compressed(os.path.join(fp.OUT, "examples.npz"), **ex)
    print(f"done: {len(recs)} records in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
