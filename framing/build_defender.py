"""Build the verifier that the framing attacks target, and check that it works on CLEAN images first.

Gate: clean 3-way attribution accuracy >= 0.90 and same-source verification AUC >= 0.90.
The verifiers in fp.LADDER are tried in their pre-declared order and the first that passes is frozen as the
system under attack. Writes out/defender.json (numbers for every rung tried, and the chosen rung) and
out/defender.pt (the frozen verifier, reloaded unchanged by run_framing.py).
"""
import json
import os

import torch
import torch.nn.functional as F

import fp

GATE_ACC, GATE_AUC = 0.90, 0.90
ENFORCE_GATE = not os.environ.get("FP_NO_GATE")  # ablations only: record pass/fail but attack the verifier anyway


def evaluate_rung(rung, system, ref, cal, test):
    n_models, n_test = len(test), test.shape[1]
    dfd = fp.build_verifier(rung, system, ref)
    tau = dfd.calibrate(cal)
    S = torch.stack([dfd.scores_nograd(test[m]) for m in range(n_models)])           # (true model, image, model)

    pred = S.argmax(2)
    confusion = [[int((pred[m] == k).sum()) for k in range(n_models)] for m in range(n_models)]
    acc = sum(confusion[m][m] for m in range(n_models)) / (n_models * n_test)

    per_model, genuine_all, impostor_all = {}, [], []
    for m in range(n_models):
        gen = S[m, :, m]
        imp = torch.cat([S[k, :, m] for k in range(n_models) if k != m])
        genuine_all.append(gen)
        impostor_all.append(imp)
        per_model[fp.MODELS[m]] = {
            "auc": fp.auc(gen, imp),
            "tau": float(tau[m]),
            "tpr_at_tau": float((gen >= tau[m]).float().mean()),
            "fpr_at_tau": float((imp >= tau[m]).float().mean()),
            "mean_genuine": float(gen.mean()),
            "mean_impostor": float(imp.mean()),
        }
    auc_ref = fp.auc(torch.cat(genuine_all), torch.cat(impostor_all))

    # image-vs-image same-source score: similarity of the two images' score vectors
    V = F.normalize(S.reshape(-1, n_models), dim=1)
    lab = torch.arange(n_models, device=V.device).repeat_interleave(n_test)
    iu = torch.triu_indices(len(V), len(V), 1, device=V.device)
    pair, same = (V @ V.T)[iu[0], iu[1]], lab[iu[0]] == lab[iu[1]]
    auc_pair = fp.auc(pair[same], pair[~same])

    return dfd, {
        "name": dfd.name,
        "passed": bool(acc >= GATE_ACC and auc_ref >= GATE_AUC),
        "attribution_accuracy": acc,
        "confusion_rows_true_cols_pred": confusion,
        "verification_auc_image_vs_reference": auc_ref,
        "verification_auc_image_vs_image": auc_pair,
        "per_model": per_model,
    }


def nearest_reference_accuracy(feat_ref, feat_test):
    """Centred-cosine nearest-reference rule on arbitrary features (used for the raw-pixel control)."""
    fbar = torch.stack([r.mean(0) for r in feat_ref])
    mu = fbar.mean(0, keepdim=True)
    R = F.normalize(fbar - mu, dim=1)
    correct = [(F.normalize(t - mu, dim=1) @ R.T).argmax(1) == m for m, t in enumerate(feat_test)]
    return float(torch.cat(correct).float().mean())


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    system = fp.System(dev)
    data = fp.load_data(dev)
    ref, cal, test = (data[:, fp.SPLIT[k]] for k in ("ref", "cal", "test"))
    n_models = len(fp.MODELS)

    os.makedirs(fp.OUT, exist_ok=True)
    rungs, chosen = {}, None
    for rung in fp.LADDER:
        if chosen is not None:
            break                                                    # first rung that passes is frozen
        dfd, r = evaluate_rung(rung, system, ref, cal, test)
        rungs[rung] = r
        print(f"\n[{rung}] {r['name']}")
        print(f"  clean attribution accuracy: {r['attribution_accuracy']:.4f}   confusion {r['confusion_rows_true_cols_pred']}")
        print(f"  verification AUC: image vs reference {r['verification_auc_image_vs_reference']:.4f} | "
              f"image vs image {r['verification_auc_image_vs_image']:.4f}")
        for m, d in r["per_model"].items():
            print(f"    {fp.NAMES[m]:10s} AUC {d['auc']:.4f}  tau {d['tau']:+.3f}  TPR@tau {d['tpr_at_tau']:.3f}  "
                  f"FPR@tau {d['fpr_at_tau']:.3f}")
        print("  gate:", "PASSED" if r["passed"] else "FAILED", "" if ENFORCE_GATE else "(not enforced: ablation)")
        if r["passed"] or not ENFORCE_GATE:
            chosen = rung
            fp.save_verifier(dfd, rung, os.path.join(fp.OUT, "defender.pt"))

    # control: the cosine rule on raw pixels (is it the fingerprint or the picture?)
    acc_pixels = nearest_reference_accuracy([r.flatten(1) for r in ref], [t.flatten(1) for t in test])

    # model parsing on clean images: reference parse per model and how stable it is
    parse = {}
    for m in range(n_models):
        c_ref, d_ref = system.batched(system.parse, ref[m])
        mode = d_ref.mode(0).values
        _, d_test = system.batched(system.parse, test[m])
        parse[fp.MODELS[m]] = {
            "discrete_ref": mode.tolist(),
            "continuous_ref": [round(v, 4) for v in c_ref.mean(0).tolist()],
            "self_agreement": float((d_test == mode).float().mean()),
        }
    ref_parse = torch.tensor([parse[m]["discrete_ref"] for m in fp.MODELS])
    differ = {f"{fp.MODELS[i]}_vs_{fp.MODELS[j]}": int((ref_parse[i] != ref_parse[j]).sum())
              for i in range(n_models) for j in range(i + 1, n_models)}

    out = {
        "rung": chosen,
        "gate": {"accuracy_threshold": GATE_ACC, "auc_threshold": GATE_AUC, "enforced": ENFORCE_GATE},
        "rungs": rungs,
        "raw_pixel_control_accuracy": acc_pixels,
        "parse": parse,
        "parse_heads_differing": differ,
        "n_test_per_model": test.shape[1],
        "fpr_target": fp.FPR,
    }
    with open(os.path.join(fp.OUT, "defender.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"\nraw-pixel control accuracy (cosine rule on pixels): {acc_pixels:.4f}")
    for m in fp.MODELS:
        print(f"  parse {fp.NAMES[m]:10s} {parse[m]['discrete_ref']}  self-agreement {parse[m]['self_agreement']:.3f}")
    print("discrete heads (of 17) whose reference parse differs:", differ)
    print("\nSYSTEM UNDER ATTACK:", chosen if chosen else "NONE - every rung failed the gate")


if __name__ == "__main__":
    main()
