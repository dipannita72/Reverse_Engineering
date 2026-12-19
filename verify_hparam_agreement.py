import argparse, csv, os, collections
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

preprocess = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.6490]*3, std=[0.1269]*3),
])

def model_of(p):
    return p.replace("\\", "/").split("/")[-2]

def norm_path(p, root):
    return os.path.join(root, p.replace("\\", "/"))

def discrete_vec(path, fen, pn, device, cache):
    if path in cache:
        return cache[path]
    with Image.open(path) as im:
        x = preprocess(im.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = pn(fen(x)[4])
    vec = np.array([p.argmax(dim=1).item() for p in pred[1:]])
    cache[path] = vec
    return vec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="results/clean_baseline_pairs.csv")
    ap.add_argument("--baseline", default="results/clean_baseline.csv")
    ap.add_argument("--data_root", default=".")
    ap.add_argument("--split", default="evaluation")
    ap.add_argument("--max_pairs", type=int, default=500)
    ap.add_argument("--select", choices=["fen", "pn"], default="fen")
    args = ap.parse_args()

    threshold = {("fen_score" if r["Method"] == "FEN residual" else "pn_score"): float(r["Threshold"])
                 for r in csv.DictReader(open(args.baseline))}
    col = "fen_score" if args.select == "fen" else "pn_score"
    t = threshold[col]

    rows = [r for r in csv.DictReader(open(args.pairs)) if r["split"] == args.split]
    colliding = [r for r in rows if r["label"] == "0" and float(r[col]) >= t]
    same_model = [r for r in rows if r["label"] == "1"]
    rng = np.random.default_rng(0)
    if len(colliding) > args.max_pairs:
        colliding = [colliding[i] for i in rng.choice(len(colliding), args.max_pairs, replace=False)]
    if len(same_model) > args.max_pairs:
        same_model = [same_model[i] for i in rng.choice(len(same_model), args.max_pairs, replace=False)]

    from check_weights import fen_model, pn_model, device
    fen_model.eval()
    pn_model.eval()
    cache = {}

    def agreement(pairs):
        s = []
        for r in pairs:
            va = discrete_vec(norm_path(r["image_a"], args.data_root), fen_model, pn_model, device, cache)
            vb = discrete_vec(norm_path(r["image_b"], args.data_root), fen_model, pn_model, device, cache)
            s.append(float(np.mean(va == vb)))
        return np.array(s)

    coll = agreement(colliding)
    same = agreement(same_model)
    print("collision defined by %s (threshold %.3f)" % (args.select, t))
    print("colliding different-model pairs (n=%d): %.1f%% agreement" % (len(coll), 100*coll.mean()))
    print("same-model pairs (n=%d): %.1f%% agreement" % (len(same), 100*same.mean()))

    full = collections.Counter()
    for r, s in zip(colliding, coll):
        if s == 1.0:
            full[tuple(sorted([model_of(r["image_a"]), model_of(r["image_b"])]))] += 1
    for pr, c in full.most_common(8):
        print("  %s and %s agree on all: %d" % (pr[0], pr[1], c))

if __name__ == "__main__":
    main()