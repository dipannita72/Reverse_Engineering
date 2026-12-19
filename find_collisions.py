import argparse, csv, collections

def model_of(path):
    return path.replace("\\", "/").split("/")[-2]

families = {
    "RSGAN": ["RSGAN_HALF", "RSGAN_QUAR", "RSGAN_REG", "RSGAN_RES_BOT",
              "RSGAN_RES_HALF", "RSGAN_RES_QUAR", "RSGAN_RES_REG"],
    "ADAGAN": ["ADAGAN_C", "ADAGAN_P"],
    "DAGAN": ["DAGAN_C", "DAGAN_P"],
    "CRGAN": ["CRGAN_C", "CRGAN_P", "ICRGAN_C", "ICRGAN_P"],
    "BIGGAN": ["BIGGAN_128", "BIGGAN_256", "BIGGAN_512"],
    "STYLEGAN": ["STYLEGAN", "STYLEGAN_2", "STYLEGAN_ADA", "MSG_STYLE_GAN"],
    "STARGAN": ["STARGAN", "STARGAN_2"],
    "FGAN": ["FGAN", "FGAN_KL", "FGAN_NEYMAN", "FGAN_PEARSON"],
    "BETAVAE": ["BETA_B", "BETA_H", "BETA_TCVAE"],
    "WGAN": ["WGAN", "WGANGP", "WGAN_DRA", "WGAN_WC"],
    "ADV_ATTACK": ["FGSM", "PGD", "DEEPFOOL"],
}
fam = {m: f for f, ms in families.items() for m in ms}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="results/clean_baseline_pairs.csv")
    ap.add_argument("--baseline", default="results/clean_baseline.csv")
    ap.add_argument("--split", default="evaluation")
    args = ap.parse_args()

    threshold = {}
    for r in csv.DictReader(open(args.baseline)):
        col = "fen_score" if r["Method"] == "FEN residual" else "pn_score"
        threshold[col] = float(r["Threshold"])

    rows = [r for r in csv.DictReader(open(args.pairs)) if r["split"] == args.split]
    neg = [r for r in rows if r["label"] == "0"]
    pos = [r for r in rows if r["label"] == "1"]
    print("different-model pairs:", len(neg), " same-model pairs:", len(pos))

    for name, col in [("FEN residual", "fen_score"), ("FEN+PN", "pn_score")]:
        t = threshold[col]
        linked = sum(1 for r in neg if float(r[col]) >= t)
        missed = sum(1 for r in pos if float(r[col]) < t)
        print("%s (threshold %.3f): %.1f%% linked, %.1f%% missed"
              % (name, t, 100*linked/len(neg), 100*missed/len(pos)))

    t = threshold["pn_score"]
    per = collections.defaultdict(lambda: [0, 0])
    for r in neg:
        hit = float(r["pn_score"]) >= t
        for m in (model_of(r["image_a"]), model_of(r["image_b"])):
            per[m][0] += hit
            per[m][1] += 1
    rates = sorted((v[0]/v[1], m) for m, v in per.items() if v[1] >= 15)
    print("per-model rate: %.0f%% (%s) to %.0f%% (%s)"
          % (100*rates[0][0], rates[0][1], 100*rates[-1][0], rates[-1][1]))

    same = lambda x, y: x in fam and y in fam and fam[x] == fam[y]
    sf = [r for r in neg if same(model_of(r["image_a"]), model_of(r["image_b"]))]
    cf = [r for r in neg if not same(model_of(r["image_a"]), model_of(r["image_b"]))]

    def rate(ps):
        c = sum(1 for r in ps if float(r["pn_score"]) >= t)
        return c, len(ps), (100*c/len(ps) if ps else 0)

    c, n, p = rate(sf)
    print("same family: %.0f%% (%d/%d)" % (p, c, n))
    c, n, p = rate(cf)
    print("cross family: %.0f%% (%d/%d)" % (p, c, n))

    byfam = collections.defaultdict(list)
    for r in sf:
        byfam[fam[model_of(r["image_a"])]].append(r)
    for f, ps in sorted(byfam.items(), key=lambda kv: -rate(kv[1])[2]):
        c, n, p = rate(ps)
        if n >= 5:
            print("  %s: %.0f%% (%d/%d)" % (f, p, c, n))

if __name__ == "__main__":
    main()