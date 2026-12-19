"""Turn out/results.json (+ out/colour_shift.json) into tables and figures.

Writes summary_table.md, sweep_table.md, sample_table.md, controls_table.md, fsr_vs_psnr.png and grid.png to
out/. No GPU needed.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("FP_OUT", os.path.join(HERE, "out"))

# palette: three categorical slots that pass the colour-vision checks pairwise, plus neutral inks.
# Variants of one knowledge tier share its hue and differ by marker and line style.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
LABEL = {"black-box": "Black-box: blind PRNU copy", "gray-box": "Gray-box: FEN-residual copy",
         "white-box": "White-box: PGD on deployed weights", "transfer": "PGD on attacker's own surrogate",
         "colour": "Black-box: mean-colour shift"}
KNOW = {"black-box": "images only", "gray-box": "FEN forward queries", "white-box": "deployed weights",
        "transfer": "public recipe + own images", "colour": "images only"}


def load():
    with open(os.path.join(OUT, "results.json")) as fh:
        blob = json.load(fh)
    colour = None
    if os.path.exists(os.path.join(OUT, "colour_shift.json")):
        with open(os.path.join(OUT, "colour_shift.json")) as fh:
            colour = json.load(fh)
    return blob["meta"], blob["records"], colour


def sel(recs, **kw):
    return [r for r in recs if all(r.get(k) == v for k, v in kw.items())]


def best(rows):
    """Best additive policy (copy vs swap) for the attacker: most framed images, then highest score for B."""
    return max(rows, key=lambda r: (r["framed_B"], r["s_B"]))


def additive_curve(recs, tier, n_b=300):
    """One point per PSNR level, each with the better of the two alpha policies."""
    rows = sel(recs, tier=tier, n_b=n_b)
    levels = sorted({round(r["target_psnr"], 3) for r in rows}, reverse=True)
    return [best([r for r in rows if round(r["target_psnr"], 3) == p]) for p in levels]


def pct(v):
    return f"{100 * v:.1f}%"


# ------------------------------------------------------------------------------------------- tables
def summary_table(meta, recs, colour):
    """Every method at the PSNR that white-box PGD produced at each eps."""
    head = ("| Distortion level | Method | Attacker knows | PSNR (dB) | SSIM | Framed as B | No longer A | "
            "Mean score for B | AUC genuine B vs attacked | Parse L1 to B |")
    lines = [head, "|---|---|---|---|---|---|---|---|---|---|"]

    def row(level, method, know, r):
        ps, ss = (f"{r['psnr']:.1f}", f"{r['ssim']:.3f}") if r.get("psnr", 100) < 99 else ("–", "–")
        lines.append(f"| {level} | {method} | {know} | {ps} | {ss} | {pct(r['framed_B'])} | {pct(r['not_A'])} | "
                     f"{r['s_B']:.3f} | {r['auc_genuineB_vs_adv']:.3f} | {r['parse_l1_B']:.4f} |")

    row("reference", "clean A (no attack)", "–", sel(recs, method="clean A")[0])
    row("reference", "genuine B", "–", sel(recs, method="genuine B")[0])
    for e in meta["eps"]:
        level = f"eps = {e}/255"
        row(level, "Gaussian noise (control)", "nothing", sel(recs, method="Gaussian noise", matched_eps=e)[0])
        for tier in ("black-box", "gray-box"):
            r = best(sel(recs, tier=tier, n_b=300, matched_eps=e))
            row(level, f"{LABEL[tier].split(': ')[1]} ({r['policy']})", KNOW[tier], r)
        if colour:
            row(level, "mean-colour shift", KNOW["colour"], sel(colour["colour_shift_sweep"], matched_eps=e)[0])
        row(level, "PGD on own surrogate (transfer)", KNOW["transfer"], sel(recs, tier="transfer", n_b=300, eps=e)[0])
        row(level, "PGD (white-box)", KNOW["white-box"], sel(recs, tier="white-box", eps=e)[0])
    return write("summary_table.md", lines)


def sweep_table(meta, recs, colour):
    """Framing success of the black-box and gray-box attacks on a wide PSNR grid (N_B = 300)."""
    noise = sel(recs, method="Gaussian noise", matched_eps=None)
    levels = sorted({r["target_psnr"] for r in noise}, reverse=True)
    lines = ["| PSNR target (dB) | " + " | ".join(f"{p:g}" for p in levels) + " |", "|---|" + "---|" * len(levels)]
    rows = [("Gaussian noise (control)", lambda p: sel(noise, target_psnr=p)[0])]
    for tier in ("black-box", "gray-box"):
        rows.append((LABEL[tier].split(": ")[1],
                     lambda p, t=tier: best(sel(recs, tier=t, n_b=300, matched_eps=None, target_psnr=p))))
    if colour:
        rows.append(("Mean-colour shift", lambda p: sel(colour["colour_shift_sweep"], matched_eps=None, target_psnr=p)[0]))
    for name, get in rows:
        lines.append(f"| {name} | " + " | ".join(pct(get(p)["framed_B"]) for p in levels) + " |")
    return write("sweep_table.md", lines)


def sample_table(meta, recs, colour):
    """Framing success vs number of target images N_B, at every matched distortion level."""
    lines = ["| Method | N_B | " + " | ".join(f"eps = {e}/255" for e in meta["eps"]) + " |",
             "|---|---|" + "---|" * len(meta["eps"])]
    for tier in ("black-box", "gray-box", "transfer"):
        for n in meta["n_b"]:
            cells = []
            for e in meta["eps"]:
                rows = sel(recs, tier=tier, n_b=n, eps=e) if tier == "transfer" else sel(recs, tier=tier, n_b=n, matched_eps=e)
                cells.append(pct(best(rows)["framed_B"]))
            lines.append(f"| {LABEL[tier].split(': ')[-1]} | {n} | " + " | ".join(cells) + " |")
    if colour:
        for n in meta["n_b"]:
            cells = [pct(colour["colour_shift_by_n_b"][str(n)][str(e)]) for e in meta["eps"]]
            lines.append(f"| mean-colour shift | {n} | " + " | ".join(cells) + " |")
    return write("sample_table.md", lines)


def controls_table(meta, recs):
    """Specificity controls, sparse PGD, and robustness of the framed images to recompression."""
    lines = ["| Check | Setting | PSNR (dB) | Framed as B | Framed as C | No longer A |", "|---|---|---|---|---|---|"]
    for r in recs:
        if r["tier"] not in ("control", "robustness", "white-box-sparse") or r["method"] == "Gaussian noise":
            continue
        e = r.get("eps", r.get("matched_eps"))
        setting = f"eps = {e}/255" if "eps" in r else f"PSNR of eps = {e}/255"
        if "frac" in r:
            setting += f", {100 * r['frac']:.0f}% of sub-pixels"
        lines.append(f"| {r['method']} | {setting} | {r['psnr']:.1f} | {pct(r['framed_B'])} | {pct(r['framed_C'])} | "
                     f"{pct(r['not_A'])} |")
    return write("controls_table.md", lines)


def write(name, lines):
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(text)
    return text


# ------------------------------------------------------------------------------------------- plot
def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=10, length=3)


def plot(meta, recs, colour):
    """Framing success against PSNR for every tier."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    fig, ax = plt.subplots(figsize=(8.8, 6.0), facecolor=SURFACE)
    solid = dict(marker="o", markersize=8.5, markeredgecolor=SURFACE, markeredgewidth=2, linewidth=2,
                 solid_capstyle="round", solid_joinstyle="round")

    def hollow(color, marker):
        return dict(color=color, marker=marker, markersize=7, markerfacecolor=SURFACE, markeredgecolor=color,
                    markeredgewidth=2, linewidth=2, linestyle=(0, (1, 2)), dash_capstyle="round")

    by_psnr = lambda rows: sorted(rows, key=lambda r: -r["psnr"])                       # noqa: E731
    wb = by_psnr(sel(recs, tier="white-box") + sel(recs, tier="white-box-sparse"))
    floor = [
        ("Control: Gaussian noise", by_psnr(sel(recs, method="Gaussian noise")),
         {**solid, "color": MUTED, "markersize": 6.5, "linewidth": 1.5}),
        (LABEL["black-box"], additive_curve(recs, "black-box"), {**solid, "color": BLUE}),
        (LABEL["gray-box"], additive_curve(recs, "gray-box"), {**solid, "color": ORANGE, "markersize": 6.5}),
        (LABEL["transfer"], by_psnr(sel(recs, tier="transfer", n_b=300)), hollow(AQUA, "D")),
    ]
    series = list(floor)
    if colour:
        series.append((LABEL["colour"], by_psnr(colour["colour_shift_sweep"]), hollow(BLUE, "s")))
    series.append((LABEL["white-box"], wb, {**solid, "color": AQUA}))

    style(ax)
    for label, rows, kw in series:
        ax.plot([r["psnr"] for r in rows], [100 * r["framed_B"] for r in rows], label=label, **kw)
    ax.set_ylabel("Images framed as B (%)", color=INK2)
    ax.set_xlabel("PSNR of attacked image vs original (dB)   ·   higher = less visible", color=INK2)
    ax.set_ylim(-4, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Framing success: verified as B and attributed to B", loc="left", color=INK, fontsize=12, pad=10)

    for r in wb:                                                       # selective direct labels: the PGD budgets
        dense = "frac" not in r
        text = f"ε={r['eps']}/255" if dense else f"{100 * r['frac']:.0f}% of px"
        ax.annotate(text, (r["psnr"], 100 * r["framed_B"]), textcoords="offset points",
                    xytext=(0, 9) if dense else (9, -3), ha="center" if dense else "left", fontsize=8.5, color=INK2)
    worst = max(100 * r["framed_B"] for _, rows, _ in floor for r in rows)
    if worst <= 2:                                                     # the four series overlap on the floor: say so
        ax.annotate(f"PRNU copy, FEN-residual copy,\nsurrogate PGD and noise: all ≤ {worst:.1f}%",
                    (0.02, 0.075), xycoords="axes fraction", fontsize=8.5, color=INK2, linespacing=1.35)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9.5, labelcolor=INK2,
               bbox_to_anchor=(0.5, 0.0), columnspacing=2.2, handlelength=2.8)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(os.path.join(OUT, "fsr_vs_psnr.png"), dpi=170, facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- grid
def grid(meta, recs, colour, eps=4, rows=6, amp=32, colour_psnr=28):
    ex = np.load(os.path.join(OUT, "examples.npz"))
    f01 = lambda a: a[:rows].astype(np.float32) / 255                                   # noqa: E731
    clean = f01(ex["clean"])
    panels = [("Original\n(model A)", clean)]
    cols = []
    for tier in ("black-box", "gray-box"):
        r = best(sel(recs, tier=tier, n_b=300, matched_eps=eps))
        cols.append((LABEL[tier].split(": ")[1], r, f01(ex[f"{tier}|{r['policy']}|{eps}"])))
    cols.append((f"White-box PGD, ε={eps}/255", sel(recs, tier="white-box", eps=eps)[0], f01(ex[f"white-box|{eps}"])))
    for name, r, img in cols:
        panels.append((f"{name}\n{r['psnr']:.1f} dB · framed {pct(r['framed_B'])}", img))
        panels.append((f"difference\n×{amp}", np.clip(0.5 + amp * (img - clean), 0, 1)))
    path = os.path.join(OUT, "colour_examples.npz")
    if colour and os.path.exists(path):
        r = sel(colour["colour_shift_sweep"], target_psnr=float(colour_psnr))[0]
        img = f01(np.load(path)[f"colour|{colour_psnr:g}"])
        panels.append((f"Mean-colour shift\n{r['psnr']:.1f} dB · framed {pct(r['framed_B'])}", img))
    panels.append(("Genuine B\n(other images)", f01(ex["genuine_B"])))

    n = len(panels)
    fig, axes = plt.subplots(rows, n, figsize=(1.5 * n, 1.5 * rows + 0.6), facecolor=SURFACE)
    for j, (title, img) in enumerate(panels):
        for i in range(rows):
            ax = axes[i, j]
            ax.imshow(img[i], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[0, j].set_title(title, fontsize=7.4, color=INK, pad=6)
    fig.tight_layout(pad=0.4, h_pad=0.25, w_pad=0.25)
    fig.savefig(os.path.join(OUT, "grid.png"), dpi=170, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    meta, recs, colour = load()
    print(summary_table(meta, recs, colour))
    print(sweep_table(meta, recs, colour))
    print(sample_table(meta, recs, colour))
    print(controls_table(meta, recs))
    plot(meta, recs, colour)
    grid(meta, recs, colour)
    print("wrote summary_table.md, sweep_table.md, sample_table.md, controls_table.md, fsr_vs_psnr.png, grid.png to", OUT)
