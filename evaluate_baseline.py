
from pathlib import Path
from itertools import combinations

import random
import numpy as np
import pandas as pd
import torch

from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve, accuracy_score
from tqdm import tqdm

from check_weights import fen_model, pn_model, device



DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
IMAGES_PER_MODEL = 100
CALIBRATION_PER_MODEL = 20
POSITIVE_PAIRS_PER_MODEL = 100

rng = random.Random(SEED)

calibration_groups = {}
evaluation_groups = {}
features = {}




preprocess = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.6490] * 3,
        std=[0.1269] * 3
    )
])



print("\nPreparing dataset...")

for folder in sorted(DATA_DIR.iterdir()):

    if not folder.is_dir():
        continue

    if folder.name == "test_small":
        continue

    images = sorted([
        p for p in folder.rglob("*")
        if p.suffix.lower() in (
            ".png", ".jpg", ".jpeg", ".bmp"
        )
    ])

    if len(images) < IMAGES_PER_MODEL:
        continue

    selected = rng.sample(images, IMAGES_PER_MODEL)

    calibration_groups[folder.name] = (
        selected[:CALIBRATION_PER_MODEL]
    )

    evaluation_groups[folder.name] = (
        selected[CALIBRATION_PER_MODEL:]
    )

print("Number of models:", len(evaluation_groups))

print(
    "Calibration images:",
    sum(len(paths) for paths in calibration_groups.values())
)

print(
    "Evaluation images:",
    sum(len(paths) for paths in evaluation_groups.values())
)

if len(evaluation_groups) != 100:
    raise RuntimeError(
        f"Expected 100 generators, "
        f"found {len(evaluation_groups)}."
    )

all_images = [
    path
    for groups in [calibration_groups, evaluation_groups]
    for paths in groups.values()
    for path in paths
]

print("Total selected images:", len(all_images))



fen_model.eval()
pn_model.eval()

print("\nStarting pretrained inference...")

for image_path in tqdm(all_images, desc="Running inference"):

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        x = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():

        fen_outputs = fen_model(x)
        predictions = pn_model(fen_outputs[4])

    residual = (
        fen_outputs[4]
        .cpu()
        .numpy()
        .flatten()
    )

    continuous = (
        predictions[0]
        .cpu()
        .numpy()
        .flatten()
    )

    
    discrete = np.array([
        p.argmax(dim=1).item()
        for p in predictions[1:]
    ])

   
    if not np.isfinite(residual).all():
        raise ValueError(f"Invalid FEN output: {image_path}")

    if not np.isfinite(continuous).all():
        raise ValueError(f"Invalid PN output: {image_path}")

    features[image_path] = {
        "fen": residual,
        "continuous": continuous,
        "discrete": discrete
    }

print("\nInference completed for all selected images.")



def cosine_similarity(a, b):

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)



def compare_images(path_a, path_b):

    a = features[path_a]
    b = features[path_b]

    fen_score = cosine_similarity(
        a["fen"],
        b["fen"]
    )

    continuous_score = cosine_similarity(
        a["continuous"],
        b["continuous"]
    )

    discrete_score = np.mean(
        a["discrete"] == b["discrete"]
    )

    pn_score = (
        continuous_score + discrete_score
    ) / 2

    return fen_score, pn_score




def create_pairs(groups):

    pairs = []

    for model_name, paths in groups.items():

        candidates = list(combinations(paths, 2))

        selected = rng.sample(
            candidates,
            POSITIVE_PAIRS_PER_MODEL
        )

        for a, b in selected:
            pairs.append((a, b, 1))

    positive_count = len(pairs)

    models = list(groups.keys())

    negative_pairs = set()

    while len(negative_pairs) < positive_count:

        model_a, model_b = rng.sample(models, 2)

        a = rng.choice(groups[model_a])
        b = rng.choice(groups[model_b])

        pair = tuple(sorted([a, b]))

        negative_pairs.add(pair)

    for a, b in sorted(negative_pairs):
        pairs.append((a, b, 0))

    return pairs



def evaluate_pairs(pairs, split_name):

    records = []

    for a, b, label in tqdm(
        pairs,
        desc=f"Evaluating {split_name} pairs"
    ):

        fen_score, pn_score = compare_images(a, b)

        records.append({
            "split": split_name,
            "image_a": str(a),
            "image_b": str(b),
            "label": label,
            "fen_score": fen_score,
            "pn_score": pn_score
        })

    return pd.DataFrame(records)


print("\nCreating image pairs...")

calibration_pairs = create_pairs(calibration_groups)
evaluation_pairs = create_pairs(evaluation_groups)

print("Calibration pairs:", len(calibration_pairs))
print("Evaluation pairs:", len(evaluation_pairs))

calibration = evaluate_pairs(
    calibration_pairs,
    "calibration"
)

evaluation = evaluate_pairs(
    evaluation_pairs,
    "evaluation"
)


# AUC AND ACCURACY

results = []

for method, column in [
    ("FEN residual", "fen_score"),
    ("FEN + PN", "pn_score")
]:


    fpr, tpr, thresholds = roc_curve(
        calibration["label"],
        calibration[column]
    )

    valid = np.isfinite(thresholds)

    threshold = thresholds[valid][
        np.argmax((tpr - fpr)[valid])
    ]

    auc = roc_auc_score(
        evaluation["label"],
        evaluation[column]
    )

    predicted_labels = (
        evaluation[column] >= threshold
    ).astype(int)


    accuracy = accuracy_score(
        evaluation["label"],
        predicted_labels
    )

    results.append({
        "Method": method,
        "AUC": auc,
        "Accuracy": accuracy,
        "Threshold": threshold
    })



# SAVE RESULTS


results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "clean_baseline.csv",
    index=False
)

pd.concat(
    [calibration, evaluation],
    ignore_index=True
).to_csv(
    RESULTS_DIR / "clean_baseline_pairs.csv",
    index=False
)



# DISPLAY FINAL BASELINE TABLE

print("\n" + "=" * 60)
print("FINAL CLEAN BASELINE RESULTS")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nResults saved:")
print("results/clean_baseline.csv")
print("results/clean_baseline_pairs.csv")

print("\nBaseline evaluation completed successfully!")
