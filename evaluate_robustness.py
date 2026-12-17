"""fixed benign image-processing benchmark for the 2021 dataset.
Run from the repository containing check_weights.py, data/, and results/.
"""
from pathlib import Path
from io import BytesIO
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
PAIR_CSV = RESULTS / 'clean_baseline_pairs.csv'
BASELINE_CSV = RESULTS / 'clean_baseline.csv'
OUTPUT_CSV = RESULTS / 'benign_robustness_results.csv'
PLOT_FILE = RESULTS / 'auc_vs_postprocessing.png'

CONDITIONS = [('jpeg', 90), ('jpeg', 75), ('jpeg', 50),
              ('resize', 256), ('resize', 128)]
METHODS = [('FEN residual', 'fen_score'), ('FEN + PN', 'pn_score')]

PREPROCESS = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.6490] * 3, std=[0.1269] * 3),
])


def process_image(image, operation, setting):
    if operation == 'jpeg':
        buffer = BytesIO()
        image.save(buffer, format='JPEG', quality=setting)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            output = decoded.convert('RGB')
        return output, True
    if operation == 'resize':
        if max(image.size) <= setting:
            return image, False
        output = image.copy()
        output.thumbnail((setting, setting), Image.Resampling.LANCZOS)
        return output, True
    raise ValueError(f'Unknown operation: {operation}')


def cosine(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def evaluate_condition(operation, setting, image_paths, pairs, fen_model,
                       pn_model, device, clean_thresholds):
    features = {}
    changed_count = 0
    for path in tqdm(image_paths, desc=f'{operation} {setting}'):
        with Image.open(ROOT / path) as original:
            image, changed = process_image(original.convert('RGB'), operation, setting)
        changed_count += int(changed)
        x = PREPROCESS(image).unsqueeze(0).to(device)
        with torch.no_grad():
            fen_outputs = fen_model(x)
            predictions = pn_model(fen_outputs[4])
        residual = fen_outputs[4].cpu().numpy().reshape(-1)
        continuous = predictions[0].cpu().numpy().reshape(-1)
        discrete = np.array([p.argmax(dim=1).item() for p in predictions[1:]])
        if (not np.isfinite(residual).all() or not np.isfinite(continuous).all()
                or not torch.isfinite(torch.cat([p.flatten() for p in predictions])).all().item()):
            raise ValueError(f'Non-finite model output: {path}')
        features[path] = (residual, continuous, discrete)

    fen_scores = []
    pn_scores = []
    for pair in tqdm(pairs.itertuples(index=False), total=len(pairs), desc='Scoring fixed pairs'):
        a = features[pair.image_a]
        b = features[pair.image_b]
        fen_scores.append(cosine(a[0], b[0]))
        pn_scores.append((cosine(a[1], b[1]) + np.mean(a[2] == b[2])) / 2)

    output = pairs[['image_a', 'image_b', 'label']].copy()
    output['fen_score'] = fen_scores
    output['pn_score'] = pn_scores
    output.to_csv(RESULTS / f'pair_scores_{operation}_{setting}.csv', index=False)

    rows = []
    for method, column in METHODS:
        threshold = clean_thresholds[method]
        rows.append({
            'Operation': operation,
            'Setting': str(setting),
            'Method': method,
            'AUC': roc_auc_score(output['label'], output[column]),
            'Accuracy': accuracy_score(output['label'], output[column] >= threshold),
            'Threshold': threshold,
            'Evaluation_Pairs': len(output),
            'Images_In_Pairs': len(image_paths),
            'Images_Processed': changed_count,
        })
    return rows


def make_plot(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, operation, settings, xlabel in [
        (axes[0], 'jpeg', [90, 75, 50], 'JPEG quality (lower = stronger compression)'),
        (axes[1], 'resize', [256, 128], 'Maximum image side (pixels)'),
    ]:
        for method, _ in METHODS:
            original = results[(results.Operation == 'clean') & (results.Method == method)]
            y = [float(original.AUC.iloc[0])]
            for setting in settings:
                row = results[(results.Operation == operation) &
                              (results.Setting == str(setting)) &
                              (results.Method == method)]
                y.append(float(row.AUC.iloc[0]))
            ax.plot(range(len(y)), y, marker='o', linewidth=2, label=method)
        ax.set_xticks(range(len(settings) + 1), ['Original'] + [str(s) for s in settings])
        ax.set_ylim(0, 1.02)
        ax.axhline(0.5, linestyle='--', color='gray', linewidth=1, label='Chance')
        ax.set_ylabel('Same-source ROC-AUC')
        ax.set_xlabel(xlabel)
        ax.set_title('JPEG compression' if operation == 'jpeg' else 'Resolution cap')
        ax.grid(alpha=0.25)
    axes[0].legend(loc='lower left')
    fig.savefig(PLOT_FILE, dpi=300)
    plt.close(fig)


def main():
    os.chdir(ROOT)  # check_weights.py uses relative paths.
    baseline = pd.read_csv(BASELINE_CSV)
    all_pairs = pd.read_csv(PAIR_CSV)
    pairs = all_pairs.loc[all_pairs['split'] == 'evaluation'].copy()
    if pairs.empty or set(pairs['label']) != {0, 1}:
        raise ValueError('Evaluation pairs must contain both binary classes.')
    image_paths = sorted(set(pairs['image_a']) | set(pairs['image_b']))
    missing = [path for path in image_paths if not (ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} images missing; first: {missing[0]}')
    clean_thresholds = dict(zip(baseline['Method'], baseline['Threshold']))
    rows = []
    for method, column in METHODS:
        threshold = float(clean_thresholds[method])
        rows.append({
            'Operation': 'clean', 'Setting': 'original', 'Method': method,
            'AUC': roc_auc_score(pairs['label'], pairs[column]),
            'Accuracy': accuracy_score(pairs['label'], pairs[column] >= threshold),
            'Threshold': threshold, 'Evaluation_Pairs': len(pairs),
            'Images_In_Pairs': len(image_paths), 'Images_Processed': 0,
        })
    pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)

    from check_weights import fen_model, pn_model, device
    fen_model.eval()
    pn_model.eval()
    print(f'Fixed evaluation pairs: {len(pairs)}; unique images: {len(image_paths)}')
    for operation, setting in CONDITIONS:
        rows.extend(evaluate_condition(operation, setting, image_paths, pairs,
                                       fen_model, pn_model, device, clean_thresholds))
        results = pd.DataFrame(rows)
        results.to_csv(OUTPUT_CSV, index=False)
        print(results.tail(2).to_string(index=False))
    make_plot(pd.DataFrame(rows))
    print(f'\nSaved metrics: {OUTPUT_CSV}\nSaved plot: {PLOT_FILE}')


if __name__ == '__main__':
    main()
