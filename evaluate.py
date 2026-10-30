"""Run SEAS on a labeled split (data_dir/<class>/<image>) and report accuracy, cost,
and for each class the rate at which images of other classes are assigned to it
(fallback decisions included), next to the target alpha_c."""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils import ImagePatchDataset, eval_transform
from models import load_model
from seas import SEAS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--calibration', default='calibration.json')
    p.add_argument('--alpha', type=float, default=0.07, help='target error rate, split evenly over classes')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--out', default=None, help='optional json with per-image results')
    args = p.parse_args()

    cal = json.load(open(args.calibration))
    classes, C = cal['classes'], len(cal['classes'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(args.checkpoint, cal['model'], C, cal['input_size'], device)
    seas = SEAS(model, cal['p1'], cal['p0'], args.alpha, cal['tau_bg'])

    resize = cal['input_size'] if cal['input_size'] != cal['patch_size'] else None
    ds = ImagePatchDataset(args.data_dir, eval_transform(resize), cal['patch_size'])
    if ds.classes != classes:
        raise ValueError(f'class folders {ds.classes} differ from calibration {classes}')

    rows = [(*seas(patches[0].to(device)), int(label))
            for patches, label in tqdm(DataLoader(ds, batch_size=1, num_workers=args.num_workers))]
    preds, ks, fallback, gts = map(np.array, zip(*rows))

    alpha_c = args.alpha / C
    print(f'{len(gts)} images  alpha={args.alpha}  alpha_c={alpha_c * 100:.2f}%  A={seas.A:.4f}')
    print(f'accuracy {(preds == gts).mean() * 100:.2f}  macro-F1 {f1_score(gts, preds, average="macro"):.4f}  '
          f'macro-recall {recall_score(gts, preds, average="macro"):.4f}')
    print(f'patches read per image {ks.mean():.3f}  fallback {fallback.mean() * 100:.2f}% '
          f'(accuracy without fallback {(preds[~fallback] == gts[~fallback]).mean() * 100:.2f})')
    print(f'{"class":<20}{"accuracy":>10}{"patches":>9}{"FP rate":>9}')
    for c in range(C):
        fpr = (preds[gts != c] == c).mean()
        flag = '  > alpha_c' if fpr > alpha_c else ''
        print(f'{classes[c]:<20}{(preds[gts == c] == c).mean() * 100:>10.2f}'
              f'{ks[gts == c].mean():>9.3f}{fpr * 100:>9.2f}{flag}')

    if args.out:
        with open(args.out, 'w') as f:
            json.dump([{'path': s[0], 'label': classes[g], 'pred': classes[q],
                        'patches_read': int(k), 'fallback': bool(b)}
                       for s, g, q, k, b in zip(ds.samples, gts, preds, ks, fallback)], f, indent=2)


if __name__ == '__main__':
    main()
