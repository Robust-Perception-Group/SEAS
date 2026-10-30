"""Classify images with SEAS. --input is an image file or a directory (searched recursively)."""
import argparse
import csv
import json
import sys

import torch
from tqdm import tqdm

from data_utils import eval_transform, list_files, load_patches
from models import load_model
from seas import SEAS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--calibration', default='calibration.json')
    p.add_argument('--alpha', type=float, default=0.07, help='target error rate, split evenly over classes')
    p.add_argument('--out', default='predictions.csv')
    args = p.parse_args()

    files = list_files(args.input)
    if not files:
        sys.exit(f'no images found at {args.input}')
    cal = json.load(open(args.calibration))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(args.checkpoint, cal['model'], len(cal['classes']), cal['input_size'], device)
    seas = SEAS(model, cal['p1'], cal['p0'], args.alpha, cal['tau_bg'])
    resize = cal['input_size'] if cal['input_size'] != cal['patch_size'] else None
    transform = eval_transform(resize)

    with open(args.out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'prediction', 'patches_read', 'fallback'])
        for path in tqdm(files):
            patches = load_patches(path, cal['patch_size'], transform).to(device)
            pred, k, fallback = seas(patches)
            writer.writerow([path, cal['classes'][pred], k, fallback])
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
