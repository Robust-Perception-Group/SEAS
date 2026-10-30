"""Count the vote confusion matrix R of the per-patch classifier over the active
patches of a calibration split (disjoint from training), derive p1 and p0 for
every class (Eqs. 1-2), and save them with the settings they were counted under."""
import argparse
import json
import math
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils import ImagePatchDataset, eval_transform
from models import load_model
from seas import calibrate, confusion, invalid_classes, patch_std, reading_order


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', required=True, help='calibration split, data_dir/<class>/<image>')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', default='calibration.json')
    p.add_argument('--tau_bg', type=float, default=1.2)
    p.add_argument('--z', type=float, default=1.645)
    p.add_argument('--model', default=None, help='only for checkpoints not written by train.py')
    p.add_argument('--patch_size', type=int, default=None, help='only for checkpoints not written by train.py')
    p.add_argument('--input_size', type=int, default=None, help='only for checkpoints not written by train.py')
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--num_workers', type=int, default=4)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model_name = args.model or ckpt.get('model', 'swinv2_tiny_window16_256')
    patch_size = args.patch_size or ckpt.get('patch_size', 256)
    input_size = args.input_size or ckpt.get('input_size', patch_size)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    resize = input_size if input_size != patch_size else None
    ds = ImagePatchDataset(args.data_dir, eval_transform(resize), patch_size)
    if ckpt.get('classes', ds.classes) != ds.classes:
        raise ValueError(f'class folders {ds.classes} differ from training {ckpt["classes"]}')
    C = len(ds.classes)
    model = load_model(args.checkpoint, model_name, C, input_size, device)

    votes, labels, n_grid = [], [], []
    for patches, label in tqdm(DataLoader(ds, batch_size=1, num_workers=args.num_workers)):
        x = patches[0].to(device)
        x = x[torch.from_numpy(reading_order(patch_std(x).cpu().numpy(), args.tau_bg))]
        v = torch.cat([model(x[i:i + args.batch_size]).argmax(dim=1)
                       for i in range(0, len(x), args.batch_size)])
        votes.append(v.cpu().numpy())
        labels.append(int(label))
        n_grid.append(len(patches[0]))

    R, n = confusion(votes, labels, C)
    p1, p0, competitor = calibrate(R, n, args.z)

    print(f'{len(labels)} images, {np.mean(n_grid):.2f} grid patches and '
          f'{np.mean([len(v) for v in votes]):.2f} active patches per image (tau_bg={args.tau_bg})')
    print(f'{"class":<20}{"patches":>9}{"p1":>8}{"competitor":>20}{"p0":>10}{"step":>8}')
    for c in range(C):
        step = math.log(p1[c] / p0[c]) if 0 < p0[c] < p1[c] else float('nan')
        print(f'{ds.classes[c]:<20}{int(n[c]):>9d}{p1[c]:>8.4f}{ds.classes[competitor[c]]:>20}'
              f'{p0[c]:>10.4g}{step:>8.4f}')
        if R[competitor[c], c] == 0:
            print(f'  note: no other class voted for {ds.classes[c]}, so the margin on p0 is '
                  f'degenerate and a single vote may reach the boundary')

    bad = invalid_classes(p1, p0)
    if bad:
        sys.exit(f'0 < p0 < p1 < 1 does not hold for {[ds.classes[c] for c in bad]}. '
                 f'Train f further or use a larger calibration split; nothing was saved.')

    with open(args.out, 'w') as f:
        json.dump({'classes': ds.classes, 'model': model_name, 'patch_size': patch_size,
                   'input_size': input_size, 'tau_bg': args.tau_bg, 'z': args.z,
                   'p1': p1.tolist(), 'p0': p0.tolist(),
                   'competitor': [ds.classes[i] for i in competitor],
                   'R': R.tolist(), 'n': n.tolist()}, f, indent=2)
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
