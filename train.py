"""Train the per-patch classifier f on native-resolution grid patches.
Each patch inherits the label of its source image."""
import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from data_utils import PatchDataset, class_balance, eval_transform, train_transform
from models import PatchClassifier


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, label_smoothing=0.1, class_weights=None):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.class_weights = class_weights

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, label_smoothing=self.label_smoothing,
                             reduction='none')
        pt = torch.exp(-ce).clamp(min=1e-7, max=1.0)
        loss = (1 - pt) ** self.gamma * ce
        if self.class_weights is not None:
            loss = loss * self.class_weights.to(logits.device)[targets]
        return loss.mean()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def drop_background(x, y, tau_bg):
    std = x.std(dim=(1, 2, 3))
    keep = std > tau_bg
    if not keep.any():
        keep[std.argmax()] = True
    return x[keep], y[keep]


@torch.no_grad()
def validate(model, loader, device, tau_bg, num_classes):
    model.eval()
    correct, total = np.zeros(num_classes), np.zeros(num_classes)
    for x, y in tqdm(loader, desc='val', leave=False):
        x, y = drop_background(x.to(device), y.to(device), tau_bg)
        pred = model(x).argmax(dim=1)
        for c in range(num_classes):
            m = y == c
            total[c] += m.sum().item()
            correct[c] += (pred[m] == c).sum().item()
    return correct.sum() / max(total.sum(), 1), float(np.mean(correct / np.maximum(total, 1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train_dir', required=True)
    p.add_argument('--val_dir', required=True)
    p.add_argument('--out', required=True, help='checkpoint path')
    p.add_argument('--model', default='swinv2_tiny_window16_256')
    p.add_argument('--patch_size', type=int, default=256)
    p.add_argument('--input_size', type=int, default=None,
                   help='backbone input size if it differs from --patch_size; patches are then resized')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--weight_decay', type=float, default=0.05)
    p.add_argument('--tau_bg', type=float, default=1.2)
    p.add_argument('--ema_decay', type=float, default=0.999, help='0 disables EMA')
    p.add_argument('--gamma', type=float, default=2.0)
    p.add_argument('--label_smoothing', type=float, default=0.1)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    args.input_size = args.input_size or args.patch_size
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    resize = args.input_size if args.input_size != args.patch_size else None

    train_ds = PatchDataset(args.train_dir, train_transform(resize), args.patch_size)
    val_ds = PatchDataset(args.val_dir, eval_transform(resize), args.patch_size)
    if val_ds.classes != train_ds.classes:
        raise ValueError(f'class folders differ: train {train_ds.classes}, val {val_ds.classes}')
    num_classes = len(train_ds.classes)
    class_weights, sample_weights = class_balance(train_ds.labels(), num_classes)
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    print(f'train patches {len(train_ds)}  val patches {len(val_ds)}')

    model = PatchClassifier(args.model, num_classes, img_size=args.input_size).to(device)
    ema = ModelEmaV2(model, decay=args.ema_decay, device=device) if args.ema_decay > 0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    criterion = FocalLoss(args.gamma, args.label_smoothing, class_weights)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, steps = 0.0, 0
        for x, y in tqdm(train_loader, desc=f'epoch {epoch}/{args.epochs}'):
            x, y = drop_background(x.to(device), y.to(device), args.tau_bg)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            total += loss.item()
            steps += 1
        scheduler.step()

        net = ema.module if ema is not None else model
        acc, macro = validate(net, val_loader, device, args.tau_bg, num_classes)
        print(f'epoch {epoch}  loss {total / max(steps, 1):.4f}  '
              f'val acc {acc * 100:.2f}  val macro acc {macro * 100:.2f}')
        if macro > best:
            best = macro
            torch.save({'model_state_dict': net.state_dict(), 'classes': train_ds.classes,
                        'model': args.model, 'patch_size': args.patch_size,
                        'input_size': args.input_size, 'epoch': epoch, 'val_macro_acc': macro},
                       args.out)
    print(f'best val macro acc {best * 100:.2f} -> {args.out}')


if __name__ == '__main__':
    main()
