import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')


def list_images(root):
    """Image-folder layout: root/<class name>/<image>. Classes are indexed in sorted order."""
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    samples = []
    for idx, cls in enumerate(classes):
        cls_dir = os.path.join(root, cls)
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith(EXTS):
                samples.append((os.path.join(cls_dir, fname), idx))
    return classes, samples


def list_files(path):
    if os.path.isfile(path):
        return [path]
    return sorted(os.path.join(d, f) for d, _, files in os.walk(path)
                  for f in files if f.lower().endswith(EXTS))


def open_image(path):
    """RGB image; 16-bit images are scaled to 8 bit instead of being clipped."""
    img = Image.open(path)
    if img.mode.startswith('I;16'):
        img = Image.fromarray((np.asarray(img, dtype=np.float32) / 257).round().astype(np.uint8))
    return img.convert('RGB')


def grid_positions(width, height, size):
    """Top-left corners of a size x size grid covering the image. The last row and
    column are aligned flush with the image edge, so they overlap their neighbours
    unless size divides the image."""
    if width < size or height < size:
        raise ValueError(f'image {width}x{height} is smaller than the patch size {size}')
    xs = list(range(0, width - size + 1, size))
    if width - size not in xs:
        xs.append(width - size)
    ys = list(range(0, height - size + 1, size))
    if height - size not in ys:
        ys.append(height - size)
    return [(x, y) for y in ys for x in xs]


def train_transform(resize=None):
    ops = [transforms.Resize((resize, resize))] if resize else []
    ops += [
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
    return transforms.Compose(ops)


def eval_transform(resize=None):
    ops = [transforms.Resize((resize, resize))] if resize else []
    ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(ops)


def load_patches(path, patch_size, transform):
    """All grid patches of one image at native resolution, (N, 3, H, W)."""
    img = open_image(path)
    return torch.stack([transform(img.crop((x, y, x + patch_size, y + patch_size)))
                        for x, y in grid_positions(*img.size, patch_size)])


class PatchDataset(Dataset):
    """Every grid patch of every image; each patch inherits the label of its image."""

    def __init__(self, root, transform, patch_size=256):
        self.classes, images = list_images(root)
        self.transform = transform
        self.patch_size = patch_size
        self.items = []
        for path, label in images:
            with Image.open(path) as img:
                w, h = img.size
            for x, y in grid_positions(w, h, patch_size):
                self.items.append((path, label, x, y))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, x, y = self.items[i]
        img = open_image(path)
        patch = img.crop((x, y, x + self.patch_size, y + self.patch_size))
        return self.transform(patch), label

    def labels(self):
        return [item[1] for item in self.items]


class ImagePatchDataset(Dataset):
    """One item per image: the stack of its grid patches and the image label."""

    def __init__(self, root, transform, patch_size=256):
        self.classes, self.samples = list_images(root)
        self.transform = transform
        self.patch_size = patch_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        return load_patches(path, self.patch_size, self.transform), label


def class_balance(labels, num_classes):
    """Inverse-frequency class weights (for the loss) and sample weights (for the sampler)."""
    counts = np.bincount(labels, minlength=num_classes)
    inv = 1.0 / np.maximum(counts, 1)
    class_weights = torch.tensor(inv / inv.sum() * num_classes, dtype=torch.float32)
    sample_weights = [float(inv[l]) for l in labels]
    return class_weights, sample_weights
