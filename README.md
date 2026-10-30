# SEAS: Sequential Evidence Accumulation with Anytime-Valid Stopping for Microscopic Waterfowl Down and Feather Classification

Daewoong Kim, Haehyun Cho, Changhoon Kim — Soongsil University

WACV 2027

SEAS classifies a high-resolution microscopy image from patches cut at native resolution.
It decides which patches reach the classifier, the order in which they do, and when reading
stops. Reading stops once one class has accumulated enough evidence for a target error rate,
and the patches after the stop are never passed through the classifier.

The dataset used in the paper is proprietary and is not released. This repository contains
the implementation of SEAS, the scripts to apply it to your own data, and the trained model
from the paper.

## Method

1. **Patch grid.** An H x W image is covered by a grid of L x L patches at native resolution.
   The last row and column are aligned flush with the image edge.
2. **Filtering and ordering.** Each patch is scored by sigma, the standard deviation of its
   normalized intensities over both spatial axes and all channels. Patches with
   sigma <= tau_bg are dropped, and the rest (the active patches) are read in descending
   order of sigma. If no patch passes, the one with the largest sigma is read. This step needs
   no forward pass.
3. **Votes.** Each patch that is read goes through the per-patch classifier f, and its
   posterior is reduced to a vote for the class it ranks first.
4. **Calibration.** On a split disjoint from training, R is the row-normalized confusion matrix
   of the votes over the active patches. For every class c,
   `p1 = R[c, c]` and `p0 = R[i*, c] + z * sqrt(R[i*, c] (1 - R[i*, c]) / n[i*])`,
   where i* is the class with the largest off-diagonal entry in column c.
5. **Stopping.** Every vote updates the score of each class c by `log(p1 / p0)` if the vote is
   for c and by `log((1 - p1) / (1 - p0))` otherwise. Reading stops at the first patch where
   a score reaches `A = log(|C| / alpha)`, and that class is the prediction. If no score
   reaches A after all active patches, the class with the highest score is predicted
   (fallback).

Under the conditions stated in the paper (Appendix A), for an image outside class c the
probability that the score of c ever reaches A is at most alpha / |C|, wherever reading stops.
Fallback decisions are not covered by this bound. The test requires p1 > p0 for every class.

## Requirements

```
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.11, torchvision 0.26, timm 1.0.28 and scikit-learn 1.9.
Run the scripts and the Python example below from the repository root.

## Pretrained model

The per-patch classifier used in the paper and its calibration file are on the
[Releases](https://github.com/Robust-Perception-Group/SEAS/releases) page.

| File | Content |
|---|---|
| `seas_swinv2_tiny.pth` | f: SwinV2-Tiny on 256 x 256 patches, classes DuckDown, DuckFeather, GooseDown, GooseFeather |
| `seas_swinv2_tiny_calibration.json` | p1 and p0 counted on the paper's calibration split (tau_bg = 1.2, z = 1.645) |

```
python predict.py --input path/to/images --checkpoint seas_swinv2_tiny.pth --calibration seas_swinv2_tiny_calibration.json --alpha 0.07
```

The model was trained on 1920 x 1080 microscopy images of waterfowl down and feather. For
images from another imaging setup or other classes, train f on your data and calibrate again
as described below.

## Data

```
data/
├── train/  <class 1>/  <class 2>/  ...    training f
├── val/                                  selecting the checkpoint of f, choosing tau_bg
├── cal/                                  counting R for p1 and p0
└── test/                                 final evaluation
```

Class indices follow the sorted folder names, and every split must have the same class
folders. Every image must be at least as large as the patch size; images of different sizes
can be mixed.

## Usage

**1. Train the per-patch classifier f.** Each patch inherits the label of its image, and the
number of classes is taken from the folders.

```
python train.py --train_dir data/train --val_dir data/val --out checkpoints/f.pth
```

`--model` takes any timm model name and `--patch_size` sets L. If the backbone needs another
input size (e.g. 224 for `vit_small_patch16_224`), set `--input_size`; patches are then resized,
and sigma is computed on the resized patch.

**2. Calibrate p1 and p0** on the calibration split.

```
python calibrate.py --data_dir data/cal --checkpoint checkpoints/f.pth --out calibration.json
```

The model name, patch size, input size and class names are read from the checkpoint.
`calibration.json` stores them together with tau_bg, z, p1, p0, the competing class i*,
R and the patch counts n. If p1 > p0 does not hold for some class, nothing is saved; train f
further or use a larger calibration split.

**3. Evaluate** on a labeled split: accuracy, patches read per image, fallback rate, and for
each class the rate at which images of other classes are assigned to it, compared with
alpha / |C|. This rate includes fallback decisions.

```
python evaluate.py --data_dir data/test --checkpoint checkpoints/f.pth --calibration calibration.json --alpha 0.07
```

**4. Predict** new images (a file or a directory). alpha is not stored in `calibration.json`,
so pass the same `--alpha` as in step 3.

```
python predict.py --input path/to/images --checkpoint checkpoints/f.pth --calibration calibration.json --alpha 0.07 --out predictions.csv
```

In Python:

```python
import json
import torch
from data_utils import eval_transform, load_patches
from models import load_model
from seas import SEAS

device = 'cuda' if torch.cuda.is_available() else 'cpu'
cal = json.load(open('calibration.json'))
model = load_model('checkpoints/f.pth', cal['model'], len(cal['classes']), cal['input_size'], device)
seas = SEAS(model, cal['p1'], cal['p0'], alpha=0.07, tau_bg=cal['tau_bg'])

resize = cal['input_size'] if cal['input_size'] != cal['patch_size'] else None
patches = load_patches('image.jpg', cal['patch_size'], eval_transform(resize)).to(device)
pred, n_read, fallback = seas(patches)
print(cal['classes'][pred], n_read, fallback)
```

## Parameters for a new dataset

- **alpha** is the target error rate, split evenly over the classes. It is chosen by the
  operator rather than tuned. A smaller alpha raises the boundary A, so more patches are read
  and more images may end in the fallback.
- **tau_bg** depends on the imaging setup; sigma is measured in units of the normalization
  statistics. It is chosen without retraining f: run `calibrate.py --tau_bg t` for each
  candidate t, run `evaluate.py` on the validation split with each resulting file, and keep
  the most accurate t for which every class stays under alpha / |C|. In the paper this check
  is repeated over resplits of the calibration and validation splits. `train.py --tau_bg` only
  filters the training batches.
- **z** is the margin on p0 (default 1.645, the one-sided 95% level). If no other class ever
  votes for c in the calibration split, the margin vanishes and a single vote for c can reach
  A; `calibrate.py` prints a note in that case.
- **patch size** should keep the structures that separate the classes visible inside a patch.

The defaults follow the paper (Sec. 4.1.2): 256 x 256 patches, SwinV2-Tiny, focal loss with
inverse-frequency class weights, an inverse-frequency sampler, AdamW at 5e-5 with a cosine
schedule for 30 epochs, alpha = 0.07, tau_bg = 1.2 and z = 1.645. Further training defaults
not specified in the paper: batch size 128, weight decay 0.05, focal gamma 2 with label
smoothing 0.1, EMA of the weights (0.999), gradient clipping at 1.0, random flips and 15 degree
rotations, background patches (sigma <= tau_bg after augmentation) left out of each batch, a
LayerNorm and dropout (0.2) before the linear head, and the checkpoint with the best
validation macro patch accuracy.

## Citation

```bibtex
@inproceedings{kim2027seas,
  title     = {SEAS: Sequential Evidence Accumulation with Anytime-Valid Stopping for Microscopic Waterfowl Down and Feather Classification},
  author    = {Kim, Daewoong and Cho, Haehyun and Kim, Changhoon},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
