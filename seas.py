"""SEAS: patch filtering and ordering (Sec. 3.1), calibration and the
sequential stopping rule (Sec. 3.2)."""
import math

import numpy as np
import torch


@torch.no_grad()
def patch_std(patches):
    """sigma of each patch: std of the normalized intensities over both spatial axes and all channels."""
    return patches.std(dim=(1, 2, 3))


def reading_order(std, tau_bg):
    """Indices of the active patches (sigma > tau_bg) in descending order of sigma.
    If no patch passes the filter, the patch with the largest sigma is kept."""
    keep = np.flatnonzero(std > tau_bg)
    if keep.size == 0:
        keep = np.array([int(np.argmax(std))])
    return keep[np.argsort(-std[keep])]


def confusion(vote_seqs, labels, num_classes):
    """Row-normalized vote confusion matrix R over the active patches, and n_i per row."""
    counts = np.zeros((num_classes, num_classes))
    n = np.zeros(num_classes)
    for votes, y in zip(vote_seqs, labels):
        counts[y] += np.bincount(votes, minlength=num_classes)
        n[y] += len(votes)
    return counts / np.maximum(n[:, None], 1), n


def calibrate(R, n, z=1.645):
    """Eqs. (1)-(2): p1 = R_cc and p0 = R_i*c + z * se, with i* = argmax_{i != c} R_ic."""
    C = len(R)
    p1, p0, competitor = np.zeros(C), np.zeros(C), np.zeros(C, dtype=int)
    for c in range(C):
        col = R[:, c].copy()
        col[c] = -1.0
        i = int(np.argmax(col))
        r = float(R[i, c])
        se = math.sqrt(max(r * (1.0 - r), 1e-12) / max(n[i], 1.0))
        p1[c] = min(R[c, c], 0.999)
        p0[c] = min(r + z * se, 0.999)
        competitor[c] = i
    return p1, p0, competitor


def invalid_classes(p1, p0):
    """Classes for which the test is undefined or reversed; SEAS needs 0 < p0 < p1 < 1."""
    return [c for c in range(len(p1)) if not 0 < p0[c] < p1[c] < 1]


def boundary(alpha, num_classes):
    """Eq. (4): A = log(1 / alpha_c) with alpha_c = alpha / |C|."""
    return -math.log(alpha / num_classes)


def increments(p1, p0):
    """Eq. (3): score change of class c when a patch votes for c (L1) and when it does not (L0)."""
    L1 = np.array([math.log(a / b) for a, b in zip(p1, p0)])
    L0 = np.array([math.log((1 - a) / (1 - b)) for a, b in zip(p1, p0)])
    return L1, L0


def sprt(votes, L1, L0, A):
    """Eq. (5). votes can be a lazy iterable; it is consumed only up to the stop.
    Returns (prediction, patches read, fallback, scores). fallback is True when no
    score reached A before the votes ran out; the error bound does not cover that case."""
    classes = np.arange(len(L1))
    S = np.zeros(len(L1))
    k = 0
    for k, v in enumerate(votes, 1):
        S += np.where(classes == v, L1, L0)
        if S.max() >= A:
            return int(np.argmax(S)), k, False, S
    return int(np.argmax(S)), k, True, S


class SEAS:
    """Sequential inference on one image. Patches are read one at a time in
    descending order of sigma and reading stops once a class score reaches A;
    the remaining patches are never passed through the model."""

    def __init__(self, model, p1, p0, alpha=0.07, tau_bg=1.2):
        bad = invalid_classes(p1, p0)
        if bad:
            raise ValueError(f'0 < p0 < p1 < 1 does not hold for classes {bad}; '
                             f'SEAS cannot be run with this calibration')
        self.model = model
        self.L1, self.L0 = increments(p1, p0)
        self.A = boundary(alpha, len(p1))
        self.tau_bg = tau_bg

    @torch.no_grad()
    def __call__(self, patches):
        """patches: (N, 3, H, W) normalized grid patches of one image.
        Returns (prediction, patches read, fallback)."""
        order = reading_order(patch_std(patches).cpu().numpy(), self.tau_bg)
        votes = (int(self.model(patches[j:j + 1]).argmax(dim=1)) for j in order)
        pred, k, fallback, _ = sprt(votes, self.L1, self.L0, self.A)
        return pred, k, fallback
