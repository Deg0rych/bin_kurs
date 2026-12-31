"""Gray-level decisions. Input: two-dimensional uint8; True denotes ink."""

import numpy as np
from scipy.ndimage import uniform_filter

RADIUS = 12
OFFSETS = tuple((a * r, b * r) for a, b in [(0, 1), (1, 0), (1, 1), (1, -1)] for r in [3, 6, 9, 12])
DIRECTIONS = [(1, 0), (1, 1), (0, 1), (-1, 1)]
WIDTHS = (0, 12, 48)


def otsu(img):
    hist = np.bincount(img.ravel(), minlength=256).tolist()
    count = img.size
    total = sum(i * n for i, n in enumerate(hist))
    w = v = num = 0
    den = 1
    threshold = next(j for j, h in enumerate(hist) if h)
    for j, h in enumerate(hist):
        if not h:
            continue
        w += h
        v += j * h
        if w == count:
            break
        n, d = (count * v - total * w) ** 2, w * (count - w)
        if n * den > num * d:
            threshold, num, den = j, n, d
    return img <= threshold


def moments(img):
    x = img.astype(np.float64)
    # The window has 625 pixels. Integer sums avoid a boundary decision
    # depending on a floating-point implementation of the box filter.
    mean = np.rint(uniform_filter(x, 25, mode="nearest") * 625) / 625
    ex2 = np.rint(uniform_filter(x * x, 25, mode="nearest") * 625) / 625
    return mean, np.sqrt(np.maximum(ex2 - mean * mean, 0))


def contrasts(img, unpaired=False):
    """Two largest pair minima minus the central pixel, without a stack of patches."""
    h, w = img.shape
    r = RADIUS
    first = np.zeros((h - 2 * r, w - 2 * r), dtype=np.uint8)
    second = first.copy()
    high1, high2 = first.copy(), first.copy()
    for dy, dx in OFFSETS:
        a = img[r + dy : h - r + dy, r + dx : w - r + dx]
        b = img[r - dy : h - r - dy, r - dx : w - r - dx]
        if unpaired:
            for neighbour in (a, b):
                np.maximum(high2, np.minimum(high1, neighbour), out=high2)
                np.maximum(high1, neighbour, out=high1)
        low = np.minimum(a, b)
        np.maximum(second, np.minimum(first, low), out=second)
        np.maximum(first, low, out=first)
    center = img[r:-r, r:-r].astype(np.int16)
    if unpaired:
        return first - center, second - center, high2 - center
    return first - center, second - center


def apply_guard(predicted, contrast, margin=18):
    out = predicted.copy()
    r = RADIUS
    out[r:-r, r:-r] &= contrast > margin
    return out


def segment(img, k=0.2):
    """Single-image Sauvola binarization with the opposite-pair condition."""
    mean, sd = moments(img)
    base = img <= mean * (1 + k * (sd / 128 - 1))
    return apply_guard(base, contrasts(img)[0])


def distance(shape, direction, offset=0):
    h, w = shape
    ny, nx = direction
    y, x = np.ogrid[:h, :w]
    return ((x - (w - 1) / 2) * nx + (y - (h - 1) / 2) * ny) / np.hypot(ny, nx) - offset


def shade(x, dist, width):
    ramp = dist >= 0 if width == 0 else np.clip(0.5 + dist / width, 0, 1)
    return np.rint(x * (0.5 + 0.5 * ramp)).astype(np.uint8)


def band(d):
    r = RADIUS
    a = np.abs(d) <= r
    a[:r] = a[-r:] = False
    a[:, :r] = a[:, -r:] = False
    return a


def score(pred, y):
    tp = int(np.count_nonzero(pred & y))
    fp = int(np.count_nonzero(pred)) - tp
    fn = int(np.count_nonzero(y)) - tp
    bg = y.size - tp - fn
    f1 = 200 * tp / (2 * tp + fp + fn) if tp + fp + fn else 100.0
    recall = 100 * tp / (tp + fn) if tp + fn else np.nan
    fpr = 100 * fp / bg if bg else np.nan
    return tp, fp, fn, bg, f1, recall, fpr
