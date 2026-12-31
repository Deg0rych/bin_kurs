"""Absolute intensity error against the same receipt field before artificial shadowing."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from receipt_eval import ROOT, SEEDS, condition, readset, segment


def run(weights, folder):
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    for split in ("test", "validation"):
        original, _, receipt = readset(split)
        for width in (-1, 0, 48):
            shaded = condition(original, width)
            for method in ("gray", "local", "corrected"):
                for seed in SEEDS if method == "corrected" else (0,):
                    y = segment(shaded, method, seed, weights)
                    error = np.abs(y.astype(np.int16) - original).mean((1, 2))
                    for i, value in enumerate(error):
                        rows.append((split, i, receipt[i], width, method, seed, value))
    df = pd.DataFrame(rows, columns=["split", "id", "receipt", "width", "method", "seed", "mae"])
    df.to_csv(folder / "brightness.csv", index=False)
    out = df.groupby(["split", "method", "width"]).mae.mean()
    out.to_csv(folder / "brightness_means.csv")
    print(out.unstack().round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("rerun"))
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    a = parser.parse_args()
    run(a.weights, a.out)
