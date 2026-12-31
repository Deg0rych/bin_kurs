"""All test pages are disjoint from training, including all lighting variants."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from illumination import load_joint
from methods import apply_guard, contrasts, distance, moments, otsu, score, shade
from network import SEEDS, SIDES, features, load, predict
from synthetic import views


class MaskOnly(torch.nn.Module):
    def __init__(self, joint):
        super().__init__()
        self.joint = joint

    def forward(self, x):
        return self.joint(x)[0]


def scans():
    for year, n in [(17, 20), (18, 10)]:
        for num in range(1, n + 1):
            tag = f"{year}-{num:02}"
            with np.load("cache/" + tag + ".npz") as z:
                x, y = z["gray"], z["text"]
            d = distance(x.shape, (3, 4), offset=0.07 * min(x.shape))
            band = np.abs(d) <= 12
            for w in [-1, 0, 48]:
                a = x if w < 0 else shade(x, d, w)
                yield ("scan", tag, -1, w, -1), a, y, band


def journals():
    for (i, ink, w, axis), x, y in views("data/logs.npz"):
        if i >= 25:
            yield ("log", f"L{i}", ink, w, axis), x, y, None


def classic(x):
    m, s = moments(x)
    base = x <= m * (1 + 0.2 * (s / 128 - 1))
    return {"otsu": otsu(x), "sauvola": base, "pair": apply_guard(base, contrasts(x)[0])}


def run(weights, out, sources):
    torch.set_num_threads(4)
    models = {(name, k): load(weights / f"{name}_{k}.pt") for k in SEEDS for name in SIDES}
    for k in SEEDS:
        models["joint", k] = MaskOnly(load_joint(weights, k)).eval()
    for group in sources:
        rows = []
        for key, x, y, band in scans() if group == "scan" else journals():
            f = features(x)
            guesses = {(name, 0): p for name, p in classic(x).items()}
            for model, net in models.items():
                guesses[model] = predict(net, f)
            for (name, k), p in guesses.items():
                reg = score(p[band], y[band]) if band is not None else [None] * 7
                rows.append([*key, name, k, *score(p, y), *reg])
            if key[3] == -1:
                print(key, flush=True)
        fields = ["tp", "fp", "fn", "bg", "f1", "recall", "fpr"]
        df = pd.DataFrame(
            rows,
            columns=[
                "source",
                "page",
                "ink",
                "width",
                "axis",
                "method",
                "seed",
                *fields,
                *["band_" + i for i in fields],
            ],
        )
        out.mkdir(exist_ok=True, parents=True)
        df.to_csv(out / (group + ".csv"), index=False)
        print(df.groupby(["method", "width"]).f1.mean().unstack(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--out", type=Path, default=Path("rerun/tables"))
    p.add_argument("--sources", nargs="+", choices=["scan", "log"], default=["log", "scan"])
    a = p.parse_args()
    run(a.weights, a.out, a.sources)
