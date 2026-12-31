"""Tables, paired differences and clustered bootstrap for the article."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(out):
    for source, n, expected in [("log", 8, 312), ("scan", 30, 90)]:
        df = pd.read_csv(out / (source + ".csv"))
        assert len(df) == expected * 12 and df.page.nunique() == n
        assert not df.duplicated(subset=["page", "ink", "width", "axis", "method", "seed"]).any()
        assert np.allclose(df.f1, 200 * df.tp / (2 * df.tp + df.fp + df.fn))
        assert set(df.loc[df.seed != 0, "seed"]) == {41, 42, 43}
        stats = ["f1", "recall", "fpr"] + (
            ["band_f1", "band_recall", "band_fpr"] if source == "scan" else []
        )
        keys = ["page", "width", "method"]
        pages = df.groupby(keys)[stats].mean().reset_index()
        pages.to_csv(out / f"{source}_pages.csv", index=False)
        average = pages.groupby(["method", "width"])[stats].mean()
        average.to_csv(out / f"{source}_mean.csv")
        byseed = df.groupby(["seed", "method", "width"])[stats].mean()
        byseed.to_csv(out / f"{source}_seeds.csv")
        print(source, average.round(3))
        if source == "log":
            df.groupby(["ink", "width", "method"])[stats].mean().to_csv(out / "ink.csv")
        rng = np.random.default_rng(2026)
        idx = rng.integers(n, size=(10000, n))
        vals = pages.pivot(index="page", columns=["method", "width"], values="f1")
        rows = []
        for base in ["plain", "sauvola", "pair"]:
            zero = vals["shadow", -1] - vals[base, -1]
            for width in sorted(pages.width.unique()):
                dif = vals["shadow", width] - vals[base, width]
                for typ, d in [("difference", dif), ("protection", dif - zero)]:
                    lo, hi = np.quantile(d.to_numpy()[idx].mean(axis=1), [0.025, 0.975])
                    rows.append([base, typ, width, d.mean(), lo, hi, (d > 0).sum(), n])
        tab = pd.DataFrame(
            rows, columns=["base", "contrast", "width", "delta", "low", "high", "wins", "n"]
        )
        tab.to_csv(out / f"{source}_effects.csv", index=False)
        print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("tables"))
    summarize(parser.parse_args().out)
