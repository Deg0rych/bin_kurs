"""Verify digit strings. Estimate effects with paired resampling of entire documents."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MANY = ("plain", "shadow", "joint", "corrected", "scaled")
ALL = ("gray", "sauvola", "plain", "shadow", "joint", "local", "corrected")
MAIN = [
    ("shadow", "plain"),
    ("shadow", "gray"),
    ("joint", "shadow"),
    ("corrected", "joint"),
    ("corrected", "shadow"),
]
CONTROLS = [("corrected", "gray"), ("corrected", "local"), ("local", "gray")]


def paired(delta, group):
    groups = delta.groupby(level=group).agg(["sum", "size"])
    indices = np.random.default_rng(2026).integers(len(groups), size=(10000, len(groups)))
    differences = groups["sum"].to_numpy()[indices].sum(1)
    counts = groups["size"].to_numpy()[indices].sum(1)
    return np.quantile(100 * differences / counts, [0.025, 0.975])


def summarize(root):
    summary, ci, seeds, flips = [], [], [], []
    for subset, src, units, group, n, docs in [
        ("cord", "receipts.csv", ["receipt", "id"], "receipt", 413, 95),
        ("journal", "journal_ocr.csv", ["layout", "line", "ink"], "layout", 120, 8),
        ("validation", "validation.csv", ["receipt", "id"], "receipt", 386, 95),
    ]:
        df = pd.read_csv(root / src, dtype={"target": str, "digits": str}, keep_default_na=False)
        methods = ("gray", "local", "corrected") if subset == "validation" else ALL
        contrasts = CONTROLS if subset == "validation" else MAIN + CONTROLS
        if subset != "journal":
            methods = (*methods, "scaled")
            extra = pd.read_csv(
                root / "exposure.csv", dtype={"target": str, "digits": str}, keep_default_na=False
            )
            extra = extra[extra.source == subset]
            df = pd.concat([df, extra[df.columns]], ignore_index=True)
            contrasts = contrasts + [
                ("scaled", "gray"),
                ("scaled", "corrected"),
                ("scaled", "local"),
            ]
            if subset == "cord":
                contrasts.append(("scaled", "joint"))
        assert not df.duplicated(units + ["width", "method", "seed"]).any()
        assert set(df.width) == {-1, 0, 48} and set(df.method) == set(methods)
        assert df[group].nunique() == docs and df.groupby(units).target.nunique().eq(1).all()
        assert (df.correct == (df.target == df.digits).astype(int)).all()
        for name in methods:
            assert set(df.loc[df.method == name, "seed"]) == ({41, 42, 43} if name in MANY else {0})
        assert len(df) == n * 3 * sum(3 if name in MANY else 1 for name in methods)
        counts = (
            df.groupby(["method", "seed", "width"])
            .correct.agg(["size", "sum", "mean"])
            .reset_index()
        )
        assert (counts["size"] == n).all()
        counts["source"] = subset
        seeds.append(counts)
        for width, g in df.groupby("width"):
            table = g.groupby(units + ["method"]).correct.mean().unstack()
            assert len(table) == n and not table.isna().any().any()
            gray = g[g.method == "gray"].set_index(units).correct
            for method in methods:
                row = dict(
                    source=subset,
                    width=width,
                    method=method,
                    fields=n,
                    groups=docs,
                    accuracy=100 * table[method].mean(),
                )
                if subset == "journal" and method not in ("gray", "corrected", "local"):
                    row["field_f1"] = g.loc[g.method == method, "f1"].astype(float).mean()
                summary.append(row)
                for seed, run in g[g.method == method].groupby("seed"):
                    diff = run.set_index(units).correct - gray
                    assert diff.size == n and not diff.isna().any()
                    flips.append(
                        dict(
                            source=subset,
                            width=width,
                            method=method,
                            seed=seed,
                            recovered=int((diff > 0).sum()),
                            lost=int((diff < 0).sum()),
                        )
                    )
            for a, b in contrasts:
                delta = table[a] - table[b]
                low, high = paired(delta, group)
                ci.append(
                    dict(
                        source=subset,
                        width=width,
                        contrast=a + "-" + b,
                        pp=100 * delta.mean(),
                        low=low,
                        high=high,
                    )
                )
    pd.concat(seeds).to_csv(root / "ocr_runs.csv", index=False)
    pd.DataFrame(flips).to_csv(root / "ocr_flips.csv", index=False)
    summary = pd.DataFrame(summary)
    ci = pd.DataFrame(ci)
    summary.to_csv(root / "ocr_means.csv", index=False)
    ci.to_csv(root / "ocr_effects.csv", index=False)
    print(summary.pivot(index=["source", "method"], columns="width", values="accuracy").round(2))
    print(ci[ci.width == 0].round(3))
    print(
        summary[summary.source == "journal"]
        .pivot(index="method", columns="width", values="field_f1")
        .round(2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("tables"))
    summarize(p.parse_args().root)
