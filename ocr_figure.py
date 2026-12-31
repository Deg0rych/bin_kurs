"""Visualize three documented cases from the first two-head model."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager

from exposure import estimate
from receipt_eval import condition, readset, segment


def draw(tables, out, weights=Path("weights")):
    fontManager.addfont("fonts/LiberationSerif-Regular.ttf")
    plt.rcParams.update(
        {
            "font.family": "Liberation Serif",
            "font.size": 8.4,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.42,
        }
    )
    torch.set_num_threads(1)
    cases = [4, 76, 14]
    imgs, target, docs = readset()
    src = imgs[cases]
    dark = condition(src, 0)
    masks = [src, dark, segment(dark, "joint", 41, weights), estimate(dark, 41, weights)]
    df = pd.read_csv(tables / "receipts.csv", dtype={"digits": str}, keep_default_na=False)
    df = pd.concat(
        [
            df,
            pd.read_csv(
                tables / "exposure.csv", dtype={"digits": str}, keep_default_na=False
            ).query("source=='cord'"),
        ]
    )
    g = df[(df.width == 0) & df.seed.isin([0, 41])].pivot(
        index="id", columns="method", values="digits"
    )
    fig, axes = plt.subplots(3, 4, figsize=(3.40, 1.58))
    for i, num in enumerate(cases):
        texts = [target[num], g.loc[num, "gray"], g.loc[num, "joint"], g.loc[num, "scaled"]]
        for j, ax in enumerate(axes[i]):
            ax.imshow(
                masks[j][i], cmap="gray", interpolation="none", vmin=0, vmax=255, aspect="auto"
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(texts[j] or "—", labelpad=1.4)
            for sp in ax.spines.values():
                sp.set_color("#aaa")
            if not i:
                ax.set_title(
                    ["Оригинал", "С тенью", "Маска В", "Коррекция"][j], fontsize=8.5, pad=3
                )
    fig.subplots_adjust(left=0.005, right=0.995, top=0.867, bottom=0.12, wspace=0.105, hspace=1.02)
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / "readout.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=Path("tables"))
    parser.add_argument("--out", type=Path, default=Path("rerun/figures"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    a = parser.parse_args()
    draw(a.tables, a.out, a.weights)
