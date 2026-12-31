"""Recreate the illustrations from the data, checkpoints and per-page scores."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

from evaluate_net import classic
from methods import distance, shade
from network import features, load, predict

fontManager.addfont("fonts/LiberationSerif-Regular.ttf")
plt.rcParams.update(
    {"font.family": "Liberation Serif", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.45}
)


def mosaic(arrays, labels, out, height):
    fig, axes = plt.subplots(len(arrays) // 2, 2, figsize=(3.4, height))
    for ax, img, label in zip(axes.flat, arrays, labels):
        ax.imshow(img, cmap="gray", interpolation="none", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#9d9d9d")
        ax.set_title(label, fontsize=8, pad=3)
    fig.subplots_adjust(
        left=0.005, right=0.995, top=1 - 0.17 / height, bottom=0.008, wspace=0.055, hspace=0.29
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def logs(out):
    with np.load("data/logs.npz") as z:
        levels = z["levels"][24, 1].astype(np.int16) + z["noise"][24]
        mask = z["text"][24]
    mosaic(
        [levels[0], 255 * (~mask), levels[2], levels[10]],
        ["Без тени", "Эталонная маска", "Резкая граница", "Плавный переход"],
        out / "samples.pdf",
        2.36,
    )


def cases(weights, out):
    for page in ["17-14", "18-10"]:
        with np.load("cache/" + page + ".npz") as z:
            x, y = z["gray"], z["text"]
        h, w = x.shape
        k = 0.07 * min(x.shape)
        a = shade(x, distance(x.shape, (3, 4), k), 0)
        i, j = h // 2, round(w / 2 + k / 0.8)
        region = np.s_[i - 59 : i + 59, j - 132 : j + 132]
        f = features(a)
        uv = [predict(load(weights / f"{s}_41.pt"), f) for s in ("plain", "shadow")]
        masks = [y, classic(a)["sauvola"], *uv]
        mosaic(
            [x[region], a[region], *[255 * (~m[region]) for m in masks]],
            [
                "Исходный скан",
                "Наложенная тень",
                "Эталонная маска",
                "Метод Сауволы",
                "Сеть без теней в обучении",
                "Сеть с тенями в обучении",
            ],
            out / (page + ".pdf"),
            2.96,
        )


def plot(root, out):
    df = pd.read_csv(root / "scan_pages.csv")
    f = df.pivot(index="page", columns=["method", "width"], values="f1")
    vals = [f["shadow", w] - f["plain", w] for w in (-1, 0, 48)]
    fig, ax = plt.subplots(figsize=(3.36, 1.95))
    for i, v in enumerate(vals):
        # Keep each page visible by stacking observations within horizontal bins.
        order = np.argsort(v.to_numpy())
        offsets = np.zeros(len(order))
        for u in order:
            for q in [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8, 8]:
                prev = order[: np.where(order == u)[0][0]]
                if not np.any((np.abs(v.values[prev] - v.values[u]) < 0.86) & (offsets[prev] == q)):
                    offsets[u] = q
                    break
        ax.scatter(v, i + offsets * 0.087, c="#2e5068", s=6, alpha=0.75, lw=0)
        ax.scatter(v.mean(), i, c="#a04020", s=25, marker="D", edgecolor="white", lw=0.5, zorder=4)
    ax.set_yticks([0, 1, 2], ["Без тени", "Резкая", "Плавная"])
    ax.set_ylim(2.56, -0.56)
    ax.axvline(0, color="black", lw=0.65, zorder=-1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#cccccc", linewidth=0.45)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("Разность F-мер, п. п.")
    fig.savefig(out / "delta.pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--tables", type=Path, default=Path("tables"))
    p.add_argument("--out", type=Path, default=Path("rerun/figures"))
    args = p.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    logs(args.out)
    cases(args.weights, args.out)
    if (args.tables / "scan_pages.csv").exists():
        plot(args.tables, args.out)
