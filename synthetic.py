"""Synthetic log sheets. Clean masks and lossless factorization of the noisy observations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from methods import (
    DIRECTIONS,
    WIDTHS,
    apply_guard,
    contrasts,
    distance,
    moments,
    score,
    shade,
)


def make_set(file):
    rng = np.random.default_rng(3217)
    h, w = 192, 320
    dist = [distance((h, w), v) for v in DIRECTIONS]
    designs = [(-1, -1)] + [(width, j) for width in WIDTHS for j in range(4)]
    inks = [64, 128, 176]
    masks = []
    noise = []
    tones = []
    for i in range(32):
        im = Image.new("L", (w, h), 0)
        pen = ImageDraw.Draw(im)
        for j in range(6):
            style = "Bold" if j == 0 else ("Italic" if i % 2 else "Regular")
            face = Path(__file__).parent / "fonts" / ("LiberationSerif-" + style + ".ttf")
            font = ImageFont.truetype(str(face), int(rng.integers(16, 23)))
            x = int(rng.integers(10, 28))
            yy = 12 + j * 28 + int(rng.integers(-3, 4))
            label = (
                "Журнал измерений  " + str(i + 1)
                if j == 0
                else (
                    "Образец %02d     %d,%d мм"
                    % (rng.integers(10, 99), rng.integers(11, 99), rng.integers(0, 10))
                )
            )
            pen.text((x, yy), label, font=font, fill=255)
        text = np.array(im) >= 128
        masks.append(text)
        noise.append(rng.integers(-9, 10, size=(h, w), dtype=np.int8))
        layouts = []
        for ink in inks:
            a = np.where(text, ink, 216).astype(np.uint8)
            layouts.append([a if width < 0 else shade(a, dist[j], width) for width, j in designs])
        tones.append(layouts)
    np.savez_compressed(
        file, levels=np.array(tones), noise=noise, text=masks, ink=inks, settings=designs
    )


def views(src):
    # One observation is the sum of its two integer layers. No clipping is necessary.
    with np.load(src) as z:
        levels, noise, text, intr, designs = [
            z[k] for k in ["levels", "noise", "text", "ink", "settings"]
        ]
    for i, all_contrasts in enumerate(levels):
        for ink, all_views in zip(intr, all_contrasts):
            for (width, axis), layer in zip(designs, all_views):
                img = layer + noise[i]
                assert img.min() >= 0 and img.max() <= 255
                yield (i + 1, ink, width, axis), img.astype(np.uint8), text[i]


def run(src, out):
    crop = np.s_[12:-12, 12:-12]
    rows = []
    for key, img, text in views(src):
        m, s = moments(img)
        sv = img <= m * (1 + 0.2 * (s / 128 - 1))
        q = contrasts(img)[0]
        guard = apply_guard(sv, q)
        assert q[~text[crop]].max() <= 18
        for method, p in [("sauvola", sv), ("pair", guard)]:
            rows.append([*key, method, *score(p[crop], text[crop])])
    df = pd.DataFrame(
        rows,
        columns=[
            "layout",
            "ink",
            "width",
            "axis",
            "method",
            "tp",
            "fp",
            "fn",
            "bg",
            "f1",
            "recall",
            "fpr",
        ],
    )
    assert len(df) == 2496 and (df[df.method == "pair"].fp == 0).all()
    df.to_csv(out / "synthetic.csv", index=False)
    s = df.groupby(["width", "ink", "method"]).agg(
        {"fp": "sum", "tp": "sum", "fn": "sum", "f1": "mean", "recall": "mean", "fpr": "mean"}
    )
    s.to_csv(out / "synthetic_means.csv")
    print(s.loc[0].round(3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/logs.npz"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--generate", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.generate:
        args.data.parent.mkdir(exist_ok=True, parents=True)
        make_set(args.data)
    run(args.data, args.out)
