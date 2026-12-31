"""Joint recognition and mask test on the numeric fields of held-out logs."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from methods import score
from receipt_eval import METHODS, ROOT, SEEDS, SINGLE, ocr, read_model, segment


def fields():
    """Replay only the typesetting of synthetic.py. Reject even a one-pixel mismatch."""
    rng = np.random.default_rng(3217)
    with np.load(ROOT / "data/logs.npz", allow_pickle=False) as a:
        ref = a["text"]
    for i in range(len(ref)):
        canvas = Image.new("L", (320, 192), 0)
        pen = ImageDraw.Draw(canvas)
        for j in range(6):
            style = "Bold" if j == 0 else ("Italic" if i % 2 else "Regular")
            font = ImageFont.truetype(
                str(ROOT / "fonts" / ("LiberationSerif-" + style + ".ttf")),
                int(rng.integers(16, 23)),
            )
            x = int(rng.integers(10, 28))
            y = 12 + j * 28 + int(rng.integers(-3, 4))
            text = (
                "Журнал измерений  " + str(i + 1)
                if not j
                else (
                    "Образец %02d     %d,%d мм"
                    % (rng.integers(10, 99), rng.integers(11, 99), rng.integers(0, 10))
                )
            )
            pen.text((x, y), text, font=font, fill=255)
            if j:
                match = re.search(r"[0-9]+,[0-9]", text)
                s = match.group()
                left = x + float(font.getlength(text[: match.start()]))
                l, t, r, b = font.getbbox(s)
                box = (int(left + l) - 2, y + t - 2, int(left + r) + 2, y + b + 2)
                yield (i + 1, j, s, s.replace(",", ""), *box)
        if not np.array_equal(np.array(canvas) >= 128, ref[i]):
            raise ValueError("Font rasterization differs. Use the distributed data/log_fields.csv")
        rng.integers(-9, 10, size=(192, 320), dtype=np.int8)


def write_fields(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    rows = list(fields())
    with path.open("w", encoding="utf-8", newline="") as out:
        wr = csv.writer(out)
        wr.writerow(["layout", "line", "value", "target", "left", "top", "right", "bottom"])
        wr.writerows(rows)


def journal_input():
    with (ROOT / "data/log_fields.csv").open(encoding="utf-8") as f:
        allrows = list(csv.DictReader(f))
    ims = []
    rows = []
    labels = []
    with np.load(ROOT / "data/logs.npz", allow_pickle=False) as z:
        for i in range(24, 32):
            for a, ink in enumerate(z["ink"]):
                for m, (width, axis) in enumerate(z["settings"]):
                    if width != -1 and not (axis == 2 and width in (0, 48)):
                        continue
                    n = len(ims)
                    ims.append(
                        (z["levels"][i, a, m].astype("int16") + z["noise"][i]).astype("uint8")
                    )
                    labels.append(z["text"][i])
                    for r in allrows[i * 5 : i * 5 + 5]:
                        box = tuple(int(r[k]) for k in ("left", "top", "right", "bottom"))
                        rows.append(
                            (n, i + 1, int(r["line"]), int(ink), int(width), r["target"], box)
                        )
    return np.stack(ims), np.stack(labels), rows


def run(args):
    torch.set_num_threads(args.threads)
    net = read_model(args.model, args.threads)
    x, truth, rows = journal_input()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "layout",
                "line",
                "ink",
                "width",
                "method",
                "seed",
                "target",
                "digits",
                "correct",
                "f1",
            ]
        )
        for name in METHODS:
            for k in (0,) if name in SINGLE else SEEDS:
                images = segment(x, name, k, args.weights)
                box_imgs = []
                fvals = []
                for n, layout, line, ink, width, val, (l, t, r, b) in rows:
                    field = images[n, t:b, l:r]
                    # Retain the aspect ratio, extend with near-background values at both sides.
                    img = Image.fromarray(field)
                    dw = max(img.width, 4 * img.height)
                    pad = (dw - img.width) // 2
                    field = np.pad(field, ((0, 0), (pad, dw - img.width - pad)), mode="edge")
                    box_imgs.append(
                        np.asarray(
                            Image.fromarray(field).resize((96, 24), Image.Resampling.BILINEAR)
                        )
                    )
                    fvals.append(
                        score(images[n, t:b, l:r] < 128, truth[n, t:b, l:r])[4]
                        if name not in ("gray", "corrected", "local")
                        else ""
                    )
                unique, idx = np.unique(np.stack(box_imgs), axis=0, return_inverse=True)
                ans = list(ocr(net, unique))
                matched = 0
                for row, ii, f1 in zip(rows, idx, fvals):
                    n, layout, line, ink, width, val, box = row
                    guess = ans[int(ii)][0]
                    matched += int(guess == val)
                    out.writerow(
                        [layout, line, ink, width, name, k, val, guess, int(guess == val), f1]
                    )
                f.flush()
                print(name, k, matched, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "cache/en_PP-OCRv5_rec_mobile.onnx")
    p.add_argument("--out", type=Path, default=ROOT / "rerun/journal_ocr.csv")
    p.add_argument("--make-labels", type=Path)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    a = p.parse_args()
    if a.make_labels:
        write_fields(a.make_labels)
    else:
        run(a)
