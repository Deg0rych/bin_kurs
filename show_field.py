"""Recognize one annotated field with and without the two-head network."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from exposure import estimate
from receipt_eval import ROOT, condition, ocr, read_model, readset, segment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--id", type=int, default=76, help="Field index in data/cord_fields.csv")
    p.add_argument("--width", type=int, choices=[-1, 0, 48], default=0)
    p.add_argument("--seed", type=int, choices=[41, 42, 43], default=41)
    p.add_argument("--model", type=Path, default=ROOT / "cache/en_PP-OCRv5_rec_mobile.onnx")
    p.add_argument("--out", type=Path, default=ROOT / "rerun/demo")
    args = p.parse_args()
    torch.set_num_threads(1)
    x, y, docs = readset()
    i = args.id
    if i < 0 or i >= len(y):
        p.error(f"--id must lie in 0..{len(y) - 1}")
    src = x[i : i + 1]
    dark = condition(src, args.width)
    images = {
        "original": src,
        "gray": dark,
        "joint": segment(dark, "joint", args.seed),
        "corrected": segment(dark, "corrected", args.seed),
        "scaled": estimate(dark, args.seed),
    }
    folder = args.out / f"field_{i}_w{args.width}_seed{args.seed}"
    folder.mkdir(exist_ok=True, parents=True)
    print(f"CORD test, чек {docs[i]}, поле {i}. Разметка {y[i]}")
    for method, array in images.items():
        Image.fromarray(array[0]).save(folder / f"{method}.png")
    print(folder)
    model = read_model(args.model, 1)
    for method, array in images.items():
        digits, _ = next(ocr(model, array))
        print(f"{method:10} {digits or '—':10} {('совпало' if y[i] == digits else 'ошибка')}")


if __name__ == "__main__":
    main()
