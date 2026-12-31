"""Run one trained network on a file or on a supplied held-out example."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from network import features, load, predict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights/shadow_41.pt"))
    parser.add_argument("--output", type=Path, default=Path("rerun/mask.png"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.input is None:
        with np.load("data/logs.npz") as z:
            a = (z["levels"][24, 1, 2].astype(np.int16) + z["noise"][24]).astype(np.uint8)
            Image.fromarray(a).save(args.output.with_name("L25_input.png"))
            Image.fromarray(255 * (~z["text"][24]).astype(np.uint8)).save(
                args.output.with_name("L25_truth.png")
            )
    else:
        with Image.open(args.input) as im:
            a = np.array(im.convert("L"))
    torch.set_num_threads(4)
    mask = predict(load(args.weights), features(a))
    Image.fromarray(255 * (~mask).astype(np.uint8)).save(args.output)
    print(args.output)
