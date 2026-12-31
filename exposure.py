"""Match the 90th percentile to the nominal paper level only at network input."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from illumination import load_joint
from network import SEEDS, features
from receipt_eval import ROOT, condition, ocr, read_model, readset


@torch.inference_mode()
def estimate(images, seed, weights=ROOT / "weights"):
    top = np.percentile(images, 90, axis=(1, 2), keepdims=True)
    scaled = np.rint(np.minimum(255, 216.0 * images / np.maximum(1.0, top))).astype("uint8")
    net = load_joint(weights, seed)
    xs = torch.from_numpy(np.stack([features(im) for im in scaled])).permute(0, 3, 1, 2)
    light = torch.cat([net(batch)[1] for batch in xs.split(16)]).numpy()
    return np.rint(np.minimum(255, 2.0 * images.astype(np.float32) / (1.0 + light))).astype("uint8")


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model = read_model(args.model, args.threads) if not args.errors_only else None
    with (args.out / ("exposure_check.csv" if args.errors_only else "exposure.csv")).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "source",
                "id",
                "receipt",
                "width",
                "method",
                "seed",
                "target",
                "digits",
                "score",
                "correct",
                "mae",
            ]
        )
        for split in ("test", "validation"):
            x, labels, receipt = readset(split)
            for width in (0, -1, 48):
                shaded = condition(x, width)
                for seed in SEEDS:
                    y = estimate(shaded, seed, args.weights)
                    errors = np.abs(y.astype(np.int16) - x).mean(axis=(1, 2))
                    ans = list(ocr(model, y)) if model is not None else [("", 0.0)] * len(x)
                    for i, (digits, conf) in enumerate(ans):
                        w.writerow(
                            [
                                "cord" if split == "test" else split,
                                i,
                                receipt[i],
                                width,
                                "scaled",
                                seed,
                                labels[i],
                                digits,
                                f"{conf:.7f}",
                                int(digits == labels[i]) if model else "",
                                errors[i],
                            ]
                        )
                    print(
                        split,
                        width,
                        seed,
                        round(errors.mean(), 3),
                        sum(s == t for (s, _), t in zip(ans, labels)) if model else "-",
                        flush=True,
                    )
                    f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "rerun")
    p.add_argument("--model", type=Path, default=ROOT / "cache/en_PP-OCRv5_rec_mobile.onnx")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    p.add_argument("--errors-only", action="store_true")
    run(p.parse_args())
