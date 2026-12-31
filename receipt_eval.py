"""Apply a fixed OCR recognizer to the same fields before/after segmentation."""

import argparse
import csv
import hashlib
import re
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from methods import distance, moments, shade
from network import SEEDS, features, load

ROOT = Path(__file__).resolve().parent
MODEL_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx"
DIGEST = "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8"
METHODS = ("gray", "sauvola", "plain", "shadow", "local", "joint", "corrected")
SINGLE = ("gray", "sauvola", "local")


def readset(split="test"):
    name = "cord_fields" if split == "test" else "cord_validation"
    with np.load(ROOT / f"data/{name}.npz", allow_pickle=False) as z:
        return z["x"], z["y"], z["doc"]


def read_model(path, threads):
    import onnxruntime as ort

    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(MODEL_URL, timeout=120) as h:
            raw = h.read()
        if hashlib.sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Unexpected checkpoint")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected checkpoint")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    s = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    chars = [""] + s.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    assert len(chars) == s.get_outputs()[0].shape[-1], len(chars)
    return s, chars


def ocr(net, imgs):
    session, alphabet = net
    for start in range(0, len(imgs), 16):
        rows = imgs[start : start + 16]
        data = np.zeros((len(rows), 3, 48, 320), dtype=np.float32)
        for k, x in enumerate(rows):
            im = Image.fromarray(x).resize((192, 48), Image.Resampling.BILINEAR)
            data[k, :, :, :192] = np.asarray(im, dtype=np.float32) / 127.5 - 1
        probs = session.run(None, {"x": data})[0]
        for prob in probs:
            arg = prob.argmax(axis=1)
            active = (arg != 0) & (arg != np.r_[-1, arg[:-1]])
            text = "".join(alphabet[t] for t in arg[active])
            conf = float(prob.max(1)[active].mean()) if active.any() else 0.0
            yield re.sub("[^0-9]", "", text), conf


def condition(x, w):
    d = distance(x.shape[-2:], (3, 4), offset=0.07 * x.shape[1])
    return x if w < 0 else shade(x, d, w)


def segment(x, method, seed=0, weights=ROOT / "weights"):
    if method not in METHODS:
        raise ValueError(method)
    if method in ("joint", "corrected"):
        from illumination import apply_joint

        mask, image = apply_joint(x, seed, weights)
        return mask if method == "joint" else image
    if method == "local":
        return np.stack(
            [
                np.rint(np.minimum(255.0, 216.0 * im / np.maximum(1.0, moments(im)[0]))).astype(
                    np.uint8
                )
                for im in x
            ]
        )
    if method == "gray":
        return x
    if method == "sauvola":
        masks = []
        for im in x:
            m, s = moments(im)
            masks.append(im <= m * (1 + 0.2 * (s / 128 - 1)))
        return np.uint8(~np.stack(masks)) * 255
    net = load(weights / f"{method}_{seed}.pt")
    with torch.inference_mode():
        b = torch.from_numpy(np.stack([features(im) for im in x])).permute(0, 3, 1, 2)
        return (torch.cat([net(part) for part in b.split(32)]) < 0).numpy().astype(np.uint8) * 255


def compute(path, out, threads, split, weights):
    torch.set_num_threads(threads)
    x, y, doc = readset(split)
    model = read_model(path, threads)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            ["id", "receipt", "width", "method", "seed", "target", "digits", "score", "correct"]
        )
        for width in (-1, 0, 48):
            source = condition(x, width)
            for name in METHODS if split == "test" else ("gray", "local", "corrected"):
                for k in (0,) if name in SINGLE else SEEDS:
                    passed = segment(source, name, k, weights)
                    res = list(ocr(model, passed))
                    for i, (guess, conf) in enumerate(res):
                        wr.writerow(
                            [
                                i,
                                doc[i],
                                width,
                                name,
                                k,
                                y[i],
                                guess,
                                f"{conf:.7f}",
                                int(y[i] == guess),
                            ]
                        )
                    print(
                        width,
                        name,
                        k,
                        sum(guess == truth for (guess, _), truth in zip(res, y)),
                        flush=True,
                    )
                    f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "cache/en_PP-OCRv5_rec_mobile.onnx")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    a = p.parse_args()
    out = a.out or ROOT / "rerun" / ("receipts.csv" if a.split == "test" else "validation.csv")
    compute(a.model, out, a.threads, a.split, a.weights)
