"""Public DIBCO releases. Download once, verify content and convert to grayscale."""

import argparse
import csv
import hashlib
import io
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SOURCE = {
    16: (
        "https://vc.ee.duth.gr/h-dibco2016/benchmark/",
        "DIBCO2016_dataset-original.zip",
        "DIBCO2016_dataset-GT.zip",
    ),
    17: ("https://vc.ee.duth.gr/dibco2017/benchmark/", "DIBCO2017_Dataset.7z", "DIBCO2017_GT.7z"),
    18: (
        "https://vc.ee.duth.gr/h-dibco2018/benchmark/",
        "dibco2018_Dataset.zip",
        "dibco2018-GT.zip",
    ),
}
N = {16: 10, 17: 20, 18: 10}
SHA256 = {
    "test16.zip": "32d431e7754ab733b3680434891b9dedb4f933609bf42e0e0ddc93baf7b89f85",
    "test17.7z": "eb0e76a590514fa5f4b46b9b7a70320b55d8232793da16372b8e9f4c4e960729",
    "test18.zip": "5a4eba97a2ffc3e7ef9bb231b9d40937a3275ebd01106d477a16fc719ca21e33",
    "truth16.zip": "b1316c7714ddca384aed4a8634120a3279fe09340b1a2b46e2aa234c484c6763",
    "truth17.7z": "6b8fc6eadd6190e7185a0da56c9181ac35b64723a2ad4d6de709a391d6ebdf45",
    "truth18.zip": "ed8d50e77ce4e08c690aa15cad2070172d67d4aa5a7a5f036edd8b47dca4d5f4",
}


def archive(folder, yr, gt, offline):
    root, orig, masks = SOURCE[yr]
    filename = masks if gt else orig
    local = ("truth" if gt else "test") + str(yr) + Path(filename).suffix
    where = folder / local
    if not where.exists():
        if offline:
            raise FileNotFoundError(where)
        print("Downloading", root + filename, flush=True)
        with urllib.request.urlopen(root + filename, timeout=100) as src:
            data = src.read()
        if hashlib.sha256(data).hexdigest() != SHA256[local]:
            raise ValueError("File changed: " + filename)
        where.write_bytes(data)
    if hashlib.sha256(where.read_bytes()).hexdigest() != SHA256[local]:
        raise ValueError("Checksum mismatch: " + local)
    return where


def bitmaps(src):
    if src.suffix == ".7z":
        import py7zr

        with tempfile.TemporaryDirectory() as temp:
            with py7zr.SevenZipFile(src, mode="r") as f:
                f.extractall(path=temp)
            return {p.name: p.read_bytes() for p in Path(temp).rglob("*.bmp")}
    with zipfile.ZipFile(src) as z:
        return {Path(p).name: z.read(p) for p in z.namelist() if p.endswith(".bmp")}


def prepare(root, offline=False):
    root.mkdir(exist_ok=True, parents=True)
    rows = []
    for yr, n in N.items():
        originals = bitmaps(archive(root, yr, False, offline))
        truth = bitmaps(archive(root, yr, True, offline))
        assert len(originals) == len(truth) == n
        for i in range(1, n + 1):
            a = np.array(Image.open(io.BytesIO(originals[f"{i}.bmp"])).convert("L"))
            y = np.array(Image.open(io.BytesIO(truth[f"{i}_gt.bmp"])).convert("L"))
            assert a.shape == y.shape and np.all((y == 0) | (y == 255))
            tag = f"{yr}-{i:02d}"
            assert 0 < (y == 0).mean() < 0.5
            np.savez(root / (tag + ".npz"), gray=a, text=y == 0)
            rows.append(
                (
                    tag,
                    a.shape[1],
                    a.shape[0],
                    int((y == 0).sum()),
                    hashlib.sha256(a.tobytes()).hexdigest(),
                    hashlib.sha256(y.tobytes()).hexdigest(),
                )
            )
    with (root / "pages.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["page", "width", "height", "text_pixels", "gray_sha256", "mask_sha256"])
        w.writerows(rows)
    print("Verified", len(rows), "scans and masks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.cache, args.offline)
