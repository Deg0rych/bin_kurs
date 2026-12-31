"""Extract only the isolated numeric fields of official CORD-v2 test and validation splits."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

H, W = 24, 96
CATS = ("menu.price", "menu.unitprice", "sub_total.subtotal_price", "total.total_price")
SOURCE = (
    "test-00000-of-00001-9c204eb3f4e11791",
    "51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7",
)


def csvout(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


VALIDATION = (
    "validation-00000-of-00001-cc3c5779fe22e8ca",
    "0d0f6dac11fdcc549de2746aa9f53136a3bc22a2a1aff2b0b847f7622ad60c15",
)


def source_path(folder, split):
    name, digest = SOURCE if split == "test" else VALIDATION
    p = Path(folder) / (split + ".parquet")
    if not p.exists():
        import urllib.request

        url = (
            "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/main/data/"
            + name
            + ".parquet"
        )
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, p)
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    return p


def dedup(folder, output):
    """Find near-identical pages. Keep the first occurrence, test before validation."""
    import pyarrow.parquet as pq

    known = []
    ignored = set()
    collisions = []
    for split in ("test", "validation"):
        path = source_path(folder, split)
        for i, batch in enumerate(pq.ParquetFile(path).iter_batches(1, columns=["image"])):
            source = batch.to_pylist()[0]["image"]["bytes"]
            with Image.open(io.BytesIO(source)) as image:
                thumb = image.convert("L").resize((48, 80), Image.Resampling.BICUBIC)
            small = np.asarray(thumb, dtype=np.float64)
            hit = None
            for sp, idx, item in known:
                value = np.abs(small - item).mean()
                if value < 1.0:
                    hit = (sp, idx, value)
                    break
            if hit is None:
                known.append((split, i, small))
            else:
                if split == "test":
                    raise ValueError("The main set has changed")
                ignored.add(i)
                collisions.append(
                    dict(
                        original_split=hit[0],
                        original=hit[1],
                        excluded_split=split,
                        excluded=i,
                        mae=hit[2],
                    )
                )
    if collisions:
        csvout(output / "duplicates.csv", collisions)
    return ignored


def cord(folder, output, split="test"):
    import pyarrow.parquet as pq

    tag = "cord_fields" if split == "test" else "cord_validation"
    output.mkdir(exist_ok=True, parents=True)
    p = source_path(folder, split)
    dropped = dedup(folder, output) if split == "validation" else set()
    rows = []
    photos = []
    labels = []
    n = 0
    for batch in pq.ParquetFile(p).iter_batches(4):
        for row in batch.to_pylist():
            if n in dropped:
                n += 1
                continue
            g = json.loads(row["ground_truth"])
            page = Image.open(io.BytesIO(row["image"]["bytes"])).convert("L")
            wh = g["meta"]["image_size"]
            assert page.size == (wh["width"], wh["height"])
            for j, line in enumerate(g["valid_line"]):
                if line["category"] not in CATS:
                    continue
                for k, word in enumerate(line["words"]):
                    if word["is_key"]:
                        continue
                    t = word["text"].strip()
                    if not re.fullmatch(r"[1-9][0-9]{0,2}[.,]?[0-9]{3}", t):
                        continue
                    q = word["quad"]
                    xs = [q["x" + str(v)] for v in (1, 2, 3, 4)]
                    ys = [q["y" + str(v)] for v in (1, 2, 3, 4)]
                    box = (
                        max(0, min(xs)),
                        max(0, min(ys)),
                        min(page.width, max(xs) + 1),
                        min(page.height, max(ys) + 1),
                    )
                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue
                    im = page.crop(box).resize((W, H), Image.Resampling.BILINEAR)
                    photos.append(np.asarray(im))
                    labels.append(re.sub("[.,]", "", t))
                    rows.append(
                        dict(
                            id=len(rows),
                            receipt=n,
                            original_id=g["meta"]["image_id"],
                            line=j,
                            word=k,
                            category=line["category"],
                            raw=t,
                            target=labels[-1],
                            x1=box[0],
                            y1=box[1],
                            x2=box[2],
                            y2=box[3],
                        )
                    )
            n += 1
    csvout(output / f"{tag}.csv", rows)
    np.savez_compressed(
        output / f"{tag}.npz", x=np.stack(photos), y=labels, doc=[r["receipt"] for r in rows]
    )
    print(
        split, n, "receipts;", len(set(r["receipt"] for r in rows)), "selected;", len(rows), "crops"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path("cache"))
    p.add_argument("--output", type=Path, default=Path("rerun/data"))
    p.add_argument("--split", choices=["test", "validation"], default="test")
    a = p.parse_args()
    cord(a.folder, a.output, a.split)
