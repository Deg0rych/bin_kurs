"""Offline checks of the labeled regions, joint network and OCR summaries."""

import contextlib
import io
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from exposure import estimate
from flag_fields import audit
from illumination import light_maps, load_joint
from ocr_stats import summarize
from receipt_eval import ROOT, condition, readset, segment


class ReadoutTest(unittest.TestCase):
    def test_crops(self):
        labels = pd.read_csv("data/log_fields.csv")
        self.assertEqual(len(labels), 160)
        self.assertEqual(sum(labels.layout >= 25), 40)
        self.assertEqual(len(labels.drop_duplicates(["layout", "line"])), 160)
        seen = set()
        for split, name, count in [
            ("test", "cord_fields", 413),
            ("validation", "cord_validation", 386),
        ]:
            x, y, doc = readset(split)
            rows = pd.read_csv(f"data/{name}.csv", dtype={"target": str})
            self.assertEqual(x.shape, (count, 24, 96))
            self.assertEqual(len(set(doc)), 95)
            np.testing.assert_array_equal(y, rows.target)
            np.testing.assert_array_equal(doc, rows.receipt)
            np.testing.assert_array_equal(rows.id, np.arange(count))
            crops = {im.tobytes() for im in x}
            self.assertFalse(seen & crops)
            seen.update(crops)
        dup = pd.read_csv("data/duplicates.csv")
        self.assertEqual(len(dup), 3)
        self.assertFalse(set(doc) & set(dup.excluded))

    def test_heads(self):
        torch.set_num_threads(1)
        fields = light_maps()
        self.assertEqual(len(fields), 13)
        self.assertTrue(np.all(fields[0] == 1))
        self.assertTrue(0 <= fields.min() and fields.max() <= 1)
        images = condition(readset()[0][[4, 76, 14]], 0)
        for seed in (41, 42, 43):
            net = load_joint(ROOT / "weights", seed)
            self.assertEqual(sum(p.numel() for p in net.parameters()), 29858)
            for method in ("plain", "shadow", "joint"):
                mask = segment(images, method, seed)
                self.assertEqual(mask.shape, images.shape)
                self.assertTrue(np.isin(mask, [0, 255]).all())
            out = estimate(images, seed)
            self.assertEqual(out.dtype, np.uint8)
            self.assertTrue(np.all(out >= images))

    def test_accuracy(self):
        path = ROOT / "tables"
        with TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            work = Path(temp)
            for name in ["receipts.csv", "journal_ocr.csv", "validation.csv", "exposure.csv"]:
                shutil.copy(path / name, work / name)
            audit(work)
            for name in ("review.csv", "review_fields.csv"):
                pd.testing.assert_frame_equal(pd.read_csv(path / name), pd.read_csv(work / name))
            summarize(work)
            for key in ["means", "runs", "effects", "flips"]:
                name = "ocr_" + key + ".csv"
                pd.testing.assert_frame_equal(pd.read_csv(path / name), pd.read_csv(work / name))
            a = (
                pd.read_csv(work / "ocr_means.csv")
                .query("source=='cord' and width==0")
                .set_index("method")
            )
            self.assertAlmostEqual(a.loc["gray", "accuracy"], 100 * 371 / 413)
            self.assertEqual(round(a.loc["scaled", "accuracy"], 2), 80.63)
            self.assertEqual(round(a.loc["shadow", "accuracy"], 2), 58.19)


if __name__ == "__main__":
    unittest.main()
