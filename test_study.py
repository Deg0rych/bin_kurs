"""Offline checks of the dataset, the six single-output checkpoints and the stored tables."""

import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from methods import score
from network import SEEDS, SIDES, features, load, predict
from report_stats import summarize


class Study(unittest.TestCase):
    def test_layouts(self):
        with np.load("data/logs.npz", allow_pickle=False) as z:
            self.assertEqual(z["levels"].shape, (32, 3, 13, 192, 320))
            self.assertEqual(len(set(a.tobytes() for a in z["text"])), 32)
            self.assertEqual(len(set(map(tuple, z["settings"]))), 13)
        log = pd.read_csv("tables/log.csv")
        self.assertEqual(set(log.page), {f"L{x}" for x in range(25, 33)})
        scan = pd.read_csv("tables/scan.csv")
        self.assertEqual(
            set(scan.page),
            {f"17-{x:02}" for x in range(1, 21)} | {f"18-{x:02}" for x in range(1, 11)},
        )

    def test_predictions(self):
        torch.set_num_threads(4)
        with np.load("data/logs.npz") as z:
            a = (z["levels"][24, 1, 2].astype(np.int16) + z["noise"][24]).astype(np.uint8)
            y = z["text"][24]
        df = pd.read_csv("tables/log.csv").query(
            "page=='L25' and ink==128 and width==0 and axis==1"
        )
        for k in SEEDS:
            for side in SIDES:
                net = load(f"weights/{side}_{k}.pt")
                self.assertEqual(sum(p.numel() for p in net.parameters()), 29849)
                row = df[(df.method == side) & (df.seed == k)].iloc[0]
                mask = predict(net, features(a))
                self.assertAlmostEqual(row.f1, score(mask, y)[4], delta=0.05)

    def test_tables(self):
        with TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(temp)
            for name in ["scan.csv", "log.csv"]:
                (folder / name).write_bytes((Path("tables") / name).read_bytes())
            summarize(folder)
            for file in folder.glob("*.csv"):
                pd.testing.assert_frame_equal(
                    pd.read_csv(Path("tables") / file.name), pd.read_csv(file)
                )
        v = pd.read_csv("tables/scan_mean.csv").query("width==0").set_index("method")
        self.assertEqual(v.loc["shadow", "f1"].round(2), 76.95)
        self.assertEqual(v.loc["plain", "f1"].round(2), 73.11)
        self.assertEqual(v.loc["pair", "band_f1"].round(2), 70.91)
        t = (
            pd.read_csv("tables/scan_effects.csv")
            .query("base=='plain' and width==0 and contrast=='difference'")
            .iloc[0]
        )
        self.assertEqual(t.wins, 20)
        self.assertEqual(round(t.delta, 2), 3.84)


if __name__ == "__main__":
    unittest.main()
