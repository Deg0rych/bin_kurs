"""Paired trials. Only illumination of the synthetic examples changes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from network import SEEDS, SIDES, SmallUNet, features


def samples():
    real = []
    for i in range(1, 11):
        with np.load(f"cache/16-{i:02}.npz") as a:
            real.append((features(a["gray"]), a["text"]))
    with np.load("data/logs.npz") as a:
        imgs = (a["levels"][:24].astype(np.int16) + a["noise"][:24, None, None]).astype(np.uint8)
        text = a["text"][:24]
    sim = {(i, j, m): (features(imgs[i, j, m]), text[i]) for i, j, m in np.ndindex(24, 3, 13)}
    return real, sim


def batch(rng, real, sim, side, size=80, lights=None):
    inputs, targets, illum = [], [], []
    for k in range(8):
        if k < 4:
            x, y = real[rng.integers(10)]
        else:
            i, j, m = rng.integers([24, 3, 13])
            x, y = sim[i, j, m if side == "shadow" else 0]
        r, c = rng.integers(np.array(y.shape) - size + 1)
        sl = np.s_[r : r + size, c : c + size]
        if lights is not None and k >= 4:
            illum.append(lights[m][sl])
        inputs.append(x[sl])
        targets.append(y[sl])
    pair = (
        torch.from_numpy(np.stack(inputs)).permute(0, 3, 1, 2),
        torch.from_numpy(np.stack(targets)).float(),
    )
    if lights is not None:
        return (*pair, torch.from_numpy(np.stack(illum)))
    return pair


def train(real, sim, seed, side, out, steps=600):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SmallUNet().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0003)
    hist = []
    for n in range(1, steps + 1):
        x, y = batch(rng, real, sim, side)
        logits = net(x)
        p = logits.sigmoid()
        dice = (2 * (y * p).sum() + 1) / (p.sum() + y.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(logits, y) + 1 - dice
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        hist.append([n, float(loss.detach()), float(dice.detach())])
        if n % 100 == 0:
            print(seed, side, n, np.array(hist)[-100:, 1:].mean(0), flush=True)
    torch.save(net.state_dict(), out / f"{side}_{seed}.pt")
    np.savetxt(
        out / f"{side}_{seed}.csv",
        hist,
        delimiter=",",
        header="step,loss,soft_dice",
        comments="",
        fmt=["%d", "%.8f", "%.8f"],
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--out", type=Path, default=Path("rerun/weights"))
    arg.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = arg.parse_args()
    torch.set_num_threads(4)
    a.out.mkdir(exist_ok=True, parents=True)
    real, sim = samples()
    print("parameters", sum(x.numel() for x in SmallUNet().parameters()), flush=True)
    for seed in a.seeds:
        for side in SIDES:
            train(real, sim, seed, side, a.out)
