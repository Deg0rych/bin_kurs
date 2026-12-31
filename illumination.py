"""Joint text segmentation and illumination estimation. No receipt is used in training."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from methods import DIRECTIONS, distance
from network import SEEDS, SmallUNet, features
from train_net import batch, samples

ROOT = Path(__file__).resolve().parent


class JointNet(SmallUNet):
    def __init__(self):
        super().__init__()
        self.light = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        z = self.decode(x)
        return self.out(z)[:, 0], self.light(z)[:, 0].sigmoid()


def light_maps():
    """Return 2*a-1, where a is the attenuation factor before integer rounding."""
    with np.load(ROOT / "data/logs.npz", allow_pickle=False) as z:
        settings = z["settings"]
        shape = z["text"].shape[1:]
    maps = []
    for width, axis in settings:
        if width < 0:
            maps.append(np.ones(shape))
        else:
            d = distance(shape, DIRECTIONS[axis])
            maps.append((d >= 0) if width == 0 else np.clip(0.5 + d / width, 0, 1))
    return np.stack(maps).astype(np.float32)


def fit(real, sim, lights, seed, out, steps=600):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = JointNet().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0003)
    trace = []
    for step in range(1, steps + 1):
        x, y, field = batch(rng, real, sim, "shadow", lights=lights)
        logits, light = net(x)
        p = logits.sigmoid()
        dice = (2 * (y * p).sum() + 1) / (p.sum() + y.sum() + 1)
        seg = F.binary_cross_entropy_with_logits(logits, y) + 1 - dice
        # Ground truth for lighting is available only on the last four (synthetic) crops.
        reg = F.mse_loss(light[4:], field)
        loss = seg + reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        trace.append([step, loss.item(), dice.item(), reg.item()])
        if step % 100 == 0:
            print(seed, step, np.mean(trace[-100:], axis=0)[1:], flush=True)
    torch.save(net.state_dict(), out / f"joint_{seed}.pt")
    np.savetxt(
        out / f"joint_{seed}.csv",
        trace,
        delimiter=",",
        header="step,loss,soft_dice,light_mse",
        comments="",
        fmt=["%d", "%.8f", "%.8f", "%.8f"],
    )


def load_joint(weights, seed):
    net = JointNet()
    net.load_state_dict(
        torch.load(Path(weights) / f"joint_{seed}.pt", map_location="cpu", weights_only=True)
    )
    return net.to(memory_format=torch.channels_last).eval()


@torch.inference_mode()
def apply_joint(images, seed, weights=ROOT / "weights"):
    net = load_joint(weights, seed)
    xs = torch.from_numpy(np.stack([features(im) for im in images])).permute(0, 3, 1, 2)
    pred = [net(x) for x in xs.split(16)]
    masks = (torch.cat([pair[0] for pair in pred]) < 0).numpy().astype(np.uint8) * 255
    light = torch.cat([pair[1] for pair in pred]).numpy()
    restored = np.rint(np.minimum(255, 2.0 * images.astype(np.float32) / (1.0 + light))).astype(
        np.uint8
    )
    return masks, restored


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("rerun/weights"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    print("parameters", sum(p.numel() for p in JointNet().parameters()), flush=True)
    real, sim = samples()
    lights = light_maps()
    for seed in args.seeds:
        fit(real, sim, lights, seed, args.out)
