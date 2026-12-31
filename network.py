"""Compact U-shaped segmenter. Training and inference work on CPU."""

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from torch import nn
from torch.nn import functional as F

SEEDS = (41, 42, 43)
SIDES = ("plain", "shadow")


def block(ni, no):
    layers = []
    for cin in (ni, no):
        layers += [
            nn.Conv2d(cin, no, 3, padding=1, bias=False),
            nn.BatchNorm2d(no),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1, self.enc2 = block(2, 8), block(8, 16)
        self.mid = block(16, 32)
        self.dec2, self.dec1 = block(48, 16), block(24, 8)
        self.out = nn.Conv2d(8, 1, 1)

    def decode(self, x):
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        z = self.mid(F.max_pool2d(b, 2))
        z = self.dec2(torch.cat((b, F.interpolate(z, scale_factor=2)), 1))
        z = self.dec1(torch.cat((a, F.interpolate(z, scale_factor=2)), 1))
        return z

    def forward(self, x):
        return self.out(self.decode(x))[:, 0]


def features(gray):
    x = gray.astype(np.float32)
    mean = uniform_filter(x, size=25, mode="nearest")
    return np.stack((x / 127.5 - 1, (mean - x) / 64), axis=-1)


def load(path):
    net = SmallUNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(memory_format=torch.channels_last).eval()


@torch.inference_mode()
def predict(net, features_hw, tile=512):
    """Tile with overlap. Internal tile boundaries are 24 pixels from the output."""
    h, w = features_hw.shape[:2]
    x = np.pad(features_hw, ((0, (-h) % 4), (0, (-w) % 4), (0, 0)), mode="edge")
    a = torch.from_numpy(x).permute(2, 0, 1)[None]
    mask = np.zeros((h, w), bool)
    for i in range(0, h, tile):
        for j in range(0, w, tile):
            y, z = max(i - 24, 0), max(j - 24, 0)
            pred = net(
                a[:, :, y : i + tile + 24, z : j + tile + 24].contiguous(
                    memory_format=torch.channels_last
                )
            )[0]
            mask[i : i + tile, j : j + tile] = (
                pred[i - y : min(i + tile, h) - y, j - z : min(j + tile, w) - z].numpy() >= 0
            )
    return mask
