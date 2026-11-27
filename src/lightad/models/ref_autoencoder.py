"""Reference baseline: small convolutional autoencoder on normal tiles.

Anomaly map = per-pixel squared reconstruction error (mean over RGB),
average-pooled to 1/4 resolution so it is stitched exactly like EfficientAD.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _down(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def _up(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class RefAutoencoder(nn.Module):
    """256x256 -> 8x8xlatent -> 256x256."""

    def __init__(self, latent_channels: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            _down(3, 32), _down(32, 64), _down(64, 128), _down(128, 128), _down(128, 128),
            nn.Conv2d(128, latent_channels, 3, 1, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 128, 3, 1, 1), nn.ReLU(inplace=True),
            _up(128, 128), _up(128, 128), _up(128, 64), _up(64, 32),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(self(x), x)

    @torch.no_grad()
    def raw_maps(self, x: torch.Tensor) -> torch.Tensor:
        err = ((self(x) - x) ** 2).mean(dim=1, keepdim=True)
        return F.avg_pool2d(err, kernel_size=4, stride=4)

    def combine(self, raw):
        return raw[0]
