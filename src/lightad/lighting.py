"""Lighting adjustments (the team intervention: extra brightness/contrast) and native EfficientAD AE jitter.

All random draws are made up front from dedicated numpy streams, so for a fixed
seed every setting (S00/S10/S01/S11) sees exactly the same crops, ImageNet
images, native jitter and (when enabled) the same brightness/contrast factors.
Only which factors are *applied* differs between settings.

Seed streams, all derived from the run seed:
    torch.manual_seed(seed)          -> model initialisation, dropout
    default_rng([seed, 1])           -> crop positions, ImageNet sampling, grayscale
    default_rng([seed, 2])           -> native EfficientAD autoencoder ColorJitter
    default_rng([seed, 3])           -> extra brightness/contrast (this study)
"""
from __future__ import annotations

import numpy as np
import torch
import torchvision.transforms.functional as TF

STREAM_SAMPLING, STREAM_NATIVE, STREAM_PHOTOMETRIC = 1, 2, 3


def setting_flags(cfg: dict, setting: str) -> tuple[bool, bool]:
    if setting not in cfg["settings"]:
        raise KeyError(f"Unknown setting {setting}; choose from {list(cfg['settings'])}")
    s = cfg["settings"][setting]
    return bool(s["brightness"]), bool(s["contrast"])


def draw_photometric(n: int, seed: int, low: float, high: float) -> dict:
    rng = np.random.default_rng([seed, STREAM_PHOTOMETRIC])
    return {
        "aug_gate": rng.random(n).astype(np.float32),
        "aug_b": rng.uniform(low, high, n).astype(np.float32),
        "aug_c": rng.uniform(low, high, n).astype(np.float32),
    }


def draw_native_jitter(n: int, seed: int, strength: float) -> dict:
    rng = np.random.default_rng([seed, STREAM_NATIVE])
    return {
        "nat_choice": rng.integers(0, 3, n).astype(np.int64),  # 0 bright, 1 contrast, 2 saturation
        "nat_factor": rng.uniform(1 - strength, 1 + strength, n).astype(np.float32),
    }


def apply_photometric(img: torch.Tensor, gate: float, b: float, c: float,
                      use_b: bool, use_c: bool, apply_p: float) -> torch.Tensor:
    """img: (3,H,W) float in [0,1]. Brightness then contrast, one shared gate."""
    if not (use_b or use_c) or gate >= apply_p:
        return img
    if use_b:
        img = TF.adjust_brightness(img, float(b))
    if use_c:
        img = TF.adjust_contrast(img, float(c))
    return img


def apply_native_jitter(img: torch.Tensor, choice: int, factor: float) -> torch.Tensor:
    """Native EfficientAD: RandomChoice of ColorJitter(brightness|contrast|saturation=0.2)."""
    if choice == 0:
        return TF.adjust_brightness(img, float(factor))
    if choice == 1:
        return TF.adjust_contrast(img, float(factor))
    return TF.adjust_saturation(img, float(factor))
