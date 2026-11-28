"""EfficientAD-S (Batzner et al., WACV 2024), following the Anomalib torch model.

Teacher / student: small Patch Description Network (PDN), no padding.
Autoencoder: Anomalib-style encoder/decoder. The decoder's final resize is set
from the teacher's feature size so both branches always align.
The frozen teacher loads Anomalib's released `pretrained_teacher_small.pth`.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def imagenet_norm(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


class SmallPDN(nn.Module):
    def __init__(self, out_channels: int, padding: bool = False) -> None:
        super().__init__()
        p = 1 if padding else 0
        self.conv1 = nn.Conv2d(3, 128, kernel_size=4, stride=1, padding=3 * p)
        self.conv2 = nn.Conv2d(128, 256, kernel_size=4, stride=1, padding=3 * p)
        self.conv3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1 * p)
        self.conv4 = nn.Conv2d(256, out_channels, kernel_size=4, stride=1, padding=0)
        self.avgpool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * p)
        self.avgpool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = imagenet_norm(x)
        x = self.avgpool1(F.relu(self.conv1(x)))
        x = self.avgpool2(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        return self.conv4(x)


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enconv1 = nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1)
        self.enconv2 = nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1)
        self.enconv3 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.enconv4 = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.enconv5 = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.enconv6 = nn.Conv2d(64, 64, kernel_size=8, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in (self.enconv1, self.enconv2, self.enconv3, self.enconv4, self.enconv5):
            x = F.relu(conv(x))
        return self.enconv6(x)


class Decoder(nn.Module):
    def __init__(self, out_channels: int, img_size: int, feat_size: int) -> None:
        super().__init__()
        s = img_size
        # Intermediate sizes as in Anomalib (for 256: 3, 8, 15, 32, 63, 127).
        self.sizes = [s // 64 - 1, s // 32, s // 16 - 1, s // 8, s // 4 - 1, s // 2 - 1]
        # deconv7 (k4, p2) adds one pixel, so resize to feat_size - 1.
        self.last_size = feat_size - 1
        self.deconvs = nn.ModuleList(
            [nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2) for _ in range(7)])
        self.deconv8 = nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1)
        self.dropouts = nn.ModuleList([nn.Dropout(p=0.2) for _ in range(6)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, size in enumerate(self.sizes):
            x = F.interpolate(x, size=(size, size), mode="bilinear")
            x = self.dropouts[i](F.relu(self.deconvs[i](x)))
        x = F.interpolate(x, size=(self.last_size, self.last_size), mode="bilinear")
        x = F.relu(self.deconvs[6](x))
        return self.deconv8(x)


class AutoEncoder(nn.Module):
    def __init__(self, out_channels: int, img_size: int, feat_size: int) -> None:
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder(out_channels, img_size, feat_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(imagenet_norm(x)))


def pdn_feature_size(img_size: int) -> int:
    with torch.no_grad():
        return SmallPDN(8)(torch.zeros(1, 3, img_size, img_size)).shape[-1]


class EfficientAD(nn.Module):
    def __init__(self, out_channels: int = 384, tile_size: int = 256) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.tile_size = tile_size
        self.feat_size = pdn_feature_size(tile_size)
        self.teacher = SmallPDN(out_channels)
        self.student = SmallPDN(2 * out_channels)
        self.ae = AutoEncoder(out_channels, tile_size, self.feat_size)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.register_buffer("t_mean", torch.zeros(1, out_channels, 1, 1))
        self.register_buffer("t_std", torch.ones(1, out_channels, 1, 1))
        # Map normalisation quantiles (fit on validation normals after training).
        self.register_buffer("q_st", torch.tensor([0.0, 1.0]))
        self.register_buffer("q_ae", torch.tensor([0.0, 1.0]))

    def trainable_parameters(self):
        return list(self.student.parameters()) + list(self.ae.parameters())

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()  # teacher is always frozen
        return self

    @torch.no_grad()
    def teacher_features(self, x: torch.Tensor) -> torch.Tensor:
        return (self.teacher(x) - self.t_mean) / self.t_std

    # ------------------------------------------------------------ training
    def losses(self, img: torch.Tensor, img_ae: torch.Tensor, img_inet: torch.Tensor,
               hard_quantile: float = 0.999) -> dict:
        C = self.out_channels
        t_st = self.teacher_features(img)
        s_st = self.student(img)[:, :C]
        dist_st = (t_st - s_st) ** 2
        d_hard = torch.quantile(dist_st.flatten(), hard_quantile)
        loss_hard = dist_st[dist_st >= d_hard].mean()
        loss_penalty = (self.student(img_inet)[:, :C] ** 2).mean()

        ae_out = self.ae(img_ae)
        t_ae = self.teacher_features(img_ae)
        s_ae = self.student(img_ae)[:, C:]
        loss_ae = ((t_ae - ae_out) ** 2).mean()
        loss_stae = ((ae_out - s_ae) ** 2).mean()
        total = loss_hard + loss_penalty + loss_ae + loss_stae
        return {"loss": total, "loss_hard": loss_hard, "loss_penalty": loss_penalty,
                "loss_ae": loss_ae, "loss_stae": loss_stae}

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def raw_maps(self, x: torch.Tensor) -> torch.Tensor:
        """(B,3,t,t) -> (B,2,t/4,t/4): un-normalised student-teacher and AE maps."""
        C = self.out_channels
        t = self.teacher_features(x)
        s = self.student(x)
        a = self.ae(x)
        map_st = ((t - s[:, :C]) ** 2).mean(dim=1, keepdim=True)
        map_ae = ((a - s[:, C:]) ** 2).mean(dim=1, keepdim=True)
        maps = F.pad(torch.cat([map_st, map_ae], dim=1), (4, 4, 4, 4))
        out = self.tile_size // 4
        if maps.shape[-1] != out:
            maps = F.interpolate(maps, size=(out, out), mode="bilinear")
        return maps

    def combine(self, raw):
        """Normalise and average the two maps. Works on tensors or numpy (2,H,W)."""
        st, ae = raw[0], raw[1]
        q_st = [float(v) for v in self.q_st]
        q_ae = [float(v) for v in self.q_ae]
        st = 0.1 * (st - q_st[0]) / (q_st[1] - q_st[0] + 1e-12)
        ae = 0.1 * (ae - q_ae[0]) / (q_ae[1] - q_ae[0] + 1e-12)
        return 0.5 * st + 0.5 * ae


# ---------------------------------------------------------------- teacher weights
def load_teacher_weights(teacher: SmallPDN, path: str | Path) -> None:
    """Load Anomalib's pretrained teacher. Accepts named or sequential state dicts."""
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # older pickles of a full nn.Module (official release file)
        obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, nn.Module):
        obj = obj.state_dict()
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in obj.items()}
    try:
        teacher.load_state_dict(sd, strict=True)
        return
    except RuntimeError:
        pass
    # Fall back to order-based mapping (e.g. nn.Sequential keys "0.weight", "3.weight").
    weights = [v for k, v in sd.items() if k.endswith("weight") and v.ndim == 4]
    biases = [v for k, v in sd.items() if k.endswith("bias")]
    convs = [teacher.conv1, teacher.conv2, teacher.conv3, teacher.conv4]
    if len(weights) != 4 or len(biases) != 4:
        raise RuntimeError(f"Teacher file {path} has unexpected keys: {list(sd)[:10]}")
    for conv, w, b in zip(convs, weights, biases):
        if conv.weight.shape != w.shape:
            raise RuntimeError(f"Teacher shape mismatch {tuple(w.shape)} vs {tuple(conv.weight.shape)}")
        conv.weight.data.copy_(w)
        conv.bias.data.copy_(b)
