"""Exact stage contract used by the two Manga Lab U-Net proposals."""
import torch
from torch import nn
from torch.nn import functional as F
import timm

BACKBONES = {
    "unet-mobilenetv3-large-v1": ("mobilenetv3_large_100.ra_in1k", [16, 24, 40, 112, 960]),
    "unet-mobilenetv4-conv-medium-v1": ("mobilenetv4_conv_medium.e500_r256_in1k", [32, 48, 80, 160, 960]),
}


class Decode(nn.Module):
    def __init__(self, incoming, skip_in, skip_out, outgoing, raw=False):
        super().__init__()
        self.project = nn.Identity() if raw else nn.Conv2d(skip_in, skip_out, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(incoming + skip_out, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing), nn.ReLU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing), nn.ReLU(),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(torch.cat([x, self.project(skip)], dim=1))


class ColorUNet(nn.Module):
    def __init__(self, architecture, pretrained=True):
        super().__init__()
        name, channels = BACKBONES[architecture]
        self.encoder = timm.create_model(name, pretrained=pretrained, features_only=True)
        if self.encoder.feature_info.channels() != channels:
            raise ValueError("Encoder channel contract changed")
        if self.encoder.feature_info.reduction() != [2, 4, 8, 16, 32]:
            raise ValueError("Encoder scale contract changed")
        cfg = self.encoder.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
        self.bridge = nn.Conv2d(channels[-1], 128, 1)
        self.decoder = nn.ModuleList([
            Decode(128, channels[3], 64, 96),
            Decode(96, channels[2], 32, 64),
            Decode(64, channels[1], 16, 32),
            Decode(32, channels[0], 16, 16),
            Decode(16, 1, 1, 16, raw=True),
        ])
        self.head = nn.Conv2d(16, 3, 1)

    def forward(self, gray):
        h, w = gray.shape[-2:]
        x = F.pad(gray, (0, (-w) % 32, 0, (-h) % 32), mode="replicate")
        features = self.encoder((x.repeat(1, 3, 1, 1) - self.mean) / self.std)
        value = self.bridge(features[-1])
        for block, skip in zip(self.decoder, [*features[-2::-1], x]):
            value = block(value, skip)
        return self.head(value)[..., :h, :w]

    def counts(self):
        encoder = sum(p.numel() for p in self.encoder.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"encoder": encoder, "decoder": total - encoder, "total": total}
