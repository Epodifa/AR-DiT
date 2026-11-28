"""Image/timestep router, shared across DiT blocks, evaluated per sample."""

import math

import torch
from torch import nn
from torch.nn import functional as F

MODES = ("constant", "time", "input", "both")
ARCHITECTURES = ("residual", "small")
DEFAULT_ARCHITECTURE = "residual"


class ResidualBlock(nn.Module):
    """Per-image normalization remains stable with microbatches of one or two."""

    def __init__(self, inputs, channels, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(inputs, channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(inputs, channels, 1, stride=stride, bias=False),
            nn.GroupNorm(8, channels),
        )

    def forward(self, image):
        return F.silu(self.body(image) + self.skip(image))


class Router(nn.Module):
    def __init__(self, experts=3, mode="both", width=None, architecture=DEFAULT_ARCHITECTURE):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown router mode: {mode}")
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown router architecture: {architecture}")
        width = (256 if architecture == "residual" else 64) if width is None else width
        if width < 1 or (architecture == "residual" and width % 32):
            raise ValueError("Router width must be positive and a multiple of 32 for residual encoders")
        if experts < 1:
            raise ValueError("Router requires at least one expert")
        self.experts, self.mode, self.width = experts, mode, width
        self.architecture = architecture
        self.encoder = None
        if mode in ("input", "both") and architecture == "residual":
            self.encoder = nn.Sequential(
                ResidualBlock(6, width // 4, stride=1),
                ResidualBlock(width // 4, width // 2, stride=2),
                ResidualBlock(width // 2, width, stride=2),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
        elif mode in ("input", "both"):
            # Preserve the v1 module layout and tensor names for existing checkpoints.
            self.encoder = nn.Sequential(
                nn.Conv2d(6, 32, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, width, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(width, width, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
        if mode == "constant":
            self.logits = nn.Parameter(torch.zeros(experts))
        else:
            inputs = (width if self.encoder is not None else 0) + (17 if mode in ("time", "both") else 0)
            layers = [nn.Linear(inputs, width), nn.SiLU()]
            if architecture == "residual":
                layers.extend([nn.Linear(width, width), nn.SiLU()])
            self.head = nn.Sequential(*layers, nn.Linear(width, experts))

    def encode(self, image):
        if self.encoder is None:
            return None
        # Fixed spatial cost; high-pass residual retains evidence of blur/noise/JPEG blocks.
        x = F.interpolate(image.float(), (128, 128), mode="bilinear", align_corners=False)
        high = x - F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
        return self.encoder(torch.cat([x, high], dim=1))

    def coefficients(self, features, timestep):
        if timestep.ndim != 1:
            raise ValueError("Router timestep must be [batch], normalized to [0, 1]")
        if self.mode == "constant":
            return self.logits.unsqueeze(0).expand(timestep.shape[0], -1).softmax(-1)
        values = []
        if self.encoder is not None:
            values.append(features)
        if self.mode in ("time", "both"):
            t = timestep.float().unsqueeze(-1)
            frequency = (2 ** torch.arange(8, device=t.device, dtype=t.dtype)) * math.pi
            values += [t, (t * frequency).sin(), (t * frequency).cos()]
        return self.head(torch.cat(values, dim=-1)).softmax(-1)

    def forward(self, image, timestep):
        return self.coefficients(self.encode(image), timestep)

    def specification(self):
        return {
            "experts": self.experts,
            "mode": self.mode,
            "width": self.width,
            "architecture": self.architecture,
        }
