"""SuperPoint detector and descriptor networks.

The module names and operation order follow the MIT-licensed rpautrat/SuperPoint
implementation recorded in ``THIRD_PARTY.md``.  Keep the named modules stable:
their keys form the on-disk weight schema and are also used by training code.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_CHANNELS = (64, 64, 128, 128, 256)
DETECTOR_CLASSES = 65
DESCRIPTOR_DIM = 256


class VGGBlock(nn.Sequential):
    """Conv2d → ReLU (or identity) → BatchNorm2d, in the research order."""

    def __init__(self, incoming: int, outgoing: int, kernel: int = 3,
                 relu: bool = True) -> None:
        super().__init__(
            nn.Conv2d(incoming, outgoing, kernel, padding=kernel // 2),
            nn.ReLU(inplace=False) if relu else nn.Identity(),
            nn.BatchNorm2d(outgoing, eps=0.001, momentum=0.01),
        )


def scores_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Drop the detector dustbin class and expand 64 classes to pixels."""
    if logits.ndim != 4 or logits.shape[1] != DETECTOR_CLASSES:
        raise ValueError("logits must have shape [B,65,Hc,Wc]")
    if not logits.is_floating_point() or min(logits.shape[-2:]) < 1:
        raise ValueError("logits must be floating point with positive spatial dimensions")
    return F.pixel_shuffle(logits.softmax(1)[:, :64], 8).squeeze(1)


class SuperPoint(nn.Module):
    """Shared stride-8 encoder with 65-way detector and coarse descriptor heads."""

    def __init__(self, descriptor_dim: int = DESCRIPTOR_DIM,
                 channels: Sequence[int] = DEFAULT_CHANNELS,
                 detector_only: bool = False) -> None:
        super().__init__()
        if (isinstance(descriptor_dim, bool) or not isinstance(descriptor_dim, int)
                or descriptor_dim < 1):
            raise ValueError("descriptor_dim must be a positive integer")
        if not detector_only and descriptor_dim != DESCRIPTOR_DIM:
            raise ValueError(f"SuperPoint descriptor_dim is fixed at {DESCRIPTOR_DIM}")
        if (isinstance(channels, (str, bytes)) or len(channels) != 5
                or any(isinstance(c, bool) or not isinstance(c, int) or c < 1
                       for c in channels)):
            raise ValueError("channels must contain exactly five positive integers")
        if not isinstance(detector_only, bool):
            raise TypeError("detector_only must be bool")

        self.detector_only = detector_only
        self.descriptor_dim = descriptor_dim
        self.channels = tuple(channels)

        blocks: list[nn.Module] = []
        incoming = 1
        for i, outgoing in enumerate(self.channels[:4]):
            layers: list[nn.Module] = [VGGBlock(incoming, outgoing),
                                       VGGBlock(outgoing, outgoing)]
            if i < 3:
                layers.append(nn.MaxPool2d(2, 2))
            blocks.append(nn.Sequential(*layers))
            incoming = outgoing
        self.backbone = nn.Sequential(*blocks)

        self.detector = nn.Sequential(
            VGGBlock(incoming, self.channels[4]),
            VGGBlock(self.channels[4], DETECTOR_CLASSES, 1, relu=False),
        )
        if not self.detector_only:
            self.descriptor = nn.Sequential(
                VGGBlock(incoming, self.channels[4]),
                VGGBlock(self.channels[4], descriptor_dim, 1, relu=False),
            )

        # Preserve the source's initialization traversal and RNG consumption:
        # all convolutions are initialized after every module is registered.
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return training tensors without applying inference post-processing."""
        if not isinstance(image, torch.Tensor):
            raise TypeError("image must be a torch.Tensor")
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("image must have shape [B,1,H,W] (grayscale BCHW)")
        if min(image.shape[-2:]) < 1:
            raise ValueError("model input H and W must be positive")
        if min(image.shape[-2:]) < 8:
            raise ValueError("model input H and W must each be at least 8")
        if image.shape[-2] % 8 or image.shape[-1] % 8:
            raise ValueError("model input H and W must be divisible by 8")
        if not image.is_floating_point():
            raise ValueError("model input must use a floating point dtype")

        # Keep this computation sequence aligned with the research forward:
        # one shared backbone pass, detector logits and unnormalized descriptors.
        features = self.backbone(image)
        logits = self.detector(features)
        scores = scores_from_logits(logits)
        result = {"logits": logits, "scores": scores}
        if not self.detector_only:
            result["descriptors_raw"] = self.descriptor(features)
        return result

    def get_config(self) -> dict[str, object]:
        """Return the primitive constructor data used by the weight format."""
        return {"descriptor_dim": self.descriptor_dim,
                "channels": list(self.channels)}


class MagicPoint(SuperPoint):
    """Detector-only form of the shared SuperPoint encoder."""

    def __init__(self, descriptor_dim: int = DESCRIPTOR_DIM,
                 channels: Sequence[int] = DEFAULT_CHANNELS) -> None:
        super().__init__(descriptor_dim=descriptor_dim, channels=channels,
                         detector_only=True)

    def get_config(self) -> dict[str, object]:
        return {"channels": list(self.channels)}
