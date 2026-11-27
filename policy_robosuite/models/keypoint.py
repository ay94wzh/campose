"""Keypoint encoder (Stage I teacher) and decoder (Stage II student).

The teacher is a ResNet18 trained from scratch on RGB-only 256x256 images.
It predicts ``M`` heatmaps at 32x32, normalised spatially, and exposes
soft-argmax coordinates for the multi-view geometric loss.

The student reuses the existing Plücker pyramid/decoder scaffold from
``models/baseline_recon.py`` and stops at 32x32, producing ``M`` heatmaps from
the policy's fused feature ``z_g`` and the target Plücker map ``P_a``.

This module imports neither ``robosuite`` nor ``diffusers``; the CPU tests
instantiate both models directly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from baseline_common import replace_bn_with_gn
from keypoint_common import (
    KEYPOINT_HEATMAP_SIZE,
    KEYPOINT_IMAGE_SIZE,
    heatmap_to_pixel,
    soft_argmax,
    spatial_softmax,
)
from .baseline_recon import PluckerPyramidEncoder, _conv_block

__all__ = ["KeypointEncoder", "KeypointDecoder"]


class KeypointEncoder(nn.Module):
    """RGB-only ResNet18 + light upsampling decoder -> ``M`` heatmaps."""

    def __init__(
        self,
        num_keypoints: int = 2,
        in_channels: int = 3,
        image_size: int = KEYPOINT_IMAGE_SIZE,
        heatmap_size: int = KEYPOINT_HEATMAP_SIZE,
        use_group_norm: bool = True,
    ) -> None:
        super().__init__()
        if in_channels != 3:
            raise ValueError(f"keypoint encoder expects RGB (3 channels), got {in_channels}")
        if image_size != KEYPOINT_IMAGE_SIZE:
            raise ValueError(
                f"keypoint encoder is fixed at {KEYPOINT_IMAGE_SIZE}px input, got {image_size}"
            )
        if heatmap_size != KEYPOINT_HEATMAP_SIZE:
            raise ValueError(
                f"keypoint heatmaps are fixed at {KEYPOINT_HEATMAP_SIZE}x{KEYPOINT_HEATMAP_SIZE}, "
                f"got {heatmap_size}"
            )
        if num_keypoints <= 0:
            raise ValueError("num_keypoints must be positive")

        self.num_keypoints = int(num_keypoints)
        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.heatmap_size = int(heatmap_size)

        resnet = torchvision.models.resnet18(weights=None)
        if use_group_norm:
            replace_bn_with_gn(resnet)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # layer4 at 256px is 512x8x8.  Conv down to 256, upsample to 16,
        # conv to 128, upsample to 32, refine, then 1x1 to M channels.
        self.stage1 = _conv_block(512, 256)
        self.stage2 = _conv_block(256, 128)
        self.stage3 = _conv_block(128, 128)
        self.out = nn.Conv2d(128, self.num_keypoints, kernel_size=1)

    @property
    def arch(self) -> str:
        return (
            f"resnet18_gn_rgb_m{self.num_keypoints}_"
            f"{self.heatmap_size}x{self.heatmap_size}_v1"
        )

    @property
    def config(self) -> dict:
        return {
            "num_keypoints": self.num_keypoints,
            "in_channels": self.in_channels,
            "image_size": self.image_size,
            "heatmap_size": self.heatmap_size,
        }

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"expected (B, {self.in_channels}, H, W) RGB, got {tuple(x.shape)}"
            )
        if tuple(x.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(
                f"expected {self.image_size}x{self.image_size} input, "
                f"got {tuple(x.shape[-2:])}"
            )
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.maxpool(h)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        return h

    def forward(self, x: torch.Tensor) -> dict:
        h = self.forward_features(x)
        h = self.stage1(h)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.stage2(h)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.stage3(h)
        logits = self.out(h)
        if tuple(logits.shape[-2:]) != (self.heatmap_size, self.heatmap_size):
            raise RuntimeError(
                f"encoder produced {tuple(logits.shape[-2:])}, expected "
                f"{(self.heatmap_size, self.heatmap_size)}"
            )
        heatmaps = spatial_softmax(logits)
        xy = soft_argmax(heatmaps)
        return {
            "logits": logits,
            "heatmaps": heatmaps,
            "xy": xy,
            "xy_pixels": heatmap_to_pixel(
                xy, image_size=self.image_size, heatmap_size=self.heatmap_size
            ),
        }

    @classmethod
    def from_checkpoint(cls, path: str, device="cpu"):
        """Load an ``E_kp.pth`` checkpoint and return ``(model, checkpoint)``."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        config = ckpt.get("config")
        if not isinstance(config, dict):
            raise KeyError(f"{path} has no 'config'; not a keypoint checkpoint")
        model = cls(**config)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        return model, ckpt


class KeypointDecoder(nn.Module):
    """Decode target-view keypoint heatmaps from ``z_g`` and target Plücker."""

    def __init__(
        self,
        fused_dim: int = 512,
        num_keypoints: int = 2,
        image_size: int = KEYPOINT_IMAGE_SIZE,
        heatmap_size: int = KEYPOINT_HEATMAP_SIZE,
        base_channels: int = 256,
        plucker_channels: int = 6,
    ) -> None:
        super().__init__()
        if image_size != KEYPOINT_IMAGE_SIZE:
            raise ValueError(
                f"keypoint decoder is fixed at {KEYPOINT_IMAGE_SIZE}px, got {image_size}"
            )
        if heatmap_size != KEYPOINT_HEATMAP_SIZE:
            raise ValueError(
                f"keypoint heatmaps are fixed at {KEYPOINT_HEATMAP_SIZE}x"
                f"{KEYPOINT_HEATMAP_SIZE}, got {heatmap_size}"
            )
        if num_keypoints <= 0:
            raise ValueError("num_keypoints must be positive")
        if base_channels <= 0:
            raise ValueError("base_channels must be positive")

        self.fused_dim = int(fused_dim)
        self.num_keypoints = int(num_keypoints)
        self.image_size = int(image_size)
        self.heatmap_size = int(heatmap_size)
        self.base_channels = int(base_channels)

        self.pyramid = PluckerPyramidEncoder(in_channels=plucker_channels)
        self.fc = nn.Linear(self.fused_dim, self.base_channels * 8 * 8)
        self.stage1 = _conv_block(self.base_channels + 64, 128)
        self.stage2 = _conv_block(128 + 64, 64)
        self.out = nn.Conv2d(64, self.num_keypoints, kernel_size=1)

    @property
    def arch(self) -> str:
        return (
            f"plucker_pyramid_m{self.num_keypoints}_"
            f"{self.heatmap_size}x{self.heatmap_size}_v1"
        )

    @property
    def config(self) -> dict:
        return {
            "fused_dim": self.fused_dim,
            "num_keypoints": self.num_keypoints,
            "image_size": self.image_size,
            "heatmap_size": self.heatmap_size,
            "base_channels": self.base_channels,
        }

    def forward(
        self,
        z_global: torch.Tensor,
        target_plucker: torch.Tensor,
    ) -> dict:
        if z_global.ndim != 2 or z_global.shape[1] != self.fused_dim:
            raise ValueError(
                f"z_global must be (B, {self.fused_dim}), got {tuple(z_global.shape)}"
            )
        batch = z_global.shape[0]
        if target_plucker.ndim != 4 or target_plucker.shape[0] != batch:
            raise ValueError(
                f"target_plucker must be (B, 6, 256, 256), got "
                f"{tuple(target_plucker.shape)}"
            )
        features = self.pyramid(target_plucker)

        h = self.fc(z_global).reshape(
            batch, self.base_channels, 8, 8
        )
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = torch.cat([h, features["g1"].to(h.dtype)], dim=1)
        h = self.stage1(h)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = torch.cat([h, features["g2"].to(h.dtype)], dim=1)
        h = self.stage2(h)
        logits = self.out(h)
        if tuple(logits.shape[-2:]) != (self.heatmap_size, self.heatmap_size):
            raise RuntimeError(
                f"decoder produced {tuple(logits.shape[-2:])}, expected "
                f"{(self.heatmap_size, self.heatmap_size)}"
            )
        heatmaps = spatial_softmax(logits)
        xy = soft_argmax(heatmaps)
        return {
            "logits": logits,
            "heatmaps": heatmaps,
            "xy": xy,
            "xy_pixels": heatmap_to_pixel(
                xy, image_size=self.image_size, heatmap_size=self.heatmap_size
            ),
        }
