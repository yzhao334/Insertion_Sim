"""Dual-camera ImageNet-pretrained ResNet-18 + SpatialSoftmax vision student policy."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from insertion_env.config import NUM_ACTIONS, STUDENT_PROPRIO_DIM


class SpatialSoftmax(nn.Module):
    """Differentiable 2D spatial soft-argmax extracting expected (x, y) keypoint coords."""

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        probs = F.softmax(feat.view(b, c, h * w), dim=-1).view(b, c, h, w)
        xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
        ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
        exp_x = (probs.sum(dim=2) * xs.view(1, 1, w)).sum(dim=-1)
        exp_y = (probs.sum(dim=3) * ys.view(1, 1, h)).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class ResNetSpatialEncoder(nn.Module):
    """Truncated ResNet-18 feature pyramid + 1x1 bottleneck + SpatialSoftmax."""

    def __init__(
        self,
        in_channels: int = 3,
        num_keypoints: int = 32,
        pretrained: bool = True,
        stop_at_layer: str = "layer3",
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        if in_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            with torch.no_grad():
                new_conv.weight[:, :3].copy_(old_conv.weight)
                mean_w = old_conv.weight.mean(dim=1, keepdim=True)
                for ch in range(3, in_channels):
                    new_conv.weight[:, ch : ch + 1].copy_(mean_w)
            backbone.conv1 = new_conv

        layers = [
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
        ]
        feat_ch = 128
        if stop_at_layer == "layer3":
            layers.append(backbone.layer3)
            feat_ch = 256

        self.features = nn.Sequential(*layers)
        self.proj = nn.Conv2d(feat_ch, num_keypoints, kernel_size=1)
        self.spatial = SpatialSoftmax()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.proj(self.features(x)))


class ResNetVisionPolicy(nn.Module):
    """Dual-camera (wrist RGB/RGB-D + global RGB) ResNet-18 + SpatialSoftmax student policy."""

    def __init__(
        self,
        proprio_dim: int = STUDENT_PROPRIO_DIM,
        action_dim: int = NUM_ACTIONS,
        pretrained: bool = True,
        wrist_in_channels: int = 3,
        use_global_cam: bool = True,
        proprio_history_len: int = 1,
        aux_dim: int = 6,
        wrist_stop_at: str = "layer2",
        action_head: str = "linear",
    ) -> None:
        super().__init__()
        self.proprio_dim = int(proprio_dim)
        self.wrist_in_channels = int(wrist_in_channels)
        self.use_global_cam = bool(use_global_cam)
        self.proprio_history_len = int(proprio_history_len)
        self.aux_dim = int(aux_dim)
        self.wrist_stop_at = str(wrist_stop_at)
        self.action_head_type = str(action_head)

        # Wrist camera defaults to layer2 (16x16 on 128x128 RGB) for sharper 0.10mm SpatialSoftmax cues.
        self.wrist_enc = ResNetSpatialEncoder(
            in_channels=self.wrist_in_channels,
            num_keypoints=64,
            pretrained=pretrained,
            stop_at_layer=self.wrist_stop_at,
        )
        vis_dim = 128

        if self.use_global_cam:
            self.global_enc = ResNetSpatialEncoder(
                in_channels=3,
                num_keypoints=32,
                pretrained=pretrained,
                stop_at_layer="layer2",
            )
            vis_dim += 64

        prop_in_dim = self.proprio_dim * self.proprio_history_len
        if self.proprio_history_len > 1:
            self.proprio_mlp = nn.Sequential(
                nn.Linear(prop_in_dim, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
            )
        else:
            self.proprio_mlp = nn.Sequential(
                nn.Linear(prop_in_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
            )
        self.backbone = nn.Sequential(
            nn.Linear(vis_dim + 128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.action_head = nn.Linear(256, action_dim)
        self.aux_pose_head = nn.Linear(256, self.aux_dim)

        self.register_buffer(
            "rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def _norm_img(self, img: torch.Tensor) -> torch.Tensor:
        if img.shape[1] == 3:
            return (img - self.rgb_mean) / self.rgb_std
        rgb = (img[:, :3] - self.rgb_mean) / self.rgb_std
        depth = (img[:, 3:] - 0.5) / 0.25
        return torch.cat([rgb, depth], dim=1)

    def forward(
        self,
        wrist_img: torch.Tensor,
        proprio: torch.Tensor,
        global_rgb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if proprio.ndim == 3:
            proprio = proprio.reshape(proprio.shape[0], -1)
        feats = [self.wrist_enc(self._norm_img(wrist_img))]
        if self.use_global_cam:
            assert global_rgb is not None, "global_rgb required when use_global_cam=True"
            feats.append(self.global_enc(self._norm_img(global_rgb)))
        feats.append(self.proprio_mlp(proprio))
        h = self.backbone(torch.cat(feats, dim=-1))
        raw_act = self.action_head(h)
        act = torch.tanh(raw_act) if self.action_head_type == "tanh" else torch.clamp(raw_act, -1.0, 1.0)
        return act, self.aux_pose_head(h)


class VisionStudentWrapper:
    """Inference wrapper for saved ResNetVisionPolicy checkpoints."""

    def __init__(self, ckpt_path: Path | str, device: str = "cpu") -> None:
        self.device = torch.device(device)
        ckpt = torch.load(str(ckpt_path), map_location=self.device)
        self.use_global_cam = bool(ckpt.get("use_global_cam", True))
        self.wrist_in_channels = int(ckpt.get("wrist_in_channels", 3))
        self.proprio_history_len = int(ckpt.get("proprio_history_len", 1))
        self.aux_dim = int(ckpt.get("aux_dim", 6))
        self.wrist_stop_at = str(ckpt.get("wrist_stop_at", "layer3"))
        self.action_head_type = str(ckpt.get("action_head", "tanh"))
        self.proprio_mean = torch.as_tensor(ckpt["proprio_mean"], dtype=torch.float32, device=self.device)
        self.proprio_std = torch.clamp(
            torch.as_tensor(ckpt["proprio_std"], dtype=torch.float32, device=self.device), min=1e-2
        )
        self.model = ResNetVisionPolicy(
            proprio_dim=len(self.proprio_mean),
            action_dim=NUM_ACTIONS,
            pretrained=False,
            wrist_in_channels=self.wrist_in_channels,
            use_global_cam=self.use_global_cam,
            proprio_history_len=self.proprio_history_len,
            aux_dim=self.aux_dim,
            wrist_stop_at=self.wrist_stop_at,
            action_head=self.action_head_type,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self._hist: Optional[torch.Tensor] = None

    def reset(self) -> None:
        """Clear temporal proprioception buffer between evaluation episodes."""
        self._hist = None

    def __call__(
        self,
        wrist_img: torch.Tensor,
        proprio: torch.Tensor,
        global_rgb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            p_norm = torch.clamp((proprio.to(self.device) - self.proprio_mean) / self.proprio_std, -10.0, 10.0)
            if self.proprio_history_len > 1:
                if self._hist is None or self._hist.shape[0] != p_norm.shape[0]:
                    self._hist = p_norm.unsqueeze(1).expand(-1, self.proprio_history_len, -1).clone()
                else:
                    self._hist = torch.cat([self._hist[:, 1:, :], p_norm.unsqueeze(1)], dim=1)
                prop_in = self._hist
            else:
                prop_in = p_norm
            g = global_rgb.to(self.device) if (self.use_global_cam and global_rgb is not None) else None
            act, _ = self.model(wrist_img.to(self.device), prop_in, g)
            return act
