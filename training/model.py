"""Mô hình tách nền nhẹ, huấn luyện được trên một GPU/CPU phổ thông.

Kiến trúc: MobileNetV3-Small (encoder, có thể dùng trọng số ImageNet)
+ U-Net decoder. Đầu ra là mask alpha 0..1 cùng kích thước đầu vào.

Mô hình xuất ra ONNX tương thích trực tiếp với ứng dụng Tách Nền AI:
  input  : "input", float32 [1, 3, H, W], chuẩn hoá ImageNet
  output : "mask" , float32 [1, 1, H, W], sigmoid 0..1
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MobileUNet(nn.Module):
    """U-Net nhỏ với encoder MobileNetV3-Small."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        features = backbone.features

        # Các mốc: /2 (16), /4 (24), /8 (48), /16 (96), /16 (576)
        self.stage0 = features[0:2]
        self.stage1 = features[2:4]
        self.stage2 = features[4:8]
        self.stage3 = features[8:12]
        self.stage4 = features[12:13]

        self.reduce4 = ConvBNReLU(576 + 96, 96)
        self.reduce3 = ConvBNReLU(96 + 48, 64)
        self.reduce2 = ConvBNReLU(64 + 24, 48)
        self.reduce1 = ConvBNReLU(48 + 16, 32)
        self.reduce0 = ConvBNReLU(32, 16)
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]

        s0 = self.stage0(x)       # /2,  16
        s1 = self.stage1(s0)      # /4,  24
        s2 = self.stage2(s1)      # /8,  48
        s3 = self.stage3(s2)      # /16, 96
        s4 = self.stage4(s3)      # /16, 576

        x = self._upsample(s4, s3)
        x = self.reduce4(torch.cat([x, s3], dim=1))

        x = self._upsample(x, s2)
        x = self.reduce3(torch.cat([x, s2], dim=1))

        x = self._upsample(x, s1)
        x = self.reduce2(torch.cat([x, s1], dim=1))

        x = self._upsample(x, s0)
        x = self.reduce1(torch.cat([x, s0], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.reduce0(x)

        logits = self.head(x)
        logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        return torch.sigmoid(logits)

    @staticmethod
    def _upsample(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )


def build_model(pretrained: bool = True) -> MobileUNet:
    return MobileUNet(pretrained=pretrained)
