"""Dual-branch deepfake detector: EfficientNet-B0 (RGB) + Frequency CNN, fused and classified."""
import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .frequency import frequency_map


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.MaxPool2d(2))


class FrequencyBranch(nn.Module):
    """1-channel log-magnitude spectrum -> 3 conv blocks (32/64/128) -> adaptive pool -> embedding."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(_block(1, 32), _block(32, 64), _block(64, 128), nn.AdaptiveAvgPool2d((4, 4)))
        self.fc = nn.Linear(128 * 4 * 4, embed_dim)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self.fc(self.cnn(frequency_map(x_norm)).flatten(1))


class RGBBranch(nn.Module):
    """EfficientNet-B0 feature extractor (classification head removed) -> embedding."""

    def __init__(self, embed_dim: int = 128, pretrained: bool = True) -> None:
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_b0(weights=weights).features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1280, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(self.backbone(x)).flatten(1))


class DeepFakeDetector(nn.Module):
    def __init__(self, embed_dim: int = 128, pretrained: bool = True) -> None:
        super().__init__()
        self.rgb_branch = RGBBranch(embed_dim, pretrained)
        self.freq_branch = FrequencyBranch(embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 256), nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(256, 64), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([self.rgb_branch(x), self.freq_branch(x)], dim=1)
        return self.classifier(fused)  # logits; softmax is applied outside (CrossEntropyLoss in training)


def build_model(config: dict, pretrained: bool = False) -> DeepFakeDetector:
    return DeepFakeDetector(embed_dim=config.get("embed_dim", 128), pretrained=pretrained)
