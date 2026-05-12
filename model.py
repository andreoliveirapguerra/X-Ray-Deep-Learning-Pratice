"""
Part 2 — Model
Pretrained ResNet18 with frozen backbone and a replaced classification head.
"""

import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes: int = 2, freeze_backbone: bool = True) -> nn.Module:
    """
    Load pretrained ResNet18, optionally freeze all layers except the final
    FC head, and replace FC with a new linear layer for `num_classes` outputs.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the final fully-connected layer
    in_features = model.fc.in_features   # 512 for ResNet18
    model.fc = nn.Linear(in_features, num_classes)
    # The new layer's params have requires_grad=True by default

    return model


def count_parameters(model: nn.Module):
    """Print total vs trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters   : {total:,}")
    print(f"Trainable parameters: {trainable:,}  ({100 * trainable / total:.2f}%)")
    return total, trainable


if __name__ == "__main__":
    model = build_model(num_classes=2, freeze_backbone=True)
    count_parameters(model)

    # Sanity-check: forward pass with a dummy batch
    dummy = torch.randn(4, 3, 224, 224)
    out = model(dummy)
    print(f"Output shape: {out.shape}")   # expected: (4, 2)
