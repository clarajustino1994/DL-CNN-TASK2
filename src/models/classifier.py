"""Base classifier: ResNet-18 with a new 43-class output layer (transfer learning)."""

import torch
from torch import nn
from torchvision import models

N_CLASSES = 43


def build_classifier(weights=None):
    """ResNet-18; ``weights`` is a local ImageNet .pth file (no internet needed)."""
    model = models.resnet18(weights=None)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
    return model


def load_classifier(path, device="cpu"):
    """Trained base classifier from outputs/classifier/best.pt."""
    model = build_classifier()
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()
