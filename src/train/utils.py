"""Training helpers shared by every model of the project."""

import math
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SignDataset, get_transform


def get_device():
    """CUDA on the server, the Apple Silicon GPU (MPS) on a Mac, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    """Fix every random generator so runs can be reproduced (session 2)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def warmup_cosine(warmup_steps, total_steps):
    """LR factor per step: linear warmup, then cosine decay to 0 (session 2)."""

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return factor


def make_loader(
    split,
    image_size,
    batch_size,
    workers,
    train=False,
    augment=None,
    normalize=True,
):
    """DataLoader for splits/<split>.csv.

    ``train`` shuffles the data; ``augment`` (default: same as ``train``) adds
    the training augmentations. ``normalize`` applies the ImageNet
    normalisation; set it to False to keep pixels in [0, 1].
    """
    augment = train if augment is None else augment
    transform = get_transform(image_size, train=augment, normalize=normalize)
    dataset = SignDataset(f"splits/{split}.csv", transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        # keep workers alive between epochs (on macOS they would otherwise
        # be re-created and re-copy all cached images every epoch)
        persistent_workers=workers > 0,
    )
