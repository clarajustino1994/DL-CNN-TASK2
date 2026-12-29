"""Convolutional undercomplete autoencoder for 64x64 RGB traffic-sign crops.

Architecture (symmetric, as recommended in the autoencoder session):

    encoder  3x64x64 -> 32x32x32 -> 64x16x16 -> 128x8x8 -> 256x4x4 -> z
    decoder  z -> 256x4x4 -> 128x8x8 -> 64x16x16 -> 32x32x32 -> 3x64x64

Each step halves (encoder) or doubles (decoder) the spatial size with a 4x4
convolution of stride 2, followed by BatchNorm and ReLU (session 1). The
bottleneck ``z`` is a linear layer of ``latent_dim`` units (default 128,
about 1% of the 12,288 input values): this is what makes the autoencoder
*undercomplete*. It cannot copy its input, so it has to learn what is typical
of the German signs it is trained on, and it reconstructs other images worse.

The decoder ends with a sigmoid because the images are in [0, 1], and the
model is trained with the mean squared error, the loss the session recommends
for continuous RGB inputs.
"""

import torch
from torch import nn

CHANNELS = (32, 64, 128, 256)
IMAGE_SIZE = 64
FEATURE_SIZE = IMAGE_SIZE // 2 ** len(CHANNELS)  # 4x4 after four stride-2 steps


def _down(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def _up(c_in, c_out):
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        flat = CHANNELS[-1] * FEATURE_SIZE * FEATURE_SIZE

        layers, c_in = [], 3
        for c_out in CHANNELS:
            layers.append(_down(c_in, c_out))
            c_in = c_out
        self.encoder = nn.Sequential(*layers, nn.Flatten(), nn.Linear(flat, latent_dim))

        rev = CHANNELS[::-1]
        ups = [_up(a, b) for a, b in zip(rev, rev[1:])]
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, flat),
            nn.Unflatten(1, (CHANNELS[-1], FEATURE_SIZE, FEATURE_SIZE)),
            nn.ReLU(inplace=True),
            *ups,
            nn.ConvTranspose2d(CHANNELS[0], 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )
        self.apply(_he_init)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


def _he_init(module):
    """He initialisation for layers followed by ReLU (session 1)."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def reconstruction_error(x, x_hat):
    """Mean squared error per image (one value per sample)."""
    return ((x - x_hat) ** 2).flatten(1).mean(1)


def load_autoencoder(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = ConvAutoencoder(ckpt["latent_dim"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()
