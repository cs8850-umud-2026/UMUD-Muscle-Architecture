import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    """Learn image features using two convolution layers."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class SmallUNet(nn.Module):
    """Small U-Net for one-channel binary segmentation."""

    def __init__(self, base_channels=16):
        super().__init__()
        b = base_channels

        self.enc1 = DoubleConv(1, b)
        self.enc2 = DoubleConv(b, b * 2)
        self.enc3 = DoubleConv(b * 2, b * 4)

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(b * 4, b * 8)

        self.dec3 = DoubleConv(b * 8 + b * 4, b * 4)
        self.dec2 = DoubleConv(b * 4 + b * 2, b * 2)
        self.dec1 = DoubleConv(b * 2 + b, b)

        self.output = nn.Conv2d(b, 1, kernel_size=1)

    def forward(self, x):
        # Encoder: learn features at decreasing resolutions.
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        middle = self.bottleneck(self.pool(e3))

        # Decoder: restore resolution and reuse encoder details.
        d3 = F.interpolate(
            middle, size=e3.shape[-2:],
            mode="bilinear", align_corners=False
        )
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(
            d3, size=e2.shape[-2:],
            mode="bilinear", align_corners=False
        )
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(
            d2, size=e1.shape[-2:],
            mode="bilinear", align_corners=False
        )
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        # Return raw scores, called logits.
        return self.output(d1)


def segmentation_loss(logits, targets, valid):
    """BCE + soft Dice, excluding added padding."""

    logits = logits.float()
    targets = targets.float()
    valid = valid.float()

    dimensions = (1, 2, 3)

    # Pixel-level error, averaged within each image's valid area.
    pixel_loss = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )

    valid_pixels = valid.sum(dim=dimensions).clamp_min(1)

    bce = (
        (pixel_loss * valid).sum(dim=dimensions)
        / valid_pixels
    ).mean()

    # Soft overlap error, calculated separately for each image.
    probabilities = torch.sigmoid(logits) * valid
    targets = targets * valid

    intersection = (
        probabilities * targets
    ).sum(dim=dimensions)

    denominator = (
        probabilities.sum(dim=dimensions)
        + targets.sum(dim=dimensions)
    )

    dice = (
        (2 * intersection + 1e-6)
        / (denominator + 1e-6)
    )

    return bce + (1 - dice).mean()