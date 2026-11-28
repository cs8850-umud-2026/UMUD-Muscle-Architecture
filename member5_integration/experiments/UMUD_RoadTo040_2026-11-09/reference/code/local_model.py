"""Member 3's published U-Net architecture, reimplemented for local backup runs.

Architecture source: team notebook UMUD_result1.ipynb, commit 6cc6107.
These locally trained weights are not the original Member 3 checkpoint.
"""
import torch
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = DoubleConv(1, 32); self.e2 = DoubleConv(32, 64)
        self.e3 = DoubleConv(64, 128); self.e4 = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(256, 128, 2, 2); self.d3 = DoubleConv(256, 128)
        self.u2 = nn.ConvTranspose2d(128, 64, 2, 2); self.d2 = DoubleConv(128, 64)
        self.u1 = nn.ConvTranspose2d(64, 32, 2, 2); self.d1 = DoubleConv(64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        a = self.e1(x); b = self.e2(self.pool(a)); c = self.e3(self.pool(b)); d = self.e4(self.pool(c))
        z = self.d3(torch.cat([self.u3(d), c], 1))
        z = self.d2(torch.cat([self.u2(z), b], 1))
        return self.out(self.d1(torch.cat([self.u1(z), a], 1)))
