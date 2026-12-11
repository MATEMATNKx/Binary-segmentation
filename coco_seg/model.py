import torch
from torch import nn
from torch.nn import functional as F


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Four downsampling levels. RGB [0,1] -> one foreground logit channel."""

    def __init__(self, base_channels=32):
        super().__init__()
        b = base_channels
        self.encoder = nn.ModuleList([block(3, b), block(b, b*2),
                                      block(b*2, b*4), block(b*4, b*8)])
        self.bottom = block(b*8, b*16)
        self.decoder = nn.ModuleList([block(b*24, b*8), block(b*12, b*4),
                                      block(b*6, b*2), block(b*3, b)])
        self.head = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottom(x)
        for layer, skip in zip(self.decoder, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat([x, skip], dim=1))
        return self.head(x)
