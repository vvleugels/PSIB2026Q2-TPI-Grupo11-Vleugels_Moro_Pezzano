"""Compact 2.5D U-Net and ignore-aware loss, trained from scratch."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                         nn.GroupNorm(4, outputs), nn.SiLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
                         nn.GroupNorm(4, outputs), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError('width must be a positive multiple of four')
        self.enc1, self.enc2 = Block(5, width), Block(width, width*2)
        self.enc3, self.bottom = Block(width*2, width*4), Block(width*4, width*8)
        self.dec3, self.dec2, self.dec1 = Block(width*12, width*4), Block(width*6, width*2), Block(width*3, width)
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        d = self.bottom(F.max_pool2d(c, 2))
        d = self.dec3(torch.cat([F.interpolate(d, size=c.shape[-2:], mode='bilinear', align_corners=False), c], 1))
        d = self.dec2(torch.cat([F.interpolate(d, size=b.shape[-2:], mode='bilinear', align_corners=False), b], 1))
        return self.head(self.dec1(torch.cat([F.interpolate(d, size=a.shape[-2:], mode='bilinear', align_corners=False), a], 1)))[:, 0]


def masked_loss(logits, target, valid):
    """Ignored small lesions/outside-liver pixels contribute neither loss term."""
    weights = valid.float()
    bce = (F.binary_cross_entropy_with_logits(logits, target.float(), reduction='none') * weights).sum() / weights.sum().clamp_min(1)
    prob, truth = logits.sigmoid()*weights, target.float()*weights
    axes = tuple(range(1, logits.ndim))
    dice = (2*(prob*truth).sum(axes)+1) / (prob.sum(axes)+truth.sum(axes)+1)
    return bce + (1-dice).mean()
