"""Stage-2 refiner network: small 3D residual U-Net with a segmentation head and a candidate classification head.

Input (B, 7, D, H, W), D = H = W divisible by 8 (train 56, infer 64). Output: seg logits (B, 1, D, H, W) and
cls logit (B,). The cls head pools decoder features inside the candidate mask (channel 5, dilated by a 3^3 max-pool)
and over the whole patch, plus the bottleneck mean and the max seg logit inside the mask.
"""
import torch
from torch import nn
import torch.nn.functional as F

CAND_CHANNEL = 5


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.InstanceNorm3d(cout, affine=True)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.InstanceNorm3d(cout, affine=True)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False), nn.InstanceNorm3d(cout, affine=True))

    def forward(self, x):
        y = F.leaky_relu(self.n1(self.c1(x)), 0.01, inplace=True)
        y = self.n2(self.c2(y))
        return F.leaky_relu(y + (x if self.skip is None else self.skip(x)), 0.01, inplace=True)


class Refiner(nn.Module):
    def __init__(self, in_ch=7, widths=(32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(ResBlock(in_ch, widths[0]), ResBlock(widths[0], widths[0]))
        self.down = nn.ModuleList()
        for a, b in zip(widths[:-1], widths[1:]):
            self.down.append(nn.Sequential(ResBlock(a, b, stride=2), ResBlock(b, b)))
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for a, b in zip(widths[::-1][:-1], widths[::-1][1:]):
            self.up.append(nn.ConvTranspose3d(a, b, 2, 2))
            self.dec.append(ResBlock(2 * b, b))
        self.seg = nn.Conv3d(widths[0], 1, 1)
        self.cls = nn.Sequential(nn.Linear(2 * widths[0] + widths[-1] + 1, 128), nn.LeakyReLU(0.01, inplace=True),
                                 nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x):
        cand = (F.max_pool3d(x[:, CAND_CHANNEL:CAND_CHANNEL + 1].float(), 3, 1, 1) > 0.5).float()
        skips = [self.stem(x)]
        for d in self.down:
            skips.append(d(skips[-1]))
        h = skips[-1]
        bottleneck = h.mean(dim=(2, 3, 4))
        for up, dec, s in zip(self.up, self.dec, reversed(skips[:-1])):
            h = dec(torch.cat([up(h), s], dim=1))
        seg = self.seg(h)
        area = cand.sum(dim=(2, 3, 4)).clamp_min(1.0)
        inside = (h * cand).sum(dim=(2, 3, 4)) / area
        whole = h.mean(dim=(2, 3, 4))
        seg_max = torch.where(cand > 0, seg, torch.full_like(seg, -20.0)).amax(dim=(2, 3, 4))
        logit = self.cls(torch.cat([inside, whole, bottleneck, seg_max.float()], dim=1)).squeeze(1)
        return seg, logit
