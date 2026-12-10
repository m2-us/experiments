import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)
        
class MiniFPN(nn.Module):
    """
    Lightweight multi-scale adapter after DPT decoder.
    Input:  [B, C, H, W]
    Output: [B, out_channels, H, W]
    """
    def __init__(self, in_channels, out_channels=128):
        super().__init__()

        self.lateral1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.lateral2 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.lateral4 = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.fuse = nn.Sequential(
            ConvBNReLU(out_channels * 3, out_channels),
            ConvBNReLU(out_channels, out_channels),
        )

    def forward(self, x):
        h, w = x.shape[-2:]

        p1 = self.lateral1(x)

        x2 = F.avg_pool2d(x, kernel_size=2, stride=2)
        p2 = self.lateral2(x2)
        p2 = F.interpolate(p2, size=(h, w), mode="bilinear", align_corners=False)

        x4 = F.avg_pool2d(x, kernel_size=4, stride=4)
        p4 = self.lateral4(x4)
        p4 = F.interpolate(p4, size=(h, w), mode="bilinear", align_corners=False)

        fused = torch.cat([p1, p2, p4], dim=1)
        return self.fuse(fused)

class CenterNetHead(nn.Module):
    def __init__(self, in_channels, num_classes=1):
        super().__init__()

        self.heatmap_head = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, num_classes, 1)
        )

        self.wh_head = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 2, 1)
        )

        self.heatmap_head[-1].bias.data.fill_(-2.19)

    def forward(self, x):
        hm = self.heatmap_head(x)   # logits, no sigmoid
        wh = self.wh_head(x)        # raw width/height
        return torch.cat([hm, wh], dim=1)