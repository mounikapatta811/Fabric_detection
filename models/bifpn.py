"""
BiFPN: Bidirectional Feature Pyramid Network with Learnable Weights
Integrates fast normalized feature fusion and DySample dynamic upsampling
across 4 scales: P2 (stride 4), P3 (stride 8), P4 (stride 16), P5 (stride 32).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dysample import DySample

class ConvBnAct(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class BiFPNBlock(nn.Module):
    """
    4-Scale BiFPN Block connecting P2 (160x160), P3 (80x80), P4 (40x40), P5 (20x20).
    Uses learnable fusion weights: O = sum(w_i / (sum(w_j) + eps) * I_i).
    """
    def __init__(self, channels=64, use_dysample=True, eps=1e-4):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.use_dysample = use_dysample

        # Dynamic Upsamplers (scale 2)
        if use_dysample:
            self.up_p5_to_p4 = DySample(channels, scale=2)
            self.up_p4_to_p3 = DySample(channels, scale=2)
            self.up_p3_to_p2 = DySample(channels, scale=2)
        else:
            self.up_p5_to_p4 = nn.Upsample(scale_factor=2, mode="nearest")
            self.up_p4_to_p3 = nn.Upsample(scale_factor=2, mode="nearest")
            self.up_p3_to_p2 = nn.Upsample(scale_factor=2, mode="nearest")

        # Downsamplers (stride 2)
        self.down_p2_to_p3 = ConvBnAct(channels, channels, k=3, s=2, p=1)
        self.down_p3_to_p4 = ConvBnAct(channels, channels, k=3, s=2, p=1)
        self.down_p4_to_p5 = ConvBnAct(channels, channels, k=3, s=2, p=1)

        # Top-down fusion convolutions
        self.conv_td_p4 = ConvBnAct(channels, channels)
        self.conv_td_p3 = ConvBnAct(channels, channels)
        self.conv_td_p2 = ConvBnAct(channels, channels)

        # Bottom-up fusion convolutions
        self.conv_out_p3 = ConvBnAct(channels, channels)
        self.conv_out_p4 = ConvBnAct(channels, channels)
        self.conv_out_p5 = ConvBnAct(channels, channels)

        # Learnable fusion weights (initialized to 1.0)
        # Top-down weights (2 inputs each)
        self.w_td_p4 = nn.Parameter(torch.ones(2, dtype=torch.float32))
        self.w_td_p3 = nn.Parameter(torch.ones(2, dtype=torch.float32))
        self.w_td_p2 = nn.Parameter(torch.ones(2, dtype=torch.float32))

        # Bottom-up weights (3 inputs for P3, P4; 2 inputs for P5)
        self.w_out_p3 = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.w_out_p4 = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.w_out_p5 = nn.Parameter(torch.ones(2, dtype=torch.float32))

    def _fuse_2(self, w, x1, x2):
        w_relu = F.relu(w)
        w_norm = w_relu / (torch.sum(w_relu) + self.eps)
        return w_norm[0] * x1 + w_norm[1] * x2

    def _fuse_3(self, w, x1, x2, x3):
        w_relu = F.relu(w)
        w_norm = w_relu / (torch.sum(w_relu) + self.eps)
        return w_norm[0] * x1 + w_norm[1] * x2 + w_norm[2] * x3

    def forward(self, p2, p3, p4, p5):
        """
        Inputs:
          p2: [B, C, 160, 160]
          p3: [B, C, 80, 80]
          p4: [B, C, 40, 40]
          p5: [B, C, 20, 20]
        """
        # === 1. Top-Down Path ===
        p5_up = self.up_p5_to_p4(p5)
        td_p4 = self.conv_td_p4(self._fuse_2(self.w_td_p4, p4, p5_up))

        td_p4_up = self.up_p4_to_p3(td_p4)
        td_p3 = self.conv_td_p3(self._fuse_2(self.w_td_p3, p3, td_p4_up))

        td_p3_up = self.up_p3_to_p2(td_p3)
        out_p2 = self.conv_td_p2(self._fuse_2(self.w_td_p2, p2, td_p3_up))

        # === 2. Bottom-Up Path ===
        p2_down = self.down_p2_to_p3(out_p2)
        out_p3 = self.conv_out_p3(self._fuse_3(self.w_out_p3, p3, td_p3, p2_down))

        p3_down = self.down_p3_to_p4(out_p3)
        out_p4 = self.conv_out_p4(self._fuse_3(self.w_out_p4, p4, td_p4, p3_down))

        p4_down = self.down_p4_to_p5(out_p4)
        out_p5 = self.conv_out_p5(self._fuse_2(self.w_out_p5, p5, p4_down))

        return out_p2, out_p3, out_p4, out_p5

class BiFPNLayer(nn.Module):
    """Stack of BiFPN blocks."""
    def __init__(self, channels=64, num_layers=1, use_dysample=True):
        super().__init__()
        self.layers = nn.ModuleList([
            BiFPNBlock(channels=channels, use_dysample=use_dysample)
            for _ in range(num_layers)
        ])

    def forward(self, p2, p3, p4, p5):
        for layer in self.layers:
            p2, p3, p4, p5 = layer(p2, p3, p4, p5)
        return p2, p3, p4, p5
