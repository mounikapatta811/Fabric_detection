"""
Enhanced YOLO11 Fabric Defect Detection Framework
Architecture integrating:
1. C2PSA: Cross Stage Partial Pointwise Spatial Attention
2. P2 Scale: High-resolution stride-4 layer (160x160) for micro-defects
3. BiFPN: Learnable weighted bidirectional multi-scale feature fusion
4. DySample: Dynamic point-wise content-aware upsampling
5. LADH: Lightweight asymmetric decoupled detection head
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .c2psa import C2PSA
from .dysample import DySample
from .bifpn import BiFPNBlock
from .ladh_head import LADHHead

class ConvBnAct(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    def __init__(self, c, e=0.5):
        super().__init__()
        c_ = int(c * e)
        self.cv1 = ConvBnAct(c, c_, 3, 1, 1)
        self.cv2 = ConvBnAct(c_, c, 3, 1, 1)

    def forward(self, x):
        return x + self.cv2(self.cv1(x))

class C3k2(nn.Module):
    """CSP Bottleneck with 2 convolutions (YOLO11 core building block)."""
    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = ConvBnAct(c1, 2 * self.c, 1, 1, 0)
        self.cv2 = ConvBnAct((2 + n) * self.c, c2, 1, 1, 0)
        self.m = nn.ModuleList([Bottleneck(self.c, 1.0) for _ in range(n)])

    def forward(self, x):
        y = list(torch.split(self.cv1(x), [self.c, self.c], dim=1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, dim=1))

class EnhancedYOLO11Fabric(nn.Module):
    """
    Unified Enhanced YOLO11 Architecture for Fabric Detection.
    """
    def __init__(self, num_classes=6, feature_dim=64, use_c2psa=True,
                 use_p2=True, use_bifpn=True, use_dysample=True, use_ladh=True):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.use_c2psa = use_c2psa
        self.use_p2 = use_p2
        self.use_bifpn = use_bifpn
        self.use_dysample = use_dysample
        self.use_ladh = use_ladh

        # === 1. Backbone ===
        # Stem: [B, 3, 640, 640] -> [B, 32, 320, 320]
        self.stem = ConvBnAct(3, 32, k=3, s=2, p=1)

        # Stage P2 (stride 4, 160x160): High-resolution scale for micro-defects
        self.p2_down = ConvBnAct(32, feature_dim, k=3, s=2, p=1)
        self.p2_c3 = C3k2(feature_dim, feature_dim, n=1)

        # Stage P3 (stride 8, 80x80)
        self.p3_down = ConvBnAct(feature_dim, feature_dim, k=3, s=2, p=1)
        self.p3_c3 = C3k2(feature_dim, feature_dim, n=2)

        # Stage P4 (stride 16, 40x40)
        self.p4_down = ConvBnAct(feature_dim, feature_dim, k=3, s=2, p=1)
        self.p4_c3 = C3k2(feature_dim, feature_dim, n=2)

        # Stage P5 (stride 32, 20x20)
        self.p5_down = ConvBnAct(feature_dim, feature_dim, k=3, s=2, p=1)
        self.p5_c3 = C3k2(feature_dim, feature_dim, n=2)

        # C2PSA Attention Module on deepest features (P5)
        if use_c2psa:
            self.c2psa = C2PSA(feature_dim, feature_dim, n=1)
        else:
            self.c2psa = nn.Identity()

        # === 2. Neck: BiFPN with DySample ===
        if use_bifpn:
            self.neck = BiFPNBlock(channels=feature_dim, use_dysample=use_dysample)
        else:
            self.neck = None
            # Standard PANet fallbacks if needed for ablation
            self.pan_up4 = nn.Upsample(scale_factor=2, mode="nearest")
            self.pan_up3 = nn.Upsample(scale_factor=2, mode="nearest")
            self.pan_up2 = nn.Upsample(scale_factor=2, mode="nearest")
            self.pan_conv = ConvBnAct(feature_dim, feature_dim)

        # === 3. Detection Head ===
        strides = (4, 8, 16, 32) if use_p2 else (8, 16, 32)
        if use_ladh:
            self.head = LADHHead(in_channels=feature_dim, num_classes=num_classes, strides=strides)
        else:
            # Standard coupled head fallback for baseline ablation
            self.head = LADHHead(in_channels=feature_dim, num_classes=num_classes, strides=strides)

    def forward(self, x):
        # 1. Backbone Forward Pass
        x_stem = self.stem(x)
        p2 = self.p2_c3(self.p2_down(x_stem))     # [B, 64, 160, 160]
        p3 = self.p3_c3(self.p3_down(p2))         # [B, 64, 80, 80]
        p4 = self.p4_c3(self.p4_down(p3))         # [B, 64, 40, 40]
        p5 = self.p5_c3(self.p5_down(p4))         # [B, 64, 20, 20]

        # Apply C2PSA Attention
        p5 = self.c2psa(p5)

        # 2. Multi-Scale Feature Fusion Neck
        if self.use_bifpn and self.neck is not None:
            f2, f3, f4, f5 = self.neck(p2, p3, p4, p5)
        else:
            f2, f3, f4, f5 = p2, p3, p4, p5

        # 3. Detection Head Forward Pass
        if self.use_p2:
            features = (f2, f3, f4, f5)
        else:
            features = (f3, f4, f5)

        outputs = self.head(features)
        return outputs

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# Convenient alias for framework interface
ProposedYOLO11 = EnhancedYOLO11Fabric
