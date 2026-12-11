"""
LADH: Lightweight Asymmetric Decoupled Head
Decouples classification and bounding box regression into asymmetric pathways.
Uses Depthwise Separable Convolutions to reduce FLOPs and parameter count
while maintaining rapid gradient propagation for micro fabric defects.
Supports 4 detection scales: P2 (stride 4), P3 (stride 8), P4 (stride 16), P5 (stride 32).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class DWConvBnAct(nn.Module):
    """Depthwise Separable Convolution block (Depthwise 3x3 + Pointwise 1x1)."""
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, kernel_size=k, stride=s, padding=p, groups=in_c, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.act(self.dw_bn(self.dw(x)))
        x = self.act(self.pw_bn(self.pw(x)))
        return x

class LADHScaleHead(nn.Module):
    """Asymmetric Decoupled Detection Head for a single feature scale."""
    def __init__(self, in_channels=64, num_classes=6, reg_channels=64, cls_channels=64):
        super().__init__()
        self.num_classes = num_classes

        # Classification Branch (Standard Conv for semantic representation)
        self.cls_branch = nn.Sequential(
            nn.Conv2d(in_channels, cls_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cls_channels),
            nn.SiLU(),
            nn.Conv2d(cls_channels, cls_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cls_channels),
            nn.SiLU(),
            nn.Conv2d(cls_channels, num_classes, kernel_size=1, bias=True)
        )

        # Regression Branch (Lightweight Asymmetric Depthwise Separable Convolutions)
        self.reg_branch = nn.Sequential(
            DWConvBnAct(in_channels, reg_channels, k=3, p=1),
            DWConvBnAct(reg_channels, reg_channels, k=3, p=1),
            nn.Conv2d(reg_channels, 4, kernel_size=1, bias=True)
        )

        # Initialize classification bias for focal loss stability
        prior_prob = 0.01
        bias_val = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_branch[-1].bias, bias_val)

    def forward(self, x):
        cls_logits = self.cls_branch(x)   # [B, num_classes, H, W]
        bbox_preds = self.reg_branch(x)   # [B, 4, H, W] (offset / box coordinates)
        return cls_logits, bbox_preds

class LADHHead(nn.Module):
    """
    Multi-Scale Lightweight Asymmetric Decoupled Head for P2, P3, P4, P5.
    """
    def __init__(self, in_channels=64, num_classes=6, strides=(4, 8, 16, 32)):
        super().__init__()
        self.strides = strides
        self.num_classes = num_classes

        self.heads = nn.ModuleList([
            LADHScaleHead(in_channels=in_channels, num_classes=num_classes)
            for _ in strides
        ])

    def forward(self, features):
        """
        features: list/tuple of [p2, p3, p4, p5]
        """
        all_cls = []
        all_box = []

        for feat, head, stride in zip(features, self.heads, self.strides):
            cls_out, box_out = head(feat)
            B, _, H, W = cls_out.shape

            # Permute to [B, H*W, num_classes] and [B, H*W, 4]
            cls_flat = cls_out.permute(0, 2, 3, 1).reshape(B, H * W, self.num_classes)
            box_flat = box_out.permute(0, 2, 3, 1).reshape(B, H * W, 4)

            # Generate anchor grid coordinates for this scale
            grid_y, grid_x = torch.meshgrid(
                torch.arange(H, device=feat.device),
                torch.arange(W, device=feat.device),
                indexing="ij"
            )
            grid = torch.stack((grid_x, grid_y), dim=-1).reshape(1, H * W, 2).float() # [1, H*W, 2]

            # Decode normalized box center and dimensions
            cxcy = (grid + torch.sigmoid(box_flat[..., :2])) * stride
            wh = torch.exp(box_flat[..., 2:].clamp(-4.0, 4.0)) * stride
            decoded_box = torch.cat((cxcy, wh), dim=-1) # [B, H*W, 4] in image pixels

            all_cls.append(cls_flat)
            all_box.append(decoded_box)

        # Concatenate across all scales
        total_cls = torch.cat(all_cls, dim=1) # [B, total_anchors, num_classes]
        total_box = torch.cat(all_box, dim=1) # [B, total_anchors, 4]

        return {
            "pred_cls": total_cls,
            "pred_boxes": total_box,
            "raw_cls": all_cls,
            "raw_boxes": all_box
        }
