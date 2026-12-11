"""
Normalized Wasserstein Distance (NWD) Loss Implementation
Reference: "A Normalized Gaussian Wasserstein Distance for Tiny Object Detection" (IJCAI 2022)
Models bounding boxes as 2D Gaussian distributions to compute Wasserstein distance.
Provides smooth, non-zero gradient even when tiny fabric defects have non-overlapping bounding boxes.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def compute_nwd(pred_boxes, target_boxes, constant=12.0, eps=1e-7):
    """
    Computes Normalized Wasserstein Distance (NWD) between predicted and target boxes.
    pred_boxes: [N, 4] in (cx, cy, w, h)
    target_boxes: [N, 4] in (cx, cy, w, h)
    constant C: tuning parameter related to dataset object scale (default 12.0)
    """
    if pred_boxes.numel() == 0:
        return torch.tensor(0.0, device=pred_boxes.device, requires_grad=True)

    # Centers
    cx1, cy1, w1, h1 = pred_boxes[:, 0], pred_boxes[:, 1], pred_boxes[:, 2], pred_boxes[:, 3]
    cx2, cy2, w2, h2 = target_boxes[:, 0], target_boxes[:, 1], target_boxes[:, 2], target_boxes[:, 3]

    # Center distance squared
    center_dist_sq = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2

    # Shape distance squared
    shape_dist_sq = ((w1 - w2) ** 2 + (h1 - h2) ** 2) / 4.0

    # 2nd Wasserstein distance squared
    w2_dist_sq = center_dist_sq + shape_dist_sq
    w2_dist = torch.sqrt(w2_dist_sq.clamp(min=eps))

    # Normalized Wasserstein Distance metric in [0, 1]
    nwd_metric = torch.exp(-w2_dist / constant)

    # NWD Loss
    nwd_loss = 1.0 - nwd_metric
    return nwd_loss.mean()

class NWDLoss(nn.Module):
    def __init__(self, constant=12.0):
        super().__init__()
        self.constant = constant

    def forward(self, pred, target):
        return compute_nwd(pred, target, constant=self.constant)
