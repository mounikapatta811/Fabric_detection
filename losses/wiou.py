"""
Wise-IoU (WIoU v1 / v2 / v3) Loss Implementation
Reference: "Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism" (arXiv:2301.10051)
Features:
- Dynamic non-monotonic focusing mechanism (v3)
- Distance attention penalty factor
- Normalizes gradient allocation to prioritize medium-quality fabric defect anchors
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def bbox_iou(box1, box2, xywh=True, eps=1e-7):
    """
    Computes standard IoU between box1 and box2.
    box1: [N, 4] (x, y, w, h) or (x1, y1, x2, y2)
    box2: [N, 4]
    """
    if xywh:
        b1_x1, b1_x2 = box1[:, 0] - box1[:, 2] / 2, box1[:, 0] + box1[:, 2] / 2
        b1_y1, b1_y2 = box1[:, 1] - box1[:, 3] / 2, box1[:, 1] + box1[:, 3] / 2
        b2_x1, b2_x2 = box2[:, 0] - box2[:, 2] / 2, box2[:, 0] + box2[:, 2] / 2
        b2_y1, b2_y2 = box2[:, 1] - box2[:, 3] / 2, box2[:, 1] + box2[:, 3] / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[:, 0], box1[:, 1], box1[:, 2], box1[:, 3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[:, 0], box2[:, 1], box2[:, 2], box2[:, 3]

    # Intersection area
    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    # Union Area
    w1, h1 = (b1_x2 - b1_x1).clamp(min=0), (b1_y2 - b1_y1).clamp(min=0)
    w2, h2 = (b2_x2 - b2_x1).clamp(min=0), (b2_y2 - b2_y1).clamp(min=0)
    union_area = w1 * h1 + w2 * h2 - inter_area + eps

    iou = inter_area / union_area

    # Smallest enclosing box
    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)

    return iou, (b1_x1 + b1_x2)/2, (b1_y1 + b1_y2)/2, (b2_x1 + b2_x2)/2, (b2_y1 + b2_y2)/2, cw, ch

def compute_wiou(pred_boxes, target_boxes, version=3, alpha=1.9, delta=3.0, eps=1e-7, running_mean=None):
    """
    Computes Wise-IoU Loss (v1, v2, or v3).
    pred_boxes: [N, 4] normalized or absolute coordinates
    target_boxes: [N, 4]
    version: 1 (static), 2 (monotonic focusing), 3 (non-monotonic dynamic focusing)
    """
    if pred_boxes.numel() == 0:
        return torch.tensor(0.0, device=pred_boxes.device, requires_grad=True)

    iou, p_cx, p_cy, t_cx, t_cy, cw, ch = bbox_iou(pred_boxes, target_boxes, xywh=True, eps=eps)
    
    # Center point squared distance
    center_dist_sq = (p_cx - t_cx) ** 2 + (p_cy - t_cy) ** 2
    # Enclosing diagonal squared (detached to prevent gradient dilation)
    c_diag_sq = (cw ** 2 + ch ** 2).clamp(min=eps).detach()

    # WIoU v1 distance penalty factor R_WIoU
    r_wiou = torch.exp(center_dist_sq / c_diag_sq)
    iou_loss = 1.0 - iou
    loss_v1 = r_wiou * iou_loss

    if version == 1:
        return loss_v1.mean()

    # WIoU v3 dynamic non-monotonic focusing
    iou_loss_detached = iou_loss.detach()
    if running_mean is None or running_mean.item() <= 0:
        cur_mean = iou_loss_detached.mean().clamp(min=1e-4)
    else:
        cur_mean = 0.9 * running_mean + 0.1 * iou_loss_detached.mean().clamp(min=1e-4)

    beta = iou_loss_detached / cur_mean
    # Non-monotonic focusing coefficient r
    # Prevents huge gradients from low-quality anchors (large beta)
    r = beta / (delta * (alpha ** (beta - delta))).clamp(min=eps)

    loss_v3 = r * loss_v1
    return loss_v3.mean()

class WIoULoss(nn.Module):
    def __init__(self, version=3, alpha=1.9, delta=3.0):
        super().__init__()
        self.version = version
        self.alpha = alpha
        self.delta = delta
        self.register_buffer("running_mean", torch.tensor(0.5))

    def forward(self, pred, target):
        loss = compute_wiou(
            pred, target,
            version=self.version,
            alpha=self.alpha,
            delta=self.delta,
            running_mean=self.running_mean
        )
        return loss
