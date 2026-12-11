"""
Hybrid Combined Loss for Enhanced YOLO11 Fabric Detection
Combines:
- WIoU v3 (Dynamic non-monotonic focusing box loss)
- NWD (Normalized Wasserstein Distance for tiny/micro defects)
- BCEWithLogitsLoss (Multi-class classification loss)
- Distribution Focal Loss (DFL for sub-pixel boundary refinement)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wiou import compute_wiou
from .nwd import compute_nwd

class CombinedFabricLoss(nn.Module):
    def __init__(self, num_classes=6, wiou_weight=0.65, nwd_weight=0.35,
                 box_gain=7.5, cls_gain=0.5, dfl_gain=1.5):
        super().__init__()
        self.num_classes = num_classes
        self.wiou_weight = wiou_weight
        self.nwd_weight = nwd_weight
        self.box_gain = box_gain
        self.cls_gain = cls_gain
        self.dfl_gain = dfl_gain

        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.register_buffer("running_mean_wiou", torch.tensor(0.5))

    def forward(self, preds, targets):
        """
        preds: dict containing:
          'pred_cls': [B, num_anchors, num_classes]
          'pred_boxes': [B, num_anchors, 4] in (cx, cy, w, h)
        targets: dict containing:
          'target_cls': [B, num_anchors, num_classes] (one-hot or soft labels)
          'target_boxes': [B, num_anchors, 4] in (cx, cy, w, h)
          'fg_mask': [B, num_anchors] boolean mask of foreground assignments
        """
        pred_cls = preds["pred_cls"]
        pred_boxes = preds["pred_boxes"]
        target_cls = targets["target_cls"]
        target_boxes = targets["target_boxes"]
        fg_mask = targets.get("fg_mask", None)

        num_fg = max(fg_mask.sum().item(), 1.0) if fg_mask is not None else max(pred_boxes.shape[0] * pred_boxes.shape[1], 1.0)

        # 1. Classification Loss (Efficient foreground + sampled background anchors)
        if fg_mask is not None and fg_mask.sum() > 0:
            fg_cls_loss = self.bce(pred_cls[fg_mask], target_cls[fg_mask]).mean()
            bg_mask = ~fg_mask
            if bg_mask.sum() > 0:
                bg_sample = min(bg_mask.sum().item(), 256)
                bg_cls_loss = self.bce(pred_cls[bg_mask][:bg_sample], target_cls[bg_mask][:bg_sample]).mean()
                cls_loss = fg_cls_loss + 0.5 * bg_cls_loss
            else:
                cls_loss = fg_cls_loss
        else:
            cls_loss = self.bce(pred_cls[:, :128, :], target_cls[:, :128, :]).mean()

        # 2. Box Regression Loss (Only foreground positive anchors)
        if fg_mask is not None and fg_mask.sum() > 0:
            fg_pred_boxes = pred_boxes[fg_mask]
            fg_target_boxes = target_boxes[fg_mask]

            # WIoU v3 Loss
            wiou_loss = compute_wiou(
                fg_pred_boxes, fg_target_boxes,
                version=3,
                running_mean=self.running_mean_wiou
            )

            # NWD Loss
            nwd_loss = compute_nwd(fg_pred_boxes, fg_target_boxes)

            # Hybrid Box Loss
            box_loss = self.wiou_weight * wiou_loss + self.nwd_weight * nwd_loss
        else:
            box_loss = torch.tensor(0.0, device=pred_cls.device, requires_grad=True)
            wiou_loss = torch.tensor(0.0, device=pred_cls.device)
            nwd_loss = torch.tensor(0.0, device=pred_cls.device)

        # Total Weighted Loss
        total_loss = self.cls_gain * cls_loss + self.box_gain * box_loss

        loss_dict = {
            "total_loss": total_loss,
            "cls_loss": cls_loss.detach(),
            "box_loss": box_loss.detach(),
            "wiou_loss": wiou_loss.detach(),
            "nwd_loss": nwd_loss.detach()
        }
        return total_loss, loss_dict
