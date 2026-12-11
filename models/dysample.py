"""
DySample: Ultra-Lightweight Dynamic Point-Wise Upsampler
Reference: "DySample: Ultra-Lightweight Dynamic Upsampler" (arXiv:2307.02408)
Dynamically samples feature coordinates using content-adaptive learned point offsets.
Preserves high-frequency fabric yarn boundaries and sharp micro-defect contours.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DySample(nn.Module):
    def __init__(self, in_channels, scale=2, style="lp", groups=4):
        """
        style: 'lp' (linear projection) or 'pl' (point-wise learning)
        scale: upsampling factor (default: 2)
        groups: grouped sampling offsets
        """
        super().__init__()
        self.scale = scale
        self.style = style
        self.groups = groups
        assert in_channels >= groups and in_channels % groups == 0

        # Offset generation layer
        # Output channels: 2 * scale * scale * groups (for (x, y) offset pairs per sample point)
        out_channels = 2 * (scale ** 2) * groups
        self.offset_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        # Initialize offset to 0 for initial identity regular grid sampling
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

    def _generate_normal_grid(self, B, H, W, device):
        ys = torch.linspace(-1.0 + 1.0 / (H * self.scale), 1.0 - 1.0 / (H * self.scale), H * self.scale, device=device)
        xs = torch.linspace(-1.0 + 1.0 / (W * self.scale), 1.0 - 1.0 / (W * self.scale), W * self.scale, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=-1) # [sH, sW, 2]
        return grid.unsqueeze(0).repeat(B * self.groups, 1, 1, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        s = self.scale
        g = self.groups

        # Predict point offsets: [B, 2 * s * s * g, H, W]
        offset = self.offset_conv(x)
        
        # Reshape to pixel shuffle form for high-res grid
        # [B, 2 * g, s * H, s * W]
        offset = offset.view(B, 2 * g, s, s, H, W)
        offset = offset.permute(0, 1, 4, 2, 5, 3).reshape(B, 2 * g, H * s, W * s)
        
        # Reshape for group grid sampling: [B * g, H * s, W * s, 2]
        offset = offset.view(B, g, 2, H * s, W * s).permute(0, 1, 3, 4, 2)
        offset = offset.reshape(B * g, H * s, W * s, 2)

        # Normalize offset scale relative to grid step
        offset = offset * (1.0 / max(H * s, W * s))

        # Base regular grid
        base_grid = self._generate_normal_grid(B, H, W, x.device)
        sample_grid = (base_grid + offset).clamp(-1.0, 1.0)

        # Reshape x for grouped sampling: [B * g, C // g, H, W]
        x_grouped = x.view(B * g, C // g, H, W)

        # Dynamic point sampling via bilinear grid_sample
        sampled = F.grid_sample(
            x_grouped, sample_grid,
            mode="bilinear", padding_mode="border", align_corners=False
        )

        # Reshape back to [B, C, s * H, s * W]
        out = sampled.view(B, C, H * s, W * s)
        return out
