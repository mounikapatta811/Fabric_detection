"""
C2PSA: Cross Stage Partial with Pointwise Spatial Attention
Module integrated into the deepest backbone stage to capture global context
and suppress repetitive fabric weave textures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBnAct(nn.Module):
    def __init__(self, in_c, out_c, k=1, s=1, p=0, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class PSABlock(nn.Module):
    """
    Pointwise Spatial Attention Block.
    Computes spatial multi-head self-attention on feature tokens with MLP residual.
    """
    def __init__(self, c, num_heads=4, attn_ratio=0.5):
        super().__init__()
        self.c = c
        self.num_heads = num_heads
        self.key_dim = int(c * attn_ratio) // num_heads
        self.scale = self.key_dim ** -0.5

        self.qkv = ConvBnAct(c, 2 * self.key_dim * num_heads + c, k=1, act=False)
        self.proj = ConvBnAct(c, c, k=1, act=False)
        self.pe = ConvBnAct(c, c, k=3, s=1, p=1, g=c, act=False)  # Depthwise positional encoding

        # Feed Forward Network (FFN)
        self.ffn = nn.Sequential(
            ConvBnAct(c, c * 2, k=1, act=True),
            ConvBnAct(c * 2, c, k=1, act=False)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W

        # Positional encoding
        x = x + self.pe(x)

        # Q, K, V projections
        qkv = self.qkv(x)
        q, k, v = torch.split(qkv, [self.key_dim * self.num_heads, self.key_dim * self.num_heads, C], dim=1)

        # Reshape to [B, num_heads, N, key_dim]
        q = q.reshape(B, self.num_heads, self.key_dim, N).permute(0, 1, 3, 2)
        k = k.reshape(B, self.num_heads, self.key_dim, N).permute(0, 1, 3, 2)
        v = v.reshape(B, self.num_heads, C // self.num_heads, N).permute(0, 1, 3, 2)

        # Scaled dot-product attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        out = self.proj(out)

        # Residual connections with attention and FFN
        x = x + out
        x = x + self.ffn(x)
        return x

class C2PSA(nn.Module):
    """
    CSP Bottleneck with Pointwise Spatial Attention (C2PSA).
    Splits channel features, routes half through PSA blocks, and concats back.
    """
    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__()
        assert c1 == c2, f"C2PSA requires matching channels c1={c1} == c2={c2}"
        self.c = int(c1 * e)
        self.cv1 = ConvBnAct(c1, 2 * self.c, 1, 1, 0)
        self.cv2 = ConvBnAct(2 * self.c, c1, 1, 1, 0)
        self.m = nn.Sequential(*(PSABlock(self.c) for _ in range(n)))

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))
