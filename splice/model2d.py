"""Disco2D: 2D port of the minimal DISCO (see model.py for the 1D original)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, vmap
from torch.nn.utils import parameters_to_vector

from .model import standardize, vector_to_param_dict, TransformerBlock

class MixedConv2d(nn.Module):
    """3x3 conv with mixed boundary handling: circular padding along H"""

    def __init__(self, c_in, c_out, groups=1, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, stride=1, padding=0,
                              groups=groups, bias=bias)

    def forward(self, x):
        x = F.pad(x, (0, 0, 1, 1), mode="circular")
        x = F.pad(x, (1, 1, 0, 0), mode="replicate")
        return self.conv(x)

def _conv3(c_in, c_out, groups, bc):
    if bc == "mixed":
        return MixedConv2d(c_in, c_out, groups=groups)
    return nn.Conv2d(c_in, c_out, 3, stride=1, padding=1,
                     padding_mode="circular", groups=groups, bias=False)

class Down2D(nn.Module):
    def __init__(self, c_in, c_mid, c_out, norm_groups, groups, bc="circular"):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_mid, 2, stride=2, padding=0, bias=False)
        self.n1 = nn.GroupNorm(norm_groups, c_mid, affine=False)
        self.conv2 = _conv3(c_mid, c_out, groups, bc)
        self.n2 = nn.GroupNorm(norm_groups, c_out, affine=False)

    def forward(self, x):
        x = F.gelu(self.n1(self.conv1(x)))
        return F.gelu(self.n2(self.conv2(x)))

class Up2D(nn.Module):
    def __init__(self, c_in, c_out, norm_groups, groups, bc="circular"):
        super().__init__()
        self.up = nn.ConvTranspose2d(c_in, c_in // 2, 2, stride=2, padding=0, bias=False)
        self.conv = _conv3(c_in, c_out, groups, bc)
        self.norm = nn.GroupNorm(norm_groups, c_out, affine=False)

    def forward(self, x1, x2):
        x = torch.cat([self.up(x1), x2], dim=1)
        return F.gelu(self.norm(self.conv(x)))

class OperatorNetwork2D(nn.Module):
    def __init__(self, in_channels: int = 1, start: int = 8, norm_groups: int = 4,
                 bc: str = "circular"):
        super().__init__()
        s = start
        self.adapter_in = _conv3(in_channels, s, 1, bc)
        self.conv_in = _conv3(s, s, 1, bc)
        self.norm_in = nn.GroupNorm(norm_groups, s, affine=False)
        self.downs = nn.ModuleList([
            Down2D(s, 2 * s, 2 * s, norm_groups, 2 * s, bc),
            Down2D(2 * s, 4 * s, 4 * s, norm_groups, 4 * s, bc),
            Down2D(4 * s, 8 * s, 8 * s, norm_groups, 8 * s, bc),
            Down2D(8 * s, 16 * s, 16 * s, norm_groups, 16 * s, bc),
        ])
        self.bott1 = nn.Conv2d(16 * s, 32 * s, 1, bias=False)
        self.bott_norm = nn.GroupNorm(norm_groups, 32 * s, affine=False)
        self.bott2 = nn.Conv2d(32 * s, 16 * s, 1, bias=False)
        self.ups = nn.ModuleList([
            Up2D(16 * s, 8 * s, norm_groups, 8 * s, bc),
            Up2D(8 * s, 4 * s, norm_groups, 4 * s, bc),
            Up2D(4 * s, 2 * s, norm_groups, 2 * s, bc),
            Up2D(2 * s, s, norm_groups, s, bc),
        ])
        self.conv_out = _conv3(s, s, 1, bc)
        self.norm_out = nn.GroupNorm(norm_groups, s, affine=False)
        self.adapter_out = _conv3(s, in_channels, 1, bc)

    def forward(self, x):
        x = self.adapter_in(x)
        x1 = F.gelu(self.norm_in(self.conv_in(x)))
        x2 = self.downs[0](x1)
        x3 = self.downs[1](x2)
        x4 = self.downs[2](x3)
        x5 = self.downs[3](x4)
        x5 = x5 + self.bott2(F.gelu(self.bott_norm(self.bott1(x5))))
        x = self.ups[0](x5, x4)
        x = self.ups[1](x, x3)
        x = self.ups[2](x, x2)
        x = self.ups[3](x, x1)
        return self.adapter_out(F.gelu(self.norm_out(self.conv_out(x))))

class Hypernetwork2D(nn.Module):
    def __init__(self, embed_dim=128, patch_size=8, n_blocks=4, num_heads=4,
                 n_states=1, max_t=32, max_hw=32):
        super().__init__()
        d4 = embed_dim // 4
        self.adapter = nn.Linear(n_states, d4)
        assert patch_size == 8
        self.encoder = nn.Sequential(
            nn.Conv2d(d4, d4, 2, stride=2), nn.GroupNorm(4, d4), nn.GELU(),
            nn.Conv2d(d4, d4, 2, stride=2), nn.GroupNorm(4, d4), nn.GELU(),
            nn.Conv2d(d4, embed_dim, 2, stride=2), nn.GroupNorm(4, embed_dim),
        )
        self.pos_t = nn.Parameter(torch.zeros(1, max_t, 1, embed_dim))
        self.pos_r = nn.Parameter(torch.zeros(1, 1, max_hw, 1, embed_dim))
        self.pos_c = nn.Parameter(torch.zeros(1, 1, 1, max_hw, embed_dim))
        for p in (self.pos_t, self.pos_r, self.pos_c):
            nn.init.trunc_normal_(p, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads)
                                     for _ in range(n_blocks)])

    def forward(self, x):
        B, T, C, H, W = x.shape
        h = x.reshape(B * T, C, H, W).permute(0, 2, 3, 1)
        h = self.adapter(h).permute(0, 3, 1, 2)
        h = self.encoder(h)
        _, E, hh, ww = h.shape
        h = h.permute(0, 2, 3, 1).reshape(B, T, hh, ww, E)
        h = h + self.pos_t[:, :T, :, None] + self.pos_r[:, :, :hh] + self.pos_c[:, :, :, :ww]
        h = h.reshape(B, T, hh * ww, E)
        for blk in self.blocks:
            h = blk(h)
        return h.mean(dim=(1, 2))

@dataclass
class Disco2DConfig:
    embed_dim: int = 128
    patch_size: int = 8
    n_blocks: int = 4
    num_heads: int = 4
    bottleneck_dim: int = 2
    head_hidden_dim: int = 512
    opnn_start: int = 8
    n_states: int = 1
    rk4_steps: int = 2
    bc: str = "circular"
    max_hw: int = 32

class Disco2D(nn.Module):
    def __init__(self, cfg: Disco2DConfig):
        super().__init__()
        self.cfg = cfg
        self.opnn = OperatorNetwork2D(cfg.n_states, cfg.opnn_start, bc=cfg.bc)
        for p in self.opnn.parameters():
            p.requires_grad_(False)
        self._ref_params = dict(self.opnn.named_parameters())
        self.n_opnn_params = parameters_to_vector(self.opnn.parameters()).numel()

        self.hpnn = Hypernetwork2D(cfg.embed_dim, cfg.patch_size, cfg.n_blocks,
                                   cfg.num_heads, cfg.n_states, max_hw=cfg.max_hw)
        self.bottleneck = nn.Linear(cfg.embed_dim, cfg.bottleneck_dim)
        self.param_gen = nn.Sequential(
            nn.Linear(cfg.bottleneck_dim, cfg.head_hidden_dim), nn.GELU(),
            nn.Linear(cfg.head_hidden_dim, cfg.head_hidden_dim), nn.GELU(),
            nn.Linear(cfg.head_hidden_dim, self.n_opnn_params),
        )
        norms = {k: torch.full_like(v, v.abs().max().item())
                 for k, v in self._ref_params.items()}
        self.register_buffer("theta_norm", parameters_to_vector(norms.values()))

    def encode(self, context: torch.Tensor, return_pre: bool = False):
        """context: (B, L, C, H, W) raw. Returns theta (B, P), latent (B, Cb)"""
        x, _, _ = standardize(context, dims=(1, 3, 4))
        latent = self.bottleneck(self.hpnn(x))
        theta, pre = self.theta_from_latent(latent, return_pre=True)
        if return_pre:
            return theta, latent, pre
        return theta, latent

    def theta_from_latent(self, latent: torch.Tensor, return_pre: bool = False):
        """latent (B, Cb) -> theta (B, P); see Disco1D.theta_from_latent."""
        theta = self.param_gen(latent)
        n = self.theta_norm
        theta = theta * n / n.pow(2).mean().sqrt()
        pre = theta / n

        def signed_sigmoid(z, factor=2.0):
            return factor * (2 * torch.sigmoid(2 * z / factor) - 1)

        theta = n * signed_sigmoid(pre)
        if return_pre:
            return theta, pre
        return theta

    def _f(self, theta, u):
        pd = vector_to_param_dict(theta, self._ref_params)
        u = u.unsqueeze(1)
        return vmap(functional_call, in_dims=(None, 0, 0))(self.opnn, pd, u).squeeze(1)

    def step(self, u: torch.Tensor, theta: torch.Tensor, frac: float = 1.0):
        """u: (B, C, H, W); theta: (B, P). Fractional RK4 step with per frame standardization."""
        z, mean, std = standardize(u, dims=(1, 2, 3))
        n_sub = max(1, math.ceil(self.cfg.rk4_steps * frac))
        h = frac / n_sub
        for _ in range(n_sub):
            k1 = self._f(theta, z)
            k2 = self._f(theta, z + 0.5 * h * k1)
            k3 = self._f(theta, z + 0.5 * h * k2)
            k4 = self._f(theta, z + h * k3)
            z = z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return z * std + mean

    def forward(self, context, u_in):
        theta, latent = self.encode(context)
        return self.step(u_in, theta, 1.0), latent
