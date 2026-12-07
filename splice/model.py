"""Minimal 1D DISCO (Morel et al. 2025) with the Serrano et al. 2026 modifications:"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, vmap
from torch.nn.utils import parameters_to_vector

def standardize(x: torch.Tensor, dims, eps: float = 1e-6):
    mean = x.mean(dim=dims, keepdim=True)
    std = x.std(dim=dims, keepdim=True) + eps
    return (x - mean) / std, mean, std

class Down1D(nn.Module):
    def __init__(self, c_in, c_mid, c_out, norm_groups, groups):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_mid, 2, stride=2, padding=0, bias=False)
        self.n1 = nn.GroupNorm(norm_groups, c_mid, affine=False)
        self.conv2 = nn.Conv1d(c_mid, c_out, 3, stride=1, padding=1,
                               padding_mode="circular", groups=groups, bias=False)
        self.n2 = nn.GroupNorm(norm_groups, c_out, affine=False)

    def forward(self, x):
        x = F.gelu(self.n1(self.conv1(x)))
        x = F.gelu(self.n2(self.conv2(x)))
        return x

class Up1D(nn.Module):
    def __init__(self, c_in, c_out, norm_groups, groups):
        super().__init__()
        self.up = nn.ConvTranspose1d(c_in, c_in // 2, 2, stride=2, padding=0, bias=False)
        self.conv = nn.Conv1d(c_in, c_out, 3, stride=1, padding=1,
                              padding_mode="circular", groups=groups, bias=False)
        self.norm = nn.GroupNorm(norm_groups, c_out, affine=False)

    def forward(self, x1, x2):
        x = self.up(x1)
        x = torch.cat([x, x2], dim=1)
        return F.gelu(self.norm(self.conv(x)))

class OperatorNetwork1D(nn.Module):
    """U Net f_theta: (B, C=1, nx) -> (B, C=1, nx). All conv, no biases,"""

    def __init__(self, in_channels: int = 1, start: int = 8, norm_groups: int = 4):
        super().__init__()
        s = start
        self.adapter_in = nn.Conv1d(in_channels, s, 3, padding=1,
                                    padding_mode="circular", bias=False)
        self.conv_in = nn.Conv1d(s, s, 3, padding=1, padding_mode="circular", bias=False)
        self.norm_in = nn.GroupNorm(norm_groups, s, affine=False)
        self.downs = nn.ModuleList([
            Down1D(s, 2 * s, 2 * s, norm_groups, groups=2 * s),
            Down1D(2 * s, 4 * s, 4 * s, norm_groups, groups=4 * s),
            Down1D(4 * s, 8 * s, 8 * s, norm_groups, groups=8 * s),
            Down1D(8 * s, 16 * s, 16 * s, norm_groups, groups=16 * s),
        ])
        self.bott1 = nn.Conv1d(16 * s, 32 * s, 1, bias=False)
        self.bott_norm = nn.GroupNorm(norm_groups, 32 * s, affine=False)
        self.bott2 = nn.Conv1d(32 * s, 16 * s, 1, bias=False)
        self.ups = nn.ModuleList([
            Up1D(16 * s, 8 * s, norm_groups, groups=8 * s),
            Up1D(8 * s, 4 * s, norm_groups, groups=4 * s),
            Up1D(4 * s, 2 * s, norm_groups, groups=2 * s),
            Up1D(2 * s, s, norm_groups, groups=s),
        ])
        self.conv_out = nn.Conv1d(s, s, 3, padding=1, padding_mode="circular", bias=False)
        self.norm_out = nn.GroupNorm(norm_groups, s, affine=False)
        self.adapter_out = nn.Conv1d(s, in_channels, 3, padding=1,
                                     padding_mode="circular", bias=False)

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
        x = F.gelu(self.norm_out(self.conv_out(x)))
        return self.adapter_out(x)

class TransformerBlock(nn.Module):
    """Factorized space then time attention + MLP (pre norm)."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.ns = nn.LayerNorm(dim)
        self.attn_s = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.nt = nn.LayerNorm(dim)
        self.attn_t = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.nm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        B, T, S, C = x.shape
        h = x.reshape(B * T, S, C)
        h = self.ns(h)
        h = self.attn_s(h, h, h, need_weights=False)[0]
        x = x + h.reshape(B, T, S, C)
        h = x.transpose(1, 2).reshape(B * S, T, C)
        h = self.nt(h)
        h = self.attn_t(h, h, h, need_weights=False)[0]
        x = x + h.reshape(B, S, T, C).transpose(1, 2)
        return x + self.mlp(self.nm(x))

class Hypernetwork1D(nn.Module):
    def __init__(self, embed_dim=128, patch_size=8, n_blocks=4, num_heads=4,
                 n_states=1, max_t=32, max_s=64):
        super().__init__()
        d4 = embed_dim // 4
        self.adapter = nn.Linear(n_states, d4)
        assert patch_size == 8, "patch encoder is built for patch_size=8"
        self.encoder = nn.Sequential(
            nn.Conv1d(d4, d4, 2, stride=2), nn.GroupNorm(4, d4), nn.GELU(),
            nn.Conv1d(d4, d4, 2, stride=2), nn.GroupNorm(4, d4), nn.GELU(),
            nn.Conv1d(d4, embed_dim, 2, stride=2), nn.GroupNorm(4, embed_dim),
        )
        self.pos_t = nn.Parameter(torch.zeros(1, max_t, 1, embed_dim))
        self.pos_s = nn.Parameter(torch.zeros(1, 1, max_s, embed_dim))
        nn.init.trunc_normal_(self.pos_t, std=0.02)
        nn.init.trunc_normal_(self.pos_s, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads)
                                     for _ in range(n_blocks)])

    def forward(self, x):
        B, T, C, nx = x.shape
        h = x.permute(0, 1, 3, 2).reshape(B * T, nx, C)
        h = self.adapter(h)
        h = h.transpose(1, 2)
        h = self.encoder(h)
        S = h.shape[-1]
        h = h.transpose(1, 2).reshape(B, T, S, -1)
        h = h + self.pos_t[:, :T] + self.pos_s[:, :, :S]
        for blk in self.blocks:
            h = blk(h)
        return h.mean(dim=(1, 2))

def vector_to_param_dict(vec: torch.Tensor, ref_params: dict) -> dict:
    out, ptr = {}, 0
    B = vec.shape[0]
    for name, p in ref_params.items():
        n = p.numel()
        out[name] = vec[:, ptr:ptr + n].view(B, *p.shape)
        ptr += n
    return out

@dataclass
class DiscoConfig:
    embed_dim: int = 128
    patch_size: int = 8
    n_blocks: int = 4
    num_heads: int = 4
    bottleneck_dim: int = 2
    head_hidden_dim: int = 512
    opnn_start: int = 8
    n_states: int = 1
    rk4_steps: int = 2
    amp_channel: bool = False

class Disco1D(nn.Module):
    def __init__(self, cfg: DiscoConfig):
        super().__init__()
        self.cfg = cfg
        self.opnn = OperatorNetwork1D(cfg.n_states, cfg.opnn_start)
        for p in self.opnn.parameters():
            p.requires_grad_(False)
        self._ref_params = dict(self.opnn.named_parameters())
        self.n_opnn_params = parameters_to_vector(self.opnn.parameters()).numel()

        enc_states = cfg.n_states + (1 if cfg.amp_channel else 0)
        self.hpnn = Hypernetwork1D(cfg.embed_dim, cfg.patch_size, cfg.n_blocks,
                                   cfg.num_heads, enc_states)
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
        """context: (B, L, C, nx) raw fields. Returns theta (B, P), latent (B, Cb)"""
        x, _, _ = standardize(context, dims=(1, 3))
        if self.cfg.amp_channel:
            amp = context.std(dim=3, keepdim=True)
            amp = torch.log(amp + 1e-6)
            amp = (amp - amp.mean(dim=1, keepdim=True))
            x = torch.cat([x, amp.expand(-1, -1, -1, x.shape[3])], dim=2)
        latent = self.bottleneck(self.hpnn(x))
        theta, pre = self.theta_from_latent(latent, return_pre=True)
        if return_pre:
            return theta, latent, pre
        return theta, latent

    def theta_from_latent(self, latent: torch.Tensor, return_pre: bool = False):
        """latent (B, Cb) -> normalized operator weights theta (B, P)."""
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

    def _f(self, theta: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        pd = vector_to_param_dict(theta, self._ref_params)
        u = u.unsqueeze(1)
        out = vmap(functional_call, in_dims=(None, 0, 0))(self.opnn, pd, u)
        return out.squeeze(1)

    def step(self, u: torch.Tensor, theta: torch.Tensor, frac: float = 1.0) -> torch.Tensor:
        """Integrate du/ds = f_theta(u) over s in [0, frac] with fixed step RK4,"""
        z, mean, std = standardize(u, dims=(1, 2))
        n_sub = max(1, math.ceil(self.cfg.rk4_steps * frac))
        h = frac / n_sub
        for _ in range(n_sub):
            k1 = self._f(theta, z)
            k2 = self._f(theta, z + 0.5 * h * k1)
            k3 = self._f(theta, z + 0.5 * h * k2)
            k4 = self._f(theta, z + h * k3)
            z = z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return z * std + mean

    def forward(self, context: torch.Tensor, u_in: torch.Tensor):
        """Training forward: operator from `context`, applied to frame `u_in`."""
        theta, latent = self.encode(context)
        return self.step(u_in, theta, 1.0), latent
