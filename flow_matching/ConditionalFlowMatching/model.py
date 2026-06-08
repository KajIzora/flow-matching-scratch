"""Conditional velocity model  v_theta(theta_t, t, I)  for Flow Matching Posterior Estimation.

Components:
  - SinusoidalTimeEmbedding : scalar time -> fixed-basis frequency features
  - ImageEncoder            : small CNN, (B, 1, 64, 64) -> (B, image_embed_dim)
  - ConditionalVelocityModel: concat(theta_t, t_embed, image_embed) -> MLP -> 2-d velocity
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for t in [0, 1]."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"SinusoidalTimeEmbedding dim must be even, got {dim}")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(-1).to(torch.float32)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * 2.0 * math.pi
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ImageEncoder(nn.Module):
    """CNN encoder: (B, 1, H, W) -> (B, embed_dim). Assumes 64x64 input."""

    def __init__(
        self,
        embed_dim: int = 128,
        channels: tuple[int, ...] = (32, 64, 128),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch in channels:
            layers += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
                nn.SiLU(),
            ]
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)
        # Three stride-2 convs on a 64x64 image -> 8x8 spatial
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1] * 8 * 8, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(img))


class ConditionalVelocityModel(nn.Module):
    """v_theta(theta_t, t, I) -> predicted 2-d velocity."""

    def __init__(
        self,
        theta_dim: int = 2,
        image_embed_dim: int = 128,
        time_embed_dim: int = 64,
        hidden_dim: int = 256,
        n_hidden: int = 3,
    ) -> None:
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.image_encoder = ImageEncoder(embed_dim=image_embed_dim)

        in_dim = theta_dim + time_embed_dim + image_embed_dim
        layers: list[nn.Module] = []
        prev = in_dim
        for _ in range(n_hidden):
            layers += [nn.Linear(prev, hidden_dim), nn.SiLU()]
            prev = hidden_dim
        layers += [nn.Linear(prev, theta_dim)]
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        theta_t: torch.Tensor,
        t: torch.Tensor,
        image: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_embed(t)
        img_emb = self.image_encoder(image)
        x = torch.cat([theta_t, t_emb, img_emb], dim=-1)
        return self.mlp(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
