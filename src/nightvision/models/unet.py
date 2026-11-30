"""U-Net conditionnel débruiteur, initialisé aléatoirement (aucun poids préentraîné)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


def _groups(channels: int) -> int:
    """Choisit un nombre de groupes GroupNorm qui divise le nombre de canaux."""
    for groups in (32, 16, 8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    """Encodage sinusoïdal du pas de diffusion t."""

    def __init__(self, dim: int) -> None:
        """Initialise l'encodage de dimension paire ``dim``."""
        super().__init__()
        if dim % 2:
            raise ValueError("la dimension de l'encodage temporel doit être paire")
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Transforme t (B,) en encodage (B, dim)."""
        half = self.dim // 2
        exponent = torch.arange(half, device=timesteps.device, dtype=torch.float32) / half
        freqs = torch.exp(-math.log(10_000.0) * exponent)
        args = timesteps.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=1)


class ResidualBlock(nn.Module):
    """Bloc résiduel modulé par l'encodage temporel."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float) -> None:
        """Construit le bloc ``in_ch`` → ``out_ch``."""
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Applique le bloc à ``x`` conditionné par ``emb``."""
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Auto-attention spatiale mono-tête, utilisée aux basses résolutions."""

    def __init__(self, channels: int) -> None:
        """Initialise la couche pour ``channels`` canaux."""
        super().__init__()
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applique l'attention avec une connexion résiduelle."""
        batch, channels, height, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch, 3, channels, height * width)
        q, k, v = (part.transpose(1, 2).unsqueeze(1) for part in qkv.unbind(dim=1))
        out = F.scaled_dot_product_attention(q, k, v).squeeze(1)
        out = out.transpose(1, 2).reshape(batch, channels, height, width)
        return x + self.proj(out)


class UNetLevel(nn.Module):
    """Un niveau du U-Net : deux blocs résiduels, avec attention optionnelle entre eux."""

    def __init__(
        self, in_ch: int, out_ch: int, time_dim: int, attention: bool, dropout: float
    ) -> None:
        """Construit le niveau."""
        super().__init__()
        self.block1 = ResidualBlock(in_ch, out_ch, time_dim, dropout)
        self.attention = SelfAttention(out_ch) if attention else nn.Identity()
        self.block2 = ResidualBlock(out_ch, out_ch, time_dim, dropout)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Applique le niveau."""
        return self.block2(self.attention(self.block1(x, emb)), emb)


class ConditionalUNet(nn.Module):
    """Prédit le bruit epsilon à partir de (x_t, t, condition).

    La condition (image sombre, et la carte d'illumination pour B et C) est concaténée
    à x_t sur l'axe des canaux.
    """

    def __init__(
        self,
        image_channels: int = 3,
        cond_channels: int = 3,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 2, 4),
        attention_levels: tuple[int, ...] = (3,),
        dropout: float = 0.1,
    ) -> None:
        """Construit le réseau."""
        super().__init__()
        self.cond_channels = cond_channels
        self.downscale = 2 ** (len(channel_mults) - 1)
        time_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.input_conv = nn.Conv2d(image_channels + cond_channels, base_channels, 3, padding=1)

        widths = [base_channels * mult for mult in channel_mults]
        self.down_levels = nn.ModuleList()
        channels = base_channels
        for level, width in enumerate(widths):
            self.down_levels.append(
                UNetLevel(channels, width, time_dim, level in attention_levels, dropout)
            )
            channels = width
        self.downsamples = nn.ModuleList(
            nn.Conv2d(width, width, 3, stride=2, padding=1) for width in widths[:-1]
        )
        self.middle = UNetLevel(channels, channels, time_dim, True, dropout)

        self.up_levels = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level in reversed(range(len(widths))):
            self.up_levels.append(
                UNetLevel(
                    channels + widths[level],
                    widths[level],
                    time_dim,
                    level in attention_levels,
                    dropout,
                )
            )
            channels = widths[level]
            if level > 0:
                self.upsamples.append(
                    nn.Sequential(
                        nn.Upsample(scale_factor=2, mode="nearest"),
                        nn.Conv2d(channels, channels, 3, padding=1),
                    )
                )

        self.output = nn.Sequential(
            nn.GroupNorm(_groups(channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, image_channels, 3, padding=1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Prédit le bruit ajouté à ``x_t`` au pas ``t``."""
        self._check_inputs(x_t, cond)
        emb = self.time_mlp(t)
        h = self.input_conv(torch.cat([x_t, cond], dim=1))
        skips = []
        for index, level in enumerate(self.down_levels):
            h = level(h, emb)
            skips.append(h)
            if index < len(self.downsamples):
                h = self.downsamples[index](h)
        h = self.middle(h, emb)
        for index, level in enumerate(self.up_levels):
            h = level(torch.cat([h, skips.pop()], dim=1), emb)
            if index < len(self.upsamples):
                h = self.upsamples[index](h)
        return self.output(h)

    def _check_inputs(self, x_t: torch.Tensor, cond: torch.Tensor) -> None:
        """Vérifie que les dimensions des entrées sont compatibles."""
        if cond.shape[1] != self.cond_channels:
            raise ValueError(f"condition à {cond.shape[1]} canaux, attendu {self.cond_channels}")
        if cond.shape[-2:] != x_t.shape[-2:]:
            raise ValueError("x_t et la condition doivent avoir la même taille spatiale")
        height, width = x_t.shape[-2:]
        if height % self.downscale or width % self.downscale:
            raise ValueError(f"H et W doivent être multiples de {self.downscale}")
