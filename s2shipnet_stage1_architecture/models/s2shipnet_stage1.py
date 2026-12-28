"""
S²-ShipNet Stage 1: SGTAM + SAME masked SAR reconstruction.

Paper-grounded components:
  Eq. (6): patch tokenization
  Eq. (7): scattering saliency score
  Eq. (8): Top-k salient token selection
  Eq. (9): Mamba selective state-space sequence modelling
  Eq. (10): scattering-aware projection
  Eq. (11): masked-patch reconstruction
  Eq. (12): reconstruction loss

IMPORTANT:
The manuscript does not numerically specify patch size P, Top-k ratio,
Mamba internal dimensions, or the exact saliency function S(x_i).
These are explicit implementation parameters below, NOT claimed as
paper-reported hyperparameters. Confirm them against supplementary
materials / author implementation before the definitive experiment.

No non-Mamba fallback is provided. The model raises an informative
ImportError if mamba-ssm is unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
except Exception as exc:  # preserve import-time diagnostics
    Mamba = None
    _MAMBA_IMPORT_ERROR = exc
else:
    _MAMBA_IMPORT_ERROR = None


@dataclass
class Stage1Config:
    image_size: int = 1024
    in_channels: int = 1
    patch_size: int = 16             # implementation choice; paper leaves P symbolic
    embed_dim: int = 192             # implementation choice
    keep_ratio: float = 0.50         # implementation choice; paper leaves k unspecified
    mamba_layers: int = 4            # implementation choice
    mamba_state_dim: int = 16        # implementation choice
    mamba_conv_width: int = 4        # implementation choice
    mamba_expand: int = 2            # implementation choice
    decoder_dim: int = 192           # implementation choice
    decoder_depth: int = 2           # implementation choice
    norm_target: bool = False        # preserve SAR intensity scale by default

    def validate(self) -> None:
        if self.image_size <= 0 or self.patch_size <= 0:
            raise ValueError("image_size and patch_size must be positive")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if not (0.0 < self.keep_ratio < 1.0):
            raise ValueError("keep_ratio must be strictly between 0 and 1")
        if min(self.embed_dim, self.decoder_dim, self.mamba_layers) <= 0:
            raise ValueError("model dimensions and layer count must be positive")


class PatchEmbed(nn.Module):
    def __init__(self, cfg: Stage1Config):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Conv2d(
            cfg.in_channels, cfg.embed_dim,
            kernel_size=cfg.patch_size, stride=cfg.patch_size
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
        if x.shape[-2:] != (self.cfg.image_size, self.cfg.image_size):
            raise ValueError(
                f"Expected {self.cfg.image_size}x{self.cfg.image_size}; "
                f"got {tuple(x.shape[-2:])}"
            )
        fmap = self.proj(x)
        h, w = fmap.shape[-2:]
        tokens = fmap.flatten(2).transpose(1, 2)
        return tokens, h, w


class ScatteringSaliency(nn.Module):
    """
    Learnable patch saliency scorer S(x_i), Eq. (7).
    A small MLP scores each embedded patch. This is a concrete
    implementation of the manuscript's unspecified S(.) function.
    """
    def __init__(self, dim: int):
        super().__init__()
        hidden = max(dim // 4, 16)
        self.score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.score(tokens).squeeze(-1)


class SAME(nn.Module):
    """Mamba sequence encoder for salient visible SAR tokens, Eq. (9)-(10)."""
    def __init__(self, cfg: Stage1Config):
        super().__init__()
        if Mamba is None:
            raise ImportError(
                "S²-ShipNet SAME requires the real mamba-ssm package. "
                "No Transformer/CNN fallback is used. Original import error: "
                f"{_MAMBA_IMPORT_ERROR!r}"
            )
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm": nn.LayerNorm(cfg.embed_dim),
                "mamba": Mamba(
                    d_model=cfg.embed_dim,
                    d_state=cfg.mamba_state_dim,
                    d_conv=cfg.mamba_conv_width,
                    expand=cfg.mamba_expand,
                )
            })
            for _ in range(cfg.mamba_layers)
        ])
        self.projection = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim),
            nn.Linear(cfg.embed_dim, cfg.embed_dim)
        )

    def forward(self, visible_tokens: torch.Tensor) -> torch.Tensor:
        x = visible_tokens
        for layer in self.layers:
            x = x + layer["mamba"](layer["norm"](x))
        return self.projection(x)


class SGTAM(nn.Module):
    """
    Target-aware masking:
      - score all patch tokens;
      - select Top-k high-saliency tokens (Eq. 7-8);
      - keep salient tokens visible;
      - mask a configurable fraction of the remaining low-saliency tokens.
    The precise saliency formula and k are not numerically fixed in the paper.
    """
    def __init__(self, cfg: Stage1Config):
        super().__init__()
        self.cfg = cfg
        self.saliency = ScatteringSaliency(cfg.embed_dim)

    def forward(self, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, length, dim = tokens.shape
        scores = self.saliency(tokens)
        k = max(1, min(length - 1, int(round(length * self.cfg.keep_ratio))))
        salient_idx = scores.topk(k, dim=1, largest=True, sorted=True).indices

        salient_mask = torch.zeros(
            (b, length), dtype=torch.bool, device=tokens.device
        )
        salient_mask.scatter_(1, salient_idx, True)

        # Randomly retain additional background/context tokens so that
        # reconstruction targets exist while high-saliency tokens stay visible.
        # This random masking policy is an implementation choice.
        target_visible = max(k, int(round(length * (1.0 - 0.25))))
        extra_count = min(length - k, max(0, target_visible - k))
        random_scores = torch.rand((b, length), device=tokens.device)
        random_scores = random_scores.masked_fill(salient_mask, float("-inf"))
        extra_idx = random_scores.topk(
            max(extra_count, 1), dim=1, largest=True
        ).indices if extra_count > 0 else None

        visible_mask = salient_mask.clone()
        if extra_idx is not None:
            visible_mask.scatter_(1, extra_idx, True)

        visible_idx = [
            torch.nonzero(visible_mask[i], as_tuple=False).squeeze(1)
            for i in range(b)
        ]
        masked_idx = [
            torch.nonzero(~visible_mask[i], as_tuple=False).squeeze(1)
            for i in range(b)
        ]

        # Fixed visible count across the batch due to same sequence length
        # and same k/target_visible.
        visible = torch.stack(
            [tokens[i].index_select(0, visible_idx[i]) for i in range(b)], dim=0
        )
        return {
            "scores": scores,
            "visible": visible,
            "visible_mask": visible_mask,
            "visible_indices": torch.stack(visible_idx, dim=0),
            "masked_mask": ~visible_mask,
            "masked_indices": masked_idx,
            "salient_mask": salient_mask,
        }


class ReconstructionHead(nn.Module):
    def __init__(self, cfg: Stage1Config):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.decoder_dim))
        self.input_proj = nn.Linear(cfg.embed_dim, cfg.decoder_dim)
        self.decoder = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(cfg.decoder_dim),
                nn.Linear(cfg.decoder_dim, cfg.decoder_dim * 4),
                nn.GELU(),
                nn.Linear(cfg.decoder_dim * 4, cfg.decoder_dim),
            )
            for _ in range(cfg.decoder_depth)
        ])
        self.norm = nn.LayerNorm(cfg.decoder_dim)
        self.patch_dim = cfg.in_channels * cfg.patch_size * cfg.patch_size
        self.pred = nn.Linear(cfg.decoder_dim, self.patch_dim)

    def forward(
        self,
        encoded_visible: torch.Tensor,
        visible_indices: torch.Tensor,
        total_tokens: int,
    ) -> torch.Tensor:
        b, _, _ = encoded_visible.shape
        visible = self.input_proj(encoded_visible)
        full = self.mask_token.expand(b, total_tokens, -1).clone()
        full.scatter_(
            1,
            visible_indices.unsqueeze(-1).expand(-1, -1, visible.shape[-1]),
            visible
        )
        for block in self.decoder:
            full = full + block(full)
        return self.pred(self.norm(full))


class S2ShipNetStage1(nn.Module):
    def __init__(self, cfg: Stage1Config):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg)
        self.sgtam = SGTAM(cfg)
        self.same = SAME(cfg)
        self.reconstruction = ReconstructionHead(cfg)

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        p = self.cfg.patch_size
        b, c, h, w = images.shape
        gh, gw = h // p, w // p
        x = images.reshape(b, c, gh, p, gw, p)
        x = x.permute(0, 2, 4, 3, 5, 1)
        return x.reshape(b, gh * gw, p * p * c)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        tokens, gh, gw = self.patch_embed(images)
        selection = self.sgtam(tokens)
        encoded = self.same(selection["visible"])
        pred_all = self.reconstruction(
            encoded, selection["visible_indices"], tokens.shape[1]
        )
        target_all = self.patchify(images)

        masked = selection["masked_mask"]
        if not masked.any():
            raise RuntimeError("No masked tokens were produced; reduce keep_ratio.")
        loss = F.mse_loss(pred_all[masked], target_all[masked])

        return {
            "loss": loss,
            "predicted_patches": pred_all,
            "target_patches": target_all,
            "saliency_scores": selection["scores"],
            "visible_mask": selection["visible_mask"],
            "salient_mask": selection["salient_mask"],
            "masked_mask": masked,
            "grid_size": torch.tensor([gh, gw], device=images.device),
        }

    def export_config(self) -> Dict:
        return asdict(self.cfg)
