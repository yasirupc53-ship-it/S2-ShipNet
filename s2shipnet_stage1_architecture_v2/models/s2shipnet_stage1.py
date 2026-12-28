"""S²-ShipNet Stage 1: intensity-guided token selection and Mamba reconstruction.

V2 is a separate, documented implementation; it does not alter V1.
"""
from dataclasses import dataclass, asdict
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Stage1Config:
    image_size: int = 1024
    patch_size: int = 16
    in_channels: int = 1
    embed_dim: int = 192
    mamba_layers: int = 4
    mamba_state_dim: int = 16
    mamba_conv_width: int = 4
    mamba_expand: int = 2
    keep_ratio: float = 0.50
    decoder_dim: int = 192
    decoder_depth: int = 2
    decoder_heads: int = 6
    saliency_peak_fraction: float = 0.10

    def validate(self):
        if self.in_channels != 1:
            raise ValueError("Stage 1 expects single-channel SAR intensity.")
        dims = (self.image_size, self.patch_size, self.embed_dim, self.mamba_layers,
                self.mamba_state_dim, self.mamba_conv_width, self.mamba_expand,
                self.decoder_dim, self.decoder_depth, self.decoder_heads)
        if min(dims) <= 0 or self.image_size % self.patch_size:
            raise ValueError("Invalid dimensions or patch grid.")
        if (self.image_size // self.patch_size) ** 2 < 2:
            raise ValueError("Need at least two patches.")
        if not 0 < self.keep_ratio < 1 or not 0 < self.saliency_peak_fraction <= 1:
            raise ValueError("Invalid keep ratio or saliency peak fraction.")
        if self.decoder_dim % self.decoder_heads:
            raise ValueError("Decoder dimensions must divide evenly into heads.")


def gather_tokens(x, indices):
    return x.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def patchify(images, patch_size):
    b, c, h, w = images.shape
    p = patch_size
    if h % p or w % p:
        raise ValueError("Image dimensions must be divisible by patch size.")
    return (images.reshape(b, c, h // p, p, w // p, p)
            .permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p))


def unpatchify(patches, patch_size, grid_h, grid_w, channels=1):
    b, n, d = patches.shape
    p = patch_size
    if n != grid_h * grid_w or d != channels * p * p:
        raise ValueError("Incompatible patch array.")
    return (patches.reshape(b, grid_h, grid_w, channels, p, p)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(b, channels, grid_h * p, grid_w * p))


class SGTAM(nn.Module):
    """Deterministic high-intensity scattering proxy, then exact Top-k selection.

    Score = 0.5 * patch mean + 0.5 * mean of brightest 10% of pixels.
    Fixed physical-intuition proxy, not a learned scorer or calibrated sigma0.
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, raw_patches):
        b, n, d = raw_patches.shape
        k = max(1, min(n - 1, int(round(n * self.cfg.keep_ratio))))
        m = max(1, math.ceil(d * self.cfg.saliency_peak_fraction))
        x = raw_patches.detach().float()
        scores = 0.5 * x.mean(-1) + 0.5 * x.topk(m, dim=-1).values.mean(-1)
        # Stable descending sort breaks equal-score ties by original raster index.
        rank = torch.argsort(scores, dim=1, descending=True, stable=True)
        visible = rank[:, :k].sort(dim=1).values
        masked = rank[:, k:].sort(dim=1).values
        visible_mask = torch.zeros((b, n), dtype=torch.bool, device=x.device)
        visible_mask.scatter_(1, visible, True)
        return {"scores": scores, "visible_indices": visible, "masked_indices": masked,
                "visible_mask": visible_mask, "masked_mask": ~visible_mask}


class SAME(nn.Module):
    """Real Mamba selective state-space encoder, with residual pre-normalization."""
    def __init__(self, cfg):
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except Exception as exc:
            raise ImportError("Real mamba-ssm is required; no fallback is provided.") from exc
        self.layers = nn.ModuleList([
            nn.ModuleDict({"norm": nn.LayerNorm(cfg.embed_dim),
                           "mamba": Mamba(d_model=cfg.embed_dim,
                                          d_state=cfg.mamba_state_dim,
                                          d_conv=cfg.mamba_conv_width,
                                          expand=cfg.mamba_expand)})
            for _ in range(cfg.mamba_layers)
        ])
        self.projection = nn.Sequential(nn.LayerNorm(cfg.embed_dim),
                                        nn.Linear(cfg.embed_dim, cfg.embed_dim))

    def forward(self, visible_tokens):
        x = visible_tokens
        for layer in self.layers:
            x = x + layer["mamba"](layer["norm"](x))
        return self.projection(x)


class ContextDecoderBlock(nn.Module):
    """Masked position queries attend ONLY to visible Mamba features."""
    def __init__(self, dim, heads):
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 4),
                                 nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, q, context):
        kv = self.kv_norm(context)
        q = q + self.attn(self.q_norm(q), kv, kv, need_weights=False)[0]
        return q + self.mlp(q)


class ReconstructionHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        n = (cfg.image_size // cfg.patch_size) ** 2
        self.context_proj = nn.Linear(cfg.embed_dim, cfg.decoder_dim)
        self.position = nn.Parameter(torch.empty(1, n, cfg.decoder_dim))
        self.mask_token = nn.Parameter(torch.empty(1, 1, cfg.decoder_dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.blocks = nn.ModuleList([ContextDecoderBlock(cfg.decoder_dim, cfg.decoder_heads)
                                     for _ in range(cfg.decoder_depth)])
        self.pred = nn.Sequential(nn.LayerNorm(cfg.decoder_dim),
                                  nn.Linear(cfg.decoder_dim, cfg.patch_size ** 2))

    def forward(self, encoded, visible_indices, masked_indices):
        pos = self.position.expand(encoded.shape[0], -1, -1)
        context = self.context_proj(encoded) + gather_tokens(pos, visible_indices)
        q = self.mask_token.expand(encoded.shape[0], masked_indices.shape[1], -1)
        q = q + gather_tokens(pos, masked_indices)
        for block in self.blocks:
            q = block(q, context)
        return self.pred(q)


class S2ShipNetStage1(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        n = (cfg.image_size // cfg.patch_size) ** 2
        self.patch_embed = nn.Linear(cfg.patch_size ** 2, cfg.embed_dim)
        self.position = nn.Parameter(torch.empty(1, n, cfg.embed_dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.sgtam = SGTAM(cfg)
        self.same = SAME(cfg)
        self.reconstruction = ReconstructionHead(cfg)

    def _check(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (
                1, self.cfg.image_size, self.cfg.image_size):
            raise ValueError(f"Expected B x 1 x {self.cfg.image_size} x {self.cfg.image_size}")

    def encode(self, images):
        """Top-k visible contextual features and raster indices for later research."""
        self._check(images)
        raw = patchify(images, self.cfg.patch_size)
        sel = self.sgtam(raw)
        ids = sel["visible_indices"]
        # Only visible raw patches enter the trainable encoder.
        tokens = self.patch_embed(gather_tokens(raw, ids))
        tokens = tokens + gather_tokens(self.position.expand(raw.shape[0], -1, -1), ids)
        return self.same(tokens), sel

    def forward(self, images):
        encoded, sel = self.encode(images)
        raw = patchify(images, self.cfg.patch_size)
        target = gather_tokens(raw, sel["masked_indices"])
        pred = self.reconstruction(encoded, sel["visible_indices"], sel["masked_indices"])
        # Mean squared intensity error, exclusively on masked patches.
        loss = F.mse_loss(pred.float(), target.float())
        return dict(sel, loss=loss, predicted_masked_patches=pred,
                    target_masked_patches=target, encoded=encoded)

    def export_config(self):
        return asdict(self.cfg)
