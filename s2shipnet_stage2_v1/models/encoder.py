"""Transfer the Stage 1 V2 encoder without importing the reconstruction head."""
import torch
from torch import nn

from s2shipnet_stage1_architecture_v2.models.s2shipnet_stage1 import (
    Stage1Config, SAME, SGTAM, patchify, gather_tokens,
)


class TransferredSAME(nn.Module):
    """Exact Stage 1 patch embed, positional parameter and real SAME weights.

    Dense inference is a downstream implementation choice. All raster-ordered
    tokens are supplied to the SAME layers; no masked decoder is retained.
    """
    def __init__(self, cfg):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.grid_size = cfg.image_size // cfg.patch_size
        self.patch_embed = nn.Linear(cfg.patch_size ** 2, cfg.embed_dim)
        self.position = nn.Parameter(torch.zeros(
            1, self.grid_size ** 2, cfg.embed_dim))
        self.same = SAME(cfg)
        self.sgtam = SGTAM(cfg)  # parameter-free; used for transfer parity only

    @classmethod
    def from_export(cls, export):
        if export.get("kind") != "full" or export.get("epoch") != 300:
            raise ValueError("Expected a complete 300-epoch encoder export.")
        model = cls(Stage1Config(**export["config"]))
        state = export["encoder"]
        if any(not torch.isfinite(t).all().item() for t in state.values()):
            raise RuntimeError("Nonfinite exported weights.")
        model.load_state_dict(state, strict=True)
        current = model.state_dict()
        if set(current) != set(state) or any(
            not torch.equal(current[k], state[k]) for k in current
        ):
            raise RuntimeError("Transferred weights are not identical.")
        return model

    def _patches(self, image):
        if image.ndim != 4 or tuple(image.shape[1:]) != (
            1, self.cfg.image_size, self.cfg.image_size
        ):
            raise ValueError("Expected normalized B x 1 x 1024 x 1024 SAR input.")
        return patchify(image, self.cfg.patch_size)

    def masked_reference(self, image):
        """Reproduce the exact Stage 1 encoding path for numerical comparison."""
        raw = self._patches(image)
        selection = self.sgtam(raw)
        idx = selection["visible_indices"]
        tokens = self.patch_embed(gather_tokens(raw, idx))
        pos = gather_tokens(self.position.expand(image.shape[0], -1, -1), idx)
        return self.same(tokens + pos), selection

    def forward(self, image):
        """Dense spatial feature map B x 192 x 64 x 64 at 1024px input."""
        raw = self._patches(image)
        encoded = self.same(self.patch_embed(raw) + self.position)
        b = image.shape[0]
        return encoded.reshape(b, self.grid_size, self.grid_size,
                               self.cfg.embed_dim).permute(0, 3, 1, 2).contiguous()
