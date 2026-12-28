"""E2: E1 + Ship-Aware Scattering Attention at the three detection scales."""
import inspect
import math
import torch
from torch import nn
from ultralytics.nn.tasks import BaseModel
from s2shipnet_stage2_e1_v1.models.e1 import E1DetectionModel


class ConvBNAct(nn.Sequential):
    def __init__(self, channels, k, dilation=1):
        layers = []
        if k > 1:
            layers.append(nn.Conv2d(channels, channels, k, padding=dilation * (k // 2),
                                    dilation=dilation, groups=channels, bias=False))
        layers.extend([nn.Conv2d(channels, channels, 1, bias=False),
                       nn.BatchNorm2d(channels), nn.SiLU()])
        super().__init__(*layers)


class ShipAwareScatteringAttention(nn.Module):
    """Additive scattering branches, dilated context, spatial sigmoid gate."""
    def __init__(self, channels):
        super().__init__()
        self.scattering = nn.ModuleList([ConvBNAct(channels, k) for k in (1, 3, 5)])
        self.context = ConvBNAct(channels, 3, dilation=2)
        self.saliency = nn.Conv2d(channels, 1, 1, bias=True)

    def forward(self, x):
        a, b, c = (branch(x) for branch in self.scattering)
        fs = a + b + c
        fc = self.context(fs)
        attention = self.saliency(fc).sigmoid()
        return attention * fc


class ResidualSSA(nn.Module):
    """Learnable, bounded residual mixing; starts near the E1 identity path."""
    def __init__(self, channels, initial_mix=0.02):
        super().__init__()
        if not 0 < initial_mix < 1:
            raise ValueError("initial_mix must be in (0, 1)")
        self.ssa = ShipAwareScatteringAttention(channels)
        self.mix_logit = nn.Parameter(torch.tensor(math.log(initial_mix / (1-initial_mix)),
                                                  dtype=torch.float32))

    def forward(self, x):
        y = self.ssa(x)
        mix = self.mix_logit.sigmoid().to(dtype=x.dtype)
        return x + mix * (y.to(dtype=x.dtype) - x)


class E2DetectionModel(E1DetectionModel):
    """Retain all E1 weights and execution; process post-SAME P3/P4/P5 inputs."""
    def install_ssa(self, initial_mix=0.02):
        if getattr(self, "ssa_blocks", None) is not None:
            raise RuntimeError("SSA is already installed")
        if getattr(self, "same_encoder", None) is None:
            raise RuntimeError("Install SAME first")
        ids = tuple(self.same_layer_indices)
        channels = tuple(self.same_layer_channels)
        strides = tuple(int(s) for s in self.stride.detach().cpu().tolist())
        if (ids != tuple(self.model[-1].f) or len(channels) != 3 or
                strides != (8, 16, 32)):
            raise RuntimeError(f"Unexpected detection inputs: {ids}, {channels}, {strides}")
        p = next(self.model.parameters())
        self.ssa_blocks = nn.ModuleList([ResidualSSA(c, initial_mix) for c in channels])
        self.ssa_blocks.to(device=p.device, dtype=p.dtype)
        self.ssa_enabled = True

    def _predict_once(self, x, *args, **kwargs):
        if (getattr(self, "ssa_blocks", None) is None or
                not getattr(self, "ssa_enabled", True)):
            return super()._predict_once(x, *args, **kwargs)
        head = self.model[-1]
        bound = inspect.signature(BaseModel._predict_once).bind(self, x, *args, **kwargs)
        previous_executor = bound.arguments.get("run_layer")

        def execute(layer, inputs):
            if layer is head:
                if not isinstance(inputs, (tuple, list)) or len(inputs) != 3:
                    raise RuntimeError("SSA expected three post-SAME detection features")
                for v, c in zip(inputs, self.same_layer_channels):
                    if v.ndim != 4 or v.shape[1] != c:
                        raise RuntimeError(f"Unexpected SSA feature shape: {tuple(v.shape)}")
                inputs = [block(v) for block, v in zip(self.ssa_blocks, inputs)]
            return previous_executor(layer, inputs) if previous_executor is not None else layer(inputs)

        bound.arguments["run_layer"] = execute
        return E1DetectionModel._predict_once(*bound.args, **bound.kwargs)
