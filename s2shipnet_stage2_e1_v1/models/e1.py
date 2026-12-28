"""E1: retain YOLOv12n, fuse the verified dense SAME features at its three neck outputs.

No changes to Ultralytics source, Stage 1, or the transferred encoder package.
"""
from copy import deepcopy
import inspect
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import BaseModel, DetectionModel
from s2shipnet_stage2_v1.models.encoder import TransferredSAME


class ResidualSAMEFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Conv2d(192, channels, 1, bias=False)
        self.norm = nn.GroupNorm(1, channels)
        self.gate = nn.Parameter(torch.tensor(0.02))

    def forward(self, target, dense):
        # Project at stride 16, then align to the actual feature-map resolution.
        z = self.norm(self.project(dense.to(dtype=self.project.weight.dtype)))
        if z.shape[-2:] != target.shape[-2:]:
            z = F.interpolate(z, size=target.shape[-2:], mode="bilinear",
                              align_corners=False)
        return target + (self.gate.tanh().to(target.dtype) * z.to(target.dtype))


class E1DetectionModel(DetectionModel):
    """Same detector, plus one trainable transferred encoder and residual adapters."""

    def install_same(self, export):
        if getattr(self, "same_encoder", None) is not None:
            raise RuntimeError("SAME is already installed")
        head = self.model[-1]
        ids = tuple(head.f)
        strides = tuple(int(s) for s in self.stride.detach().cpu().tolist())
        if len(ids) != 3 or len(set(ids)) != 3 or strides != (8, 16, 32):
            raise RuntimeError(f"Expected 3-scale YOLOv12n head; got {ids}, {strides}")
        if any(not isinstance(i, int) or i < 0 or i >= len(self.model)-1 for i in ids):
            raise RuntimeError(f"Invalid neck feature layer indices: {ids}")
        if "run_layer" not in inspect.signature(BaseModel._predict_once).parameters:
            raise RuntimeError("Installed Ultralytics no longer exposes run_layer")

        # Discover actual channel widths from the installed model, no hard-coded indices.
        shape = []
        def capture(_, inputs):
            features = inputs[0]
            if not isinstance(features, (list, tuple)) or len(features) != 3:
                raise RuntimeError("Unexpected detection head feature input")
            shape[:] = [tuple(v.shape) for v in features]

        hook = head.register_forward_pre_hook(capture)
        previous = self.training
        self.eval()
        try:
            p = next(self.model.parameters())
            with torch.no_grad():
                BaseModel._predict_once(self, torch.zeros((1, 3, 256, 256),
                                             device=p.device, dtype=p.dtype))
        finally:
            hook.remove()
            self.train(previous)
        if len(shape) != 3 or tuple(q[-1] for q in shape) != (32,16,8):
            raise RuntimeError(f"Unexpected feature shapes: {shape}")

        self.same_encoder = TransferredSAME.from_export(export)
        self.same_fusions = nn.ModuleDict({
            str(i): ResidualSAMEFusion(sh[1])
            for i, sh in zip(ids, shape)
        })
        self.same_layer_indices = ids
        self.same_layer_channels = tuple(sh[1] for sh in shape)
        self.same_branch_enabled = True
        # Branch installation occurs before trainer .to(device).
        self.same_encoder.to(device=p.device, dtype=torch.float32)
        self.same_fusions.to(device=p.device, dtype=p.dtype)

    def _apply(self, fn):
        # Keep the Mamba encoder FP32, including through validation/EMA .half().
        # Do not cast to FP16 and then back: that would destroy exact weights.
        encoder = self._modules.get("same_encoder")
        if encoder is None:
            return super()._apply(fn)
        current = next(encoder.parameters())
        probe = fn(torch.empty(0, device=current.device, dtype=torch.float32))
        self._modules["same_encoder"] = None
        try:
            result = super()._apply(fn)
        finally:
            self._modules["same_encoder"] = encoder
        encoder.to(device=probe.device, dtype=torch.float32)
        return result

    def _predict_once(self, x, *args, **kwargs):
        if (getattr(self, "same_encoder", None) is None or
                not getattr(self, "same_branch_enabled", True)):
            return super()._predict_once(x, *args, **kwargs)
        if x.ndim != 4 or x.shape[1] not in (1,3):
            raise ValueError(f"Expected BCHW image input, received {tuple(x.shape)}")
        if x.device.type != "cuda":
            raise RuntimeError("E1 SAME branch requires CUDA (no CPU substitute)")
        # YOLO inputs are already normalized in [0,1]. For rectangular val batches,
        # align normalized coordinates by resize to the encoder's fixed grid.
        with torch.autocast(device_type="cuda", enabled=False):
            xf = x.float()
            gray = (xf[:,0:1]*0.299 + xf[:,1:2]*0.587 + xf[:,2:3]*0.114
                    if xf.shape[1] == 3 else xf)
            if gray.shape[-2:] != (1024,1024):
                gray = F.interpolate(gray, size=(1024,1024), mode="bilinear",
                                     align_corners=False, antialias=True)
            dense = self.same_encoder(gray.contiguous())
        if tuple(dense.shape[1:]) != (192,64,64):
            raise RuntimeError(f"Unexpected SAME shape: {tuple(dense.shape)}")
        # Bind to the exact installed base signature, preserving optional arguments.
        bound = inspect.signature(BaseModel._predict_once).bind(self, x, *args, **kwargs)
        original_executor = bound.arguments.get("run_layer")
        fusions = self.same_fusions

        def execute(layer, inputs):
            result = (original_executor(layer, inputs) if original_executor is not None
                      else layer(inputs))
            key = str(layer.i)
            if key in fusions:
                if not isinstance(result, torch.Tensor) or result.ndim != 4:
                    raise RuntimeError(f"Non-spatial output at neck layer {key}")
                result = fusions[key](result, dense)
            return result

        bound.arguments["run_layer"] = execute
        return BaseModel._predict_once(*bound.args, **bound.kwargs)
