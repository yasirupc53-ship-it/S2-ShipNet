"""Use E1's exact model-building order, then add the SSA blocks."""
from pathlib import Path
import torch
from s2shipnet_stage2_e1_v1.scripts.trainer import E1Trainer
from s2shipnet_stage2_e1_v1.scripts.common import load_encoder_export, require
from s2shipnet_stage2_e1_v1.scripts.run_e1 import assert_encoder_exact
from ..models.e2 import E2DetectionModel


class E2Trainer(E1Trainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        require(weights is not None, "E2 must start from the original E0/E1 YOLO weights")
        model = self.set_model_names_for_load(E2DetectionModel(
            cfg, nc=self.data["nc"], ch=self.data.get("channels", 3), verbose=verbose
        ))
        model.load(weights)
        require(type(model) is E2DetectionModel, "Custom E2 architecture was not created")
        source, target = weights.state_dict(), model.state_dict()
        matched = [k for k in source if k in target and source[k].shape == target[k].shape]
        require(matched and all(torch.equal(source[k].detach().cpu(), target[k].detach().cpu())
                                for k in matched), "Matching YOLO tensors were not exactly transferred")
        export = load_encoder_export(Path.cwd())
        model.install_same(export)
        assert_encoder_exact(model, export)
        model.install_ssa(initial_mix=0.02)
        model.e2_matched_yolo_tensors = len(matched)
        return model
