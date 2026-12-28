"""Framework-native trainer using the custom E1 model class."""
from pathlib import Path
from ultralytics.models.yolo.detect import DetectionTrainer
from ..models.e1 import E1DetectionModel
from .common import load_encoder_export, require


class E1Trainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        require(weights is not None,"E1 pilot must use the same original YOLO weights as E0")
        model = self.set_model_names_for_load(E1DetectionModel(
            cfg, nc=self.data["nc"], ch=self.data.get("channels",3), verbose=verbose
        ))
        model.load(weights)
        require(isinstance(model,E1DetectionModel),"Custom trainer fell back to base YOLO")
        model.install_same(load_encoder_export(Path.cwd()))
        return model
