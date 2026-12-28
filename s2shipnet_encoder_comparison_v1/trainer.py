from pathlib import Path
from ultralytics.models.yolo.detect import DetectionTrainer
from s2shipnet_stage2_e1_v1.scripts.common import require, load_encoder_export
from .models import EncoderDetectionModel

class EncoderTrainer(DetectionTrainer):
    variant = None
    def get_model(self, cfg=None, weights=None, verbose=True):
        require(weights is not None, 'Use same original YOLO weights for all variants')
        model = self.set_model_names_for_load(EncoderDetectionModel(cfg, nc=self.data['nc'],
                           ch=self.data.get('channels', 3), verbose=verbose))
        model.load(weights)
        model.install_encoder(load_encoder_export(Path.cwd()), self.variant)
        return model

class CNNTrainer(EncoderTrainer):
    variant = 'cnn'
class ResNet50Trainer(EncoderTrainer):
    variant = 'resnet50'
class SwinTrainer(EncoderTrainer):
    variant = 'swin_t'
class RandomSAMETrainer(EncoderTrainer):
    variant = 'same_random'
class PretrainedSAMETrainer(EncoderTrainer):
    variant = 'same_pretrained'

TRAINERS = {c.variant: c for c in (CNNTrainer, ResNet50Trainer, SwinTrainer, RandomSAMETrainer, PretrainedSAMETrainer)}
