"""Same verified E1 YOLO detector/fusions, interchangeable dense encoders."""
import inspect
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import BaseModel
from s2shipnet_stage2_e1_v1.models.e1 import E1DetectionModel
from s2shipnet_stage2_v1.models.encoder import TransferredSAME
from s2shipnet_stage1_architecture_v2.models.s2shipnet_stage1 import Stage1Config

VARIANTS = ('cnn', 'resnet50', 'swin_t', 'same_random', 'same_pretrained')
CORE = VARIANTS[:4]

class CNNEncoder(nn.Module):
    """Conventional trainable spatial CNN; stride-16 output."""
    def __init__(self):
        super().__init__()
        layers = []
        c = 1
        for width in (32, 64, 128, 192):
            layers.extend([nn.Conv2d(c, width, 3, 2, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
                           nn.Conv2d(width, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU()])
            c = width
        self.features = nn.Sequential(*layers)
    def forward(self, x):
        return self.features(x)

class ResNet50Encoder(nn.Module):
    """Full torchvision ResNet50 feature extractor, no classifier."""
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet50
        m = resnet50(weights=None)
        self.features = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        self.projection = nn.Conv2d(2048, 192, 1)
    def forward(self, x):
        z = self.projection(self.features(x.repeat(1, 3, 1, 1)))
        return F.interpolate(z, size=(64, 64), mode='bilinear', align_corners=False)

class SwinEncoder(nn.Module):
    """Full torchvision Swin-T feature hierarchy, no classifier."""
    def __init__(self):
        super().__init__()
        from torchvision.models import swin_t
        m = swin_t(weights=None)
        self.features = m.features
        self.norm = m.norm
        self.projection = nn.Conv2d(768, 192, 1)
    def forward(self, x):
        z = self.norm(self.features(x.repeat(1, 3, 1, 1))).permute(0, 3, 1, 2).contiguous()
        return F.interpolate(self.projection(z), size=(64, 64), mode='bilinear', align_corners=False)

class EncoderDetectionModel(E1DetectionModel):
    """Uses E1's registered fusions and FP32 encoder preservation."""
    def install_encoder(self, export, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        # Install exactly the verified architecture/adapters before swapping the branch.
        # All variants receive the same detector initialization and adapter initialization.
        self.install_same(export)
        self.encoder_variant = variant
        if variant == 'same_pretrained':
            return
        if variant == 'same_random':
            replacement = TransferredSAME(Stage1Config(**export['config']))
            nn.init.trunc_normal_(replacement.position, std=0.02)
        else:
            replacement = {'cnn': CNNEncoder, 'resnet50': ResNet50Encoder, 'swin_t': SwinEncoder}[variant]()
        p = next(self.model.parameters())
        self.same_encoder = replacement.to(device=p.device, dtype=torch.float32)

    def _predict_once(self, x, *args, **kwargs):
        if (getattr(self, 'same_encoder', None) is None or
                not getattr(self, 'same_branch_enabled', True) or
                getattr(self, 'encoder_variant', '').startswith('same_')):
            return super()._predict_once(x, *args, **kwargs)
        if x.ndim != 4 or x.shape[1] not in (1, 3) or x.device.type != 'cuda':
            raise RuntimeError('Expected CUDA BCHW SAR input')
        # Same image preprocessing as E1. Conventional branches permit AMP;
        # real Mamba uses the existing verified FP32 path.
        xf = x.float()
        gray = xf[:, :1] if x.shape[1] == 1 else xf[:,0:1]*.299 + xf[:,1:2]*.587 + xf[:,2:3]*.114
        if gray.shape[-2:] != (1024, 1024):
            gray = F.interpolate(gray, size=(1024, 1024), mode='bilinear', align_corners=False, antialias=True)
        with torch.autocast(device_type='cuda', dtype=torch.float16,
                            enabled=(torch.is_autocast_enabled() or x.dtype == torch.float16)):
            dense = self.same_encoder(gray.contiguous())
        if tuple(dense.shape[1:]) != (192, 64, 64):
            raise RuntimeError(f'Unexpected encoder output: {dense.shape}')
        bound = inspect.signature(BaseModel._predict_once).bind(self, x, *args, **kwargs)
        previous = bound.arguments.get('run_layer')
        def execute(layer, inputs):
            result = previous(layer, inputs) if previous is not None else layer(inputs)
            key = str(layer.i)
            return self.same_fusions[key](result, dense) if key in self.same_fusions else result
        bound.arguments['run_layer'] = execute
        return BaseModel._predict_once(*bound.args, **bound.kwargs)
