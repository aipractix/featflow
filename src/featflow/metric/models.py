import torch
from torch import nn
from torch.nn import functional as F
from .iresnet import IResNet, ORIGINAL_DEPTHS

class IRBlock(nn.Module):
    """Independent preactivation residual block; not checkpoint-compatible with InsightFace."""
    def __init__(self, inp, out, stride):
        super().__init__()
        self.body=nn.Sequential(nn.BatchNorm2d(inp),nn.Conv2d(inp,out,3,1,1,bias=False),nn.BatchNorm2d(out),nn.PReLU(out),nn.Conv2d(out,out,3,stride,1,bias=False),nn.BatchNorm2d(out))
        self.skip=nn.Identity() if inp==out and stride==1 else nn.Sequential(nn.Conv2d(inp,out,1,stride,bias=False),nn.BatchNorm2d(out))
    def forward(self,x): return self.body(x)+self.skip(x)

class IR18(nn.Module):
    num_features=512
    def __init__(self):
        super().__init__()
        layers=[nn.Conv2d(3,64,3,1,1,bias=False),nn.BatchNorm2d(64),nn.PReLU(64)]
        inp=64
        for out in (64,128,256,512):
            layers.extend([IRBlock(inp,out,2),IRBlock(out,out,1)]); inp=out
        layers.extend([nn.BatchNorm2d(512),nn.AdaptiveAvgPool2d(1),nn.Flatten()])
        self.net=nn.Sequential(*layers)
    def forward_features(self,x): return self.net[:-2](x)
    def forward(self,x): return self.net(x)

class Tiny(nn.Module):
    num_features=32
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,16,3,2,1),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
    def forward_features(self,x): return self.net[:-2](x)
    def forward(self,x): return self.net(x)

_REGISTRY={'iresnet18':IR18,'tiny':Tiny}

def register_backbone(name,factory):
    if not name or name in _REGISTRY: raise ValueError(f'Backbone already registered or invalid: {name}')
    _REGISTRY[name]=factory

def build_backbone(name,pretrained=False):
    if name == 'finetune_dinov3_vits16_cls':
        from .dinov3 import TrainableDinoCLS
        return TrainableDinoCLS(pretrained), TrainableDinoCLS.num_features
    if name == 'frozen_dinov3_vits16_cls':
        from .dinov3 import FrozenDinoCLS
        return FrozenDinoCLS(pretrained), FrozenDinoCLS.num_features
    if name in _REGISTRY:
        if pretrained: raise ValueError(f'{name} has no bundled pretrained weights')
        m=_REGISTRY[name](); return m,m.num_features
    if name in ('resnet18','resnet50','mobilenet_v3_small','mobilenet_v3_large'):
        from torchvision import models
        factory=getattr(models,name)
        m=factory(weights='DEFAULT' if pretrained else None)
        if name.startswith('resnet'):
            d=m.fc.in_features; m.fc=nn.Identity()
        else:
            d=m.classifier[0].in_features; m.classifier=nn.Identity()
        return m,d
    if name.startswith('timm:'):
        try: import timm
        except ImportError as e: raise ImportError('Install featflow[train,timm]') from e
        m=timm.create_model(name[5:],pretrained=pretrained,num_classes=0)
        return m,m.num_features
    raise ValueError(f'Unknown backbone {name!r}; use timm:<model> for timm')

class EmbeddingModel(nn.Module):
    def __init__(self,cfg,load_pretrained=True):
        super().__init__()
        if cfg.backbone in ('frozen_dinov3_vits16_cls', 'finetune_dinov3_vits16_cls'):
            if not cfg.pretrained or cfg.weights:
                raise ValueError('DINOv3 requires pretrained=true. Use FEATFLOW_DINO_WEIGHTS or --resume.')
            if any(n % 16 for n in cfg.imgsz):
                raise ValueError('DINOv3 input dimensions must be multiples of 16')
        if cfg.backbone in ORIGINAL_DEPTHS:
            if cfg.pretrained and load_pretrained: raise ValueError('Original IResNet does not bundle pretrained weights')
            self.backbone=IResNet(ORIGINAL_DEPTHS[cfg.backbone],cfg.embedding_size,cfg.imgsz,init=cfg.iresnet_init)
            self.head=nn.Identity()
        else:
            self.backbone,d=build_backbone(cfg.backbone,cfg.pretrained and load_pretrained)
            self.head=nn.Sequential(nn.Linear(d,cfg.embedding_size,bias=False),nn.BatchNorm1d(cfg.embedding_size))
        from .tasks import AuxiliaryHead
        self.auxiliary_heads=nn.ModuleDict()
        if cfg.auxiliary_heads:
            if cfg.backbone in ORIGINAL_DEPTHS: channels=512
            elif cfg.backbone.startswith('mobilenet_v3'): channels=self.backbone.classifier[0].in_features if not isinstance(self.backbone.classifier,nn.Identity) else d
            else: channels=d
            for name, spec in cfg.auxiliary_heads.items():
                self.auxiliary_heads[name]=AuxiliaryHead(channels,spec)
        self.backbone_name=cfg.backbone

    def forward(self,x):
        x=self.backbone(x)
        return F.normalize(self.head(x).float(),p=2,dim=1,eps=1e-12)

    def forward_tasks(self,x):
        if not self.auxiliary_heads: return {'embedding':self(x)}
        b=self.backbone; name=self.backbone_name
        if name in ORIGINAL_DEPTHS:
            f=b.forward_features(x); z=b.forward_embedding(f)
            shared=f.mean(dim=(2,3))
        elif name.startswith('resnet'):
            f=b.layer4(b.layer3(b.layer2(b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(x))))))))
            shared=b.avgpool(f).flatten(1); z=self.head(shared)
        elif name.startswith('mobilenet_v3'):
            f=b.features(x); shared=b.avgpool(f).flatten(1); z=self.head(shared)
        elif name.startswith('timm:'):
            f=b.forward_features(x); shared=b.forward_head(f,pre_logits=True); z=self.head(shared)
        else:
            # Native pooled backbones and registered vector backbones.
            shared=b(x); z=self.head(shared)
        out={'embedding':F.normalize(z.float(),p=2,dim=1,eps=1e-12)}
        out.update({k:h(shared) for k,h in self.auxiliary_heads.items()})
        return out
