from dataclasses import dataclass, asdict, fields, field
from pathlib import Path
import math
import yaml

@dataclass
class Config:
    train: str = ''
    valid: str = ''
    output: str = 'runs/metric'
    backbone: str = 'iresnet18'
    embedding_size: int = 256
    imgsz: tuple[int, int] = (112, 112)  # H, W
    pretrained: bool = False
    loss: str = 'arcface'
    margin: float | None = None  # degrees for ArcFace, native units otherwise
    scale: float = 64.0
    epochs: int = 30
    batch: int = 64
    m_per_class: int = 4
    lr: float = 0.001
    weight_decay: float = 0.0001
    optimizer: str = 'adamw'
    device: str = '0'
    amp: bool = True
    workers: int = 4
    seed: int = 42
    hflip: float = 0.5
    color_jitter: float = 0.15
    degrees: float = 0.0  # in-plane rotation, +/- degrees
    translate: float = 0.0  # max fraction of each canvas dimension
    scale_range: tuple[float, float] = (1.0, 1.0)  # geometric scale, not ArcFace scale
    affine_p: float = 1.0
    perspective: float = 0.0
    perspective_p: float = 0.35
    blur_p: float = 0.0
    erase_p: float = 0.0
    val_max_images: int = 5000
    val_pairs: int = 100000
    aux_val_max_images: int | None = None
    val_every: int = 1
    require_disjoint_ids: bool = True
    resume: str = ''
    scheduler: str = 'constant'  # constant, cosine, linear, multistep
    warmup_epochs: int = 0
    schedule_epochs: int | None = None  # fixed horizon for planned resume
    min_lr_ratio: float = 0.01
    lr_milestones: tuple[int, ...] = (10, 20)
    lr_gamma: float = 0.1
    grad_clip: float = 0.0
    accumulate: int = 1
    iresnet_init: str = "kaiming"
    partial_fc: bool = False
    sample_rate: float = 0.1


    dataset_layout: str = 'flat'
    auxiliary_heads: dict = field(default_factory=dict)
    attributes: str = ''
    weights: str = ''
    best_metric: str = 'recall@1'

    backbone_lr: float | None = None

    proxy_init_std: float | None = None

    def __post_init__(self):
        std = self.proxy_init_std
        if std is not None:
            if type(std) not in (float, int) or not math.isfinite(std) or std <= 0:
                raise ValueError('proxy_init_std must be a finite positive number or null')
            if self.loss not in ('arcface', 'arcface_triplet', 'cosface'):
                raise ValueError('proxy_init_std requires an angular classification loss')
            self.proxy_init_std = float(std)

        if self.backbone_lr is not None:
            if self.optimizer != 'adamw' or self.partial_fc or not math.isfinite(self.backbone_lr) or self.backbone_lr <= 0:
                raise ValueError('backbone_lr requires a positive value and AdamW without Partial FC')

        from .tasks import validate_heads
        validate_heads(self)
        if self.weights and self.resume: raise ValueError('weights and resume are mutually exclusive')
        self.device = str(self.device)
        self.lr_milestones = tuple(self.lr_milestones)
        if self.iresnet_init not in ('kaiming','insightface'): raise ValueError('Unknown IResNet initialization')
        if self.scheduler not in ('constant','cosine','linear','multistep'): raise ValueError('Unknown scheduler')
        if type(self.accumulate) is not int or self.accumulate < 1 or type(self.warmup_epochs) is not int or self.warmup_epochs < 0: raise ValueError('Invalid accumulation or warmup')
        if self.schedule_epochs is not None and (type(self.schedule_epochs) is not int or self.schedule_epochs < self.epochs): raise ValueError('schedule_epochs must be >= epochs')
        if self.warmup_epochs >= (self.schedule_epochs or self.epochs) and self.warmup_epochs != 0: raise ValueError('Warmup must be shorter than schedule horizon')
        if not 0 <= self.min_lr_ratio <= 1 or not 0 < self.lr_gamma <= 1 or not math.isfinite(self.grad_clip) or self.grad_clip < 0: raise ValueError('Invalid scheduler/clip settings')
        if any(type(x) is not int or x < 1 for x in self.lr_milestones) or tuple(sorted(set(self.lr_milestones))) != self.lr_milestones: raise ValueError('Milestones must be strictly increasing positive epochs')
        if not 0 < self.sample_rate <= 1: raise ValueError('sample_rate must be in (0,1]')
        if self.partial_fc and (self.optimizer != 'sgd' or self.loss == 'triplet'): raise ValueError('Partial FC requires SGD and an angular classification loss')
        self.imgsz = tuple(self.imgsz) if not isinstance(self.imgsz, int) else (self.imgsz, self.imgsz)
        if len(self.imgsz) != 2 or any(not isinstance(x,int) or x < 16 for x in self.imgsz):
            raise ValueError('imgsz must be [height, width], both >=16')
        for name in ('embedding_size','epochs','batch','m_per_class','val_max_images','val_pairs','val_every'):
            if getattr(self,name)<1: raise ValueError(f'{name} must be positive')
        if self.batch<2 or self.val_max_images<4 or self.workers<0: raise ValueError('batch >=2, val_max_images >=4, workers >=0 required')
        if self.loss not in ('arcface','cosface','triplet','arcface_triplet'): raise ValueError('Unknown loss')
        if self.optimizer not in ('adamw','sgd'): raise ValueError('Unknown optimizer')
        if not all(math.isfinite(x) and x>0 for x in (self.lr,self.scale)): raise ValueError('lr and scale must be positive')
        if self.margin is not None and (not math.isfinite(self.margin) or self.margin<=0): raise ValueError('margin must be positive')
        if not 0<=self.hflip<=1 or not 0<=self.color_jitter<=1 or self.weight_decay<0: raise ValueError('Invalid augmentation or weight_decay')
        for name in ('affine_p','perspective','perspective_p','blur_p','erase_p','translate'):
            value = getattr(self,name)
            if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be in [0,1]')
        if not isinstance(self.degrees,(int,float)) or not math.isfinite(self.degrees) or not 0 <= self.degrees <= 180:
            raise ValueError('degrees must be in [0,180]')
        if not isinstance(self.scale_range,(list,tuple)) or len(self.scale_range)!=2 or not all(isinstance(x,(int,float)) and math.isfinite(x) and x>0 for x in self.scale_range) or self.scale_range[0]>self.scale_range[1]:
            raise ValueError('scale_range must be [positive min, positive max] in ascending order')
        
        if self.aux_val_max_images is not None:
            if type(self.aux_val_max_images) is not int or self.aux_val_max_images < 0:
                raise ValueError('aux_val_max_images must be >= 0')
        
        self.scale_range=tuple(self.scale_range)
        if self.margin is not None and self.loss in ('arcface','arcface_triplet') and self.margin>=90: raise ValueError('ArcFace margin is in degrees and must be <90')
        if self.margin is not None and self.loss=='cosface' and self.margin>=1: raise ValueError('CosFace margin must be <1')

    @classmethod
    def load(cls,path=None,**overrides):
        values = yaml.safe_load(Path(path).read_text()) if path else {}
        values = values or {}
        if not isinstance(values,dict): raise ValueError('Config must be a YAML mapping')
        values.update(overrides)
        unknown=set(values)-{f.name for f in fields(cls)}
        if unknown: raise ValueError(f'Unknown config keys: {sorted(unknown)}')
        return cls(**values)

    @classmethod
    def from_checkpoint(cls, values):
        values = dict(values)
        for old, new in [('data','train'),('val_data','valid')]:
            if old in values:
                if new in values: raise ValueError(f'Ambiguous checkpoint keys: {old}, {new}')
                values[new] = values.pop(old)
        return cls(**values)

    def to_dict(self):
        d=asdict(self); d['imgsz']=list(self.imgsz); d['lr_milestones']=list(self.lr_milestones); d['scale_range']=list(self.scale_range); return d
