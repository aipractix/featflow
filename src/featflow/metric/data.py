from pathlib import Path
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.datasets import ImageFolder
import numpy as np
from collections import defaultdict

class Letterbox:
    def __init__(self, size, fill=127): self.size=tuple(size); self.fill=fill
    def __call__(self, image):
        h,w=self.size
        image=ImageOps.contain(image,(w,h),Image.Resampling.BILINEAR)
        canvas=Image.new('RGB',(w,h),(self.fill,)*3)
        canvas.paste(image,((w-image.width)//2,(h-image.height)//2))
        return canvas

def load_rgb(path):
    with Image.open(path) as im: return ImageOps.exif_transpose(im).convert('RGB')

def transform(cfg, train=False):
    ops=[]
    if train:
        if cfg.hflip: ops.append(transforms.RandomHorizontalFlip(cfg.hflip))
        if cfg.color_jitter: ops.append(transforms.ColorJitter(brightness=cfg.color_jitter,contrast=cfg.color_jitter,saturation=cfg.color_jitter))
    ops.append(Letterbox(cfg.imgsz))
    if train:
        fill = (127, 127, 127)
        if cfg.affine_p and (cfg.degrees or cfg.translate or cfg.scale_range != (1.0,1.0)):
            affine = transforms.RandomAffine(
                degrees=cfg.degrees,
                translate=(cfg.translate,cfg.translate) if cfg.translate else None,
                scale=cfg.scale_range,
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=fill,
            )
            ops.append(transforms.RandomApply([affine],p=cfg.affine_p))
        if cfg.perspective and cfg.perspective_p:
            ops.append(transforms.RandomPerspective(
                distortion_scale=cfg.perspective,p=cfg.perspective_p,
                interpolation=transforms.InterpolationMode.BILINEAR,fill=fill,
            ))
        if cfg.blur_p:
            ops.append(transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=3,sigma=(0.1,1.2))
            ],p=cfg.blur_p))
    ops.append(transforms.ToTensor())
    if train and cfg.erase_p:
        # Small occlusions only; disabled by default to preserve hardware details.
        ops.append(transforms.RandomErasing(p=cfg.erase_p,scale=(0.01,0.06),ratio=(0.5,2.0),value=127/255))
    # ImageNet convention for timm/torchvision, symmetric for native IResNet-style model.
    if cfg.backbone.startswith('iresnet') or cfg.backbone=='tiny':
        ops.append(transforms.Normalize([.5]*3,[.5]*3))
    else: ops.append(transforms.Normalize([.485,.456,.406],[.229,.224,.225]))
    return transforms.Compose(ops)

def validation_indices(targets,limit,seed,group_labels=None):
    """Bound validation size, retaining >=2 examples per selected identity."""
    groups=defaultdict(list)
    for i,y in enumerate(targets): groups[int(y)].append(i)
    rng=np.random.default_rng(seed)
    eligible=[v for v in groups.values() if len(v)>=2]
    if len(eligible)<2: raise ValueError('Validation needs >=2 IDs with >=2 images each')
    if len(targets)<=limit: return list(range(len(targets)))
    rng.shuffle(eligible)
    if group_labels is not None:
        # Reserve an eligible identity per group before uniformly selecting remaining IDs.
        # The validation cap must be large enough to cover the groups.
        by_group={}
        for v in eligible: by_group.setdefault(group_labels[v[0]],v)
        if len(by_group)>limit//2: raise ValueError('val_max_images too small to cover all eligible groups')
        first=list(by_group.values()); reserved={v[0] for v in first}
        eligible=first+[v for v in eligible if v[0] not in reserved]
    eligible=eligible[:limit//2]
    chosen=[]; rest=[]
    for v in eligible:
        v=rng.permutation(v).tolist(); chosen.extend(v[:2]); rest.extend(v[2:])
    rest.extend(i for v in groups.values() if len(v)==1 for i in v)
    rng.shuffle(rest); chosen.extend(rest[:limit-len(chosen)])
    return sorted(chosen)


class GroupedDataset:
    """Stable identity labels, independent of task enablement. IDs are group/ID."""
    def __init__(self,path,cfg,train=False,with_attributes=True):
        import csv
        import torch
        from torchvision.datasets.folder import IMG_EXTENSIONS
        from .tasks import source_for
        self.root=Path(path); self.transform=transform(cfg,train)
        self.samples=[]; self.classes=[]; groups=[]
        grouped=cfg.dataset_layout=='grouped'
        if grouped:
            folders=[(f'{g.name}/{i.name}',g.name,i) for g in sorted(self.root.iterdir()) if g.is_dir() for i in sorted(g.iterdir()) if i.is_dir()]
            for g in self.root.iterdir():
                if g.is_dir() and any(f.is_file() and f.suffix.lower() in IMG_EXTENSIONS for f in g.iterdir()): raise ValueError(f'Expected group/ID/image, found images directly in {g}')
        else: folders=[(i.name,'',i) for i in sorted(self.root.iterdir()) if i.is_dir()]
        for identity,group,folder in folders:
            imgs=sorted(f for f in folder.rglob('*') if f.is_file() and f.suffix.lower() in IMG_EXTENSIONS)
            if not imgs: raise ValueError(f'Empty identity folder: {folder}')
            label=len(self.classes); self.classes.append(identity)
            self.samples.extend((str(f),label) for f in imgs); groups.extend([group]*len(imgs))
        if not self.samples: raise ValueError(f'No images found: {path}')
        self.targets=[y for _,y in self.samples]; self.class_to_idx={x:i for i,x in enumerate(self.classes)}
        self.attributes={}; self.groups=groups
        if not with_attributes: return
        specs=cfg.auxiliary_heads
        rows={}; image_rows={}
        if any(source_for(cfg,s)=='csv' for s in specs.values()):
            with open(cfg.attributes,encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f)
                if not reader.fieldnames or not {'identity','image'}.intersection(reader.fieldnames): raise ValueError('CSV needs identity or image column')
                for row in reader:
                    key=row.get('image','').strip(); ident=row.get('identity','').strip()
                    table,k=(image_rows,key) if key else (rows,ident)
                    if not k or k in table: raise ValueError(f'Empty/duplicate attribute key: {k}')
                    table[k]=row
        for name,spec in specs.items():
            source=source_for(cfg,spec); values=[]
            for (file,y),group in zip(self.samples,groups):
                if source=='group': value=group
                else:
                    rel=Path(file).relative_to(self.root).as_posix(); ident=self.classes[y]
                    row=rows.get(ident,{}) | image_rows.get(rel,{}) | image_rows.get(f'{self.root.name}/{rel}',{})
                    value=(row.get(name) or '').strip()
                if value=='': values.append(float('nan')); continue
                if spec.get('type','classification')=='classification':
                    if value not in spec['classes']: raise ValueError(f'Unknown label {value!r} for {name} in {file}')
                    values.append(float(spec['classes'].index(value)))
                else:
                    v=float(value)
                    if not np.isfinite(v): raise ValueError(f'Non-finite attribute {name} in {file}')
                    values.append(v)
            self.attributes[name]=torch.tensor(values,dtype=torch.float32)
    def __len__(self): return len(self.samples)
    def __getitem__(self,index):
        file,y=self.samples[index]; x=self.transform(load_rgb(file))
        if self.attributes: return x,y,{k:v[index] for k,v in self.attributes.items()}
        return x,y


def dataset(path,cfg,train=False,*,with_attributes=True):
    if not path or not Path(path).is_dir(): raise ValueError(f'Dataset folder does not exist: {path!r}')
    if cfg.dataset_layout=='grouped' or (cfg.auxiliary_heads and with_attributes):
        return GroupedDataset(path,cfg,train,with_attributes)
    return ImageFolder(path,loader=load_rgb,transform=transform(cfg,train))


def dataset_summary(ds):
    from collections import Counter
    if hasattr(ds,'groups') and any(ds.groups):
        counts=Counter(ds.groups); ids=Counter(c.split('/',1)[0] for c in ds.classes)
        return {g:{'images':counts[g],'identities':ids[g]} for g in sorted(counts)}
    return {'images':len(ds),'identities':len(ds.classes)}
