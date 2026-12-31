from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import torch
from PIL import Image
from .config import Config
from .models import EmbeddingModel
from .data import transform,load_rgb,dataset
from .utils import resolve_device,load_checkpoint,file_hash,dump_json
from .trainer import train
from .evaluation import evaluate,extract
from torch.utils.data import DataLoader

class MetricModel:
    """High-level API. Create from a backbone/config or from an FeatFlow checkpoint."""
    def __init__(self,weights=None,config=None,**kwargs):
        self.weights=None; self._model=None
        if weights is not None:
            st=load_checkpoint(weights); d=Config.from_checkpoint(st['config']).to_dict(); d.update(kwargs); self.cfg=Config(**d)
            for k in ('backbone','embedding_size','imgsz','pretrained','auxiliary_heads'):
                if self.cfg.to_dict()[k]!=Config.from_checkpoint(st['config']).to_dict()[k]: raise ValueError(f'Cannot change checkpoint {k}')
            self.device=resolve_device(self.cfg.device); self._model=EmbeddingModel(self.cfg,load_pretrained=False); self._model.load_state_dict(st['model']); self._model.to(self.device).eval(); self.weights=str(Path(weights).resolve())
        else:
            self.cfg=Config.load(config,**kwargs); self.device=None
    def train(self,**kwargs):
        if self.weights and 'resume' not in kwargs: raise ValueError('For checkpoint continuation use resume=last.pt explicitly')
        d=self.cfg.to_dict(); d.update(kwargs); cfg=Config(**d); result=train(cfg)
        self.__init__(result['best'],device=cfg.device); return result
    def _ready(self):
        if self._model is None: raise RuntimeError('Train or load a checkpoint first')
    @torch.inference_mode()
    def embed(self,images,batch=64):
        self._ready()
        if batch<1: raise ValueError('batch must be positive')
        single=isinstance(images,(str,Path,Image.Image)); items=[images] if single else list(images)
        if not items: return np.empty((0,self.cfg.embedding_size),dtype=np.float32)
        prep=transform(self.cfg); result=[]
        for start in range(0,len(items),batch):
            x=torch.stack([prep(im.convert('RGB') if isinstance(im,Image.Image) else load_rgb(im)) for im in items[start:start+batch]])
            result.append(self._model(x.to(self.device)).cpu().numpy())
        z=np.concatenate(result); return z[0] if single else z
    @torch.inference_mode()
    def predict(self,image):
        self._ready(); prep=transform(self.cfg)
        x=prep(image.convert('RGB') if isinstance(image,Image.Image) else load_rgb(image)).unsqueeze(0).to(self.device)
        out=self._model.forward_tasks(x); result={'embedding':out['embedding'][0].cpu().tolist()}
        for name,spec in self.cfg.auxiliary_heads.items():
            if spec.get('type','classification')=='regression': result[name]=float(out[name][0,0]); continue
            probs=out[name][0].float().softmax(0).cpu().tolist(); i=max(range(len(probs)),key=probs.__getitem__)
            result[name]={'label':spec['classes'][i],'confidence':probs[i],'probabilities':dict(zip(spec['classes'],probs))}
        return result
    def compare(self,a,b):
        z=self.embed([a,b]); return float(np.clip(z[0]@z[1],-1,1))
    def val(self,data=None,**kwargs):
        self._ready(); d=self.cfg.to_dict(); d.update(kwargs); cfg=Config(**d)
        for k in ('backbone','imgsz','embedding_size'):
            if cfg.to_dict()[k]!=self.cfg.to_dict()[k]: raise ValueError(f'Cannot change {k} for validation')
        return evaluate(self._model,cfg,self.device,data or cfg.valid)
    def gallery(self,data,path):
        self._ready(); ds=dataset(data,self.cfg,with_attributes=False); loader=DataLoader(ds,batch_size=self.cfg.batch,num_workers=self.cfg.workers)
        z,y=extract(self._model,loader,self.device); centers=np.stack([z[y==i].mean(0) for i in range(len(ds.classes))]); norms=np.linalg.norm(centers,axis=1,keepdims=True)
        if np.any(norms<=1e-12): raise ValueError('Zero-norm gallery centroid')
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('wb') as f: np.savez_compressed(f,ids=np.asarray(ds.classes,dtype=str),embeddings=centers/norms,model_hash=np.asarray(file_hash(self.weights)))
        return str(path)
    def search(self,image,gallery,topk=5,threshold=None):
        self._ready()
        if topk<1 or (threshold is not None and not -1<=threshold<=1): raise ValueError('Invalid topk or threshold')
        with np.load(gallery,allow_pickle=False) as g:
            if str(g['model_hash'].item())!=file_hash(self.weights): raise ValueError('Gallery belongs to a different checkpoint; rebuild it')
            z=g['embeddings']; ids=g['ids']
        if z.ndim!=2 or z.shape!=(len(ids),self.cfg.embedding_size) or not np.isfinite(z).all(): raise ValueError('Invalid gallery')
        scores=np.clip(z@self.embed(image),-1,1); order=np.argsort(-scores,kind='stable')[:topk]
        matches=[{'id':str(ids[i]),'similarity':float(scores[i])} for i in order if threshold is None or scores[i]>=threshold]
        return matches
    def export(self,path='model.onnx',format='onnx',verify=True):
        self._ready()
        if format!='onnx': raise ValueError('Only ONNX export is implemented')
        from .exporter import export_onnx
        return export_onnx(self._model,self.cfg,path,verify)
