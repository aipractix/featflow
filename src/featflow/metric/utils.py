import os, random, hashlib, json
from pathlib import Path
import numpy as np
import torch

def resolve_device(value):
    value=str(value)
    if value=='auto': value='0' if torch.cuda.is_available() else 'cpu'
    if value.isdigit(): value='cuda:'+value
    device=torch.device(value)
    if device.type not in ('cpu','cuda'): raise ValueError('Supported devices: CPU and CUDA')
    if device.type=='cuda' and (not torch.cuda.is_available() or (device.index is not None and device.index>=torch.cuda.device_count())):
        raise RuntimeError(f'CUDA device unavailable: {value}. Install CUDA PyTorch or use --device cpu')
    return device

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    from pytorch_metric_learning.utils import common_functions as c_f
    c_f.NUMPY_RANDOM.seed(seed)

def atomic_checkpoint(obj,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(obj,tmp); os.replace(tmp,path)

def load_checkpoint(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state.get('format')!=1: raise ValueError('Unsupported checkpoint format')
    return state

def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def dump_json(obj,path):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
