"""Configurable auxiliary tasks, independent of the identity objective."""
import math
import re
import torch
from torch import nn
from torch.nn import functional as F


def validate_heads(cfg):
    if cfg.dataset_layout not in ('flat','grouped'):
        raise ValueError('dataset_layout must be flat or grouped')
    if not isinstance(cfg.auxiliary_heads,dict): raise ValueError('auxiliary_heads must be a mapping')
    for name,spec in cfg.auxiliary_heads.items():
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',name) or name in ('embedding','embeddings','identity'): raise ValueError(f'Invalid head name {name}')
        if not isinstance(spec,dict): raise ValueError(f'Invalid head spec {name}')
        unknown=set(spec)-{'type','classes','source','loss','weight','balanced','hidden','dropout'}
        if unknown: raise ValueError(f'Unknown options for {name}: {unknown}')
        kind=spec.get('type','classification'); source=spec.get('source','group' if cfg.dataset_layout=='grouped' else 'csv')
        if kind not in ('classification','regression') or source not in ('group','csv'): raise ValueError(f'Invalid type/source: {name}')
        if source=='group' and (cfg.dataset_layout!='grouped' or kind!='classification'): raise ValueError('Group labels require grouped classification')
        if source=='csv' and not cfg.attributes: raise ValueError(f'CSV source requires attributes: {name}')
        if kind=='classification':
            classes=spec.get('classes')
            if not isinstance(classes,list) or len(classes)<2 or any(not isinstance(c,str) or not c for c in classes) or len(set(classes))!=len(classes): raise ValueError(f'Invalid classes for {name}')
        if spec.get('loss','cross_entropy' if kind=='classification' else 'smooth_l1') not in (('cross_entropy',) if kind=='classification' else ('smooth_l1','mse')): raise ValueError(f'Invalid loss for {name}')
        if not math.isfinite(spec.get('weight',1.)) or spec.get('weight',1.)<0: raise ValueError(f'Invalid weight for {name}')
        if type(spec.get('hidden',128)) is not int or spec.get('hidden',128)<0 or not 0<=spec.get('dropout',.2)<1: raise ValueError(f'Invalid head width/dropout: {name}')
        if kind=='regression' and spec.get('balanced',False): raise ValueError('balanced only supports classification')
    if cfg.best_metric!='recall@1' and not cfg.valid: raise ValueError('Custom best_metric requires valid dataset')


def source_for(cfg,spec):
    return spec.get('source','group' if cfg.dataset_layout=='grouped' else 'csv')


class AuxiliaryHead(nn.Module):
    def __init__(self, channels, spec):
        super().__init__()
        dim=len(spec['classes']) if spec.get('type','classification')=='classification' else 1
        hidden=spec.get('hidden',128)
        self.net=nn.Sequential(nn.Linear(channels,hidden),nn.LayerNorm(hidden),nn.ReLU(),nn.Dropout(spec.get('dropout',.2)),nn.Linear(hidden,dim)) if hidden else nn.Linear(channels,dim)
    def forward(self,x): return self.net(x)


def class_weights(ds,cfg,device):
    weights={}
    for name,spec in cfg.auxiliary_heads.items():
        labels=ds.attributes[name]
        valid=labels[torch.isfinite(labels)]
        if not len(valid): raise ValueError(f'No labeled training examples for {name}')
        if spec.get('type','classification')=='classification':
            counts=torch.bincount(valid.long(),minlength=len(spec['classes']))
            if (counts==0).any(): raise ValueError(f'Missing training class for {name}: {counts.tolist()}')
            if spec.get('balanced',False): weights[name]=(counts.sum()/(len(counts)*counts.float())).to(device)
    return weights


def auxiliary_loss(outputs,labels,cfg,weights):
    losses={}
    for name,spec in cfg.auxiliary_heads.items():
        pred=outputs[name].float(); y=labels[name].to(pred.device); mask=torch.isfinite(y)
        if not mask.any(): loss=pred.sum()*0.
        elif spec.get('type','classification')=='classification':
            loss=F.cross_entropy(pred[mask],y[mask].long(),weight=weights.get(name))
        elif spec.get('loss','smooth_l1')=='mse': loss=F.mse_loss(pred[mask,0],y[mask])
        else: loss=F.smooth_l1_loss(pred[mask,0],y[mask])
        losses[name]=loss
    return losses
