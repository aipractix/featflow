"""Optimizer-step scheduling and sample-weighted accumulation helpers."""
import math
import torch

class UpdateScheduler:
    def __init__(self,opt,cfg,updates_per_epoch):
        self.opt=opt; self.kind=cfg.scheduler; self.base=[g['lr'] for g in opt.param_groups]
        self.warmup=cfg.warmup_epochs*updates_per_epoch
        self.total=(cfg.schedule_epochs or cfg.epochs)*updates_per_epoch
        self.min_ratio=cfg.min_lr_ratio; self.gamma=cfg.lr_gamma
        self.milestones=[e*updates_per_epoch for e in cfg.lr_milestones]
        self.updates=0
        self.apply()
    def factor(self,k):
        if k<self.warmup: return (k+1)/self.warmup
        if self.kind=='constant': return 1.
        if self.kind=='multistep': return self.gamma**sum(k>=m for m in self.milestones)
        progress=min(1.,max(0.,(k-self.warmup)/max(1,self.total-self.warmup-1)))
        if self.kind=='linear': shape=1-progress
        else: shape=(1+math.cos(math.pi*progress))/2
        return self.min_ratio+(1-self.min_ratio)*shape
    def apply(self):
        for group,lr in zip(self.opt.param_groups,self.base): group['lr']=lr*self.factor(self.updates)
    def step(self): self.updates+=1; self.apply()
    def state_dict(self):
        return {k:getattr(self,k) for k in ('kind','base','warmup','total','min_ratio','gamma','milestones','updates')}
    def load_state_dict(self,state):
        current=self.state_dict()
        for k in current:
            if k=='updates' or (k=='total' and self.kind in ('constant','multistep')): continue
            if current[k]!=state[k]: raise ValueError(f'Scheduler resume mismatch: {k}; keep schedule_epochs fixed')
        self.updates=state['updates']; self.apply()

def normalize_and_clip(params, samples, max_norm):
    """Divide accumulated sample-weighted grads, then clip global norm, including sparse rows."""
    grads=[]
    for p in params:
        if p.grad is None: continue
        if p.grad.is_sparse:
            p.grad=p.grad.coalesce(); g=p.grad.values()
        else: g=p.grad
        g.div_(samples); grads.append(g)
    if not grads: raise RuntimeError('No gradients')
    norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in grads]))
    if max_norm>0 and torch.isfinite(norm):
        factor=(max_norm/(norm+1e-6)).clamp(max=1.)
        for g in grads: g.mul_(factor)
    return norm
