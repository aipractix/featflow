"""Single-device sampled angular softmax; sparse class-center gradients.
All positive classes are retained. No distributed sharding or sampled-softmax correction.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

class PartialFC(nn.Module):
    def __init__(self, num_classes, embedding_size, sample_rate, kind='arcface', margin=None, scale=64):
        super().__init__()
        if num_classes < 2 or not 0 < sample_rate <= 1: raise ValueError('Invalid Partial FC settings')
        self.num_classes = num_classes
        self.sample_rate = sample_rate
        self.kind = kind
        self.margin = (28.6 if kind=='arcface' else .35) if margin is None else margin
        self.scale = scale
        self.centers = nn.Embedding(num_classes, embedding_size, sparse=True)
        nn.init.normal_(self.centers.weight, std=.01)
        self.last_sample = None

    @torch.no_grad()
    def sample(self, labels):
        positive = labels.unique(sorted=True)
        count = min(self.num_classes, max(2, positive.numel(), math.ceil(self.num_classes*self.sample_rate)))
        if count == self.num_classes:
            return torch.arange(count,device=labels.device)
        if count == positive.numel(): return positive
        # Uniform sample without replacement; positive classes are mandatory.
        random = torch.rand(self.num_classes,device=labels.device)
        random[positive] = 2.0
        return random.topk(count).indices.sort().values

    def forward(self, embeddings, labels):
        indices = self.sample(labels)
        self.last_sample = indices.detach()
        target = torch.searchsorted(indices,labels.contiguous())
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(),dim=1)
            w = F.normalize(self.centers(indices).float(),dim=1)
            logits = F.linear(z,w).clamp(-1+1e-7,1-1e-7)
            t = logits.gather(1,target[:,None])
            if self.kind == 'arcface':
                # Same monotonic angular margin extension as PML ArcFaceLoss.
                m = math.radians(self.margin)
                phi = t*math.cos(m) - torch.sqrt((1-t.square()).clamp_min(1e-12))*math.sin(m)
                phi = torch.where(t > math.cos(math.pi-m),phi,t-math.sin(m)*m)
            else:
                phi = t-self.margin
            logits = logits.scatter(1,target[:,None],phi)
            return F.cross_entropy(logits*self.scale,target)
