import torch
from torch import nn
from pytorch_metric_learning import losses, miners
from .partial_fc import PartialFC

class MetricObjective(nn.Module):
    def __init__(self,cfg,num_classes):
        super().__init__(); self.kind=cfg.loss
        self.proxy=None; self.triplet=None; self.miner=None
        if cfg.partial_fc:
            self.proxy=PartialFC(num_classes,cfg.embedding_size,cfg.sample_rate,'cosface' if self.kind=='cosface' else 'arcface',cfg.margin,cfg.scale)
        elif self.kind in ('arcface','arcface_triplet'):
            self.proxy=losses.ArcFaceLoss(num_classes=num_classes,embedding_size=cfg.embedding_size,margin=cfg.margin if cfg.margin is not None else 28.6,scale=cfg.scale)
        elif self.kind=='cosface':
            self.proxy=losses.CosFaceLoss(num_classes=num_classes,embedding_size=cfg.embedding_size,margin=cfg.margin if cfg.margin is not None else .35,scale=cfg.scale)
        if self.kind in ('triplet','arcface_triplet'):
            margin=cfg.margin if self.kind=='triplet' and cfg.margin is not None else .2
            self.triplet=losses.TripletMarginLoss(margin=margin)
            self.miner=miners.TripletMarginMiner(margin=margin,type_of_triplets='semihard')

    def initialize_proxies(self, cfg):
        """Apply the optional override on the target device before optimization."""
        if cfg.resume or cfg.proxy_init_std is None:
            return
        centers = self.proxy.centers.weight if isinstance(self.proxy, PartialFC) else self.proxy.W
        nn.init.normal_(centers, mean=0.0, std=cfg.proxy_init_std)

    def forward(self,embeddings,labels):
        # Keep angular computations and proxy parameters in FP32 even under AMP.
        z=embeddings.float(); loss=z.sum()*0
        if self.proxy is not None: loss=loss+self.proxy(z,labels)
        if self.triplet is not None: loss=loss+self.triplet(z,labels,self.miner(z,labels))
        return loss
