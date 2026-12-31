"""DINOv3 CLS encoders for frozen projection and full fine-tuning."""
import os
from torch import nn
import torch


class TrainableDinoCLS(nn.Module):
    model_id = "vit_small_patch16_dinov3.lvd1689m"
    num_features = 384

    def __init__(self, load_weights):
        super().__init__()
        import timm
        self.encoder = timm.create_model(self.model_id, pretrained=False,
                                         num_classes=0, global_pool="token")
        if load_weights:
            from safetensors.torch import load_file
            path = os.environ.get("FEATFLOW_DINO_WEIGHTS")
            if not path:
                from huggingface_hub import hf_hub_download
                path = hf_hub_download("timm/" + self.model_id, "model.safetensors")
            self.encoder.load_state_dict(load_file(path), strict=True)

    def forward(self, x):
        return self.encoder(x)


class FrozenDinoCLS(TrainableDinoCLS):
    def __init__(self, load_weights):
        super().__init__(load_weights)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Parent training mode must never enable stochastic encoder layers.
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        return self.encoder(x)
