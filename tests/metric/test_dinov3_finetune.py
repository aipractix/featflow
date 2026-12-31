"""Offline gradient test. The training launcher loads the real pretrained model."""
from pathlib import Path

import pytest
import torch

from featflow.metric import Config
from featflow.metric.models import EmbeddingModel


def test_finetune_gradients():
    pytest.importorskip("timm")
    recipe = Path(__file__).resolve().parents[2] / "experiments/eyewear-verification/configs/dinov3_finetune.yaml"
    cfg = Config.load(recipe)
    assert 0 < cfg.backbone_lr < cfg.lr
    model = EmbeddingModel(cfg, load_pretrained=False).train()
    encoder = model.backbone.encoder
    assert encoder.training and all(p.requires_grad for p in encoder.parameters())
    out = model.forward_tasks(torch.randn(3, 3, *cfg.imgsz))
    assert out["embedding"].shape == (3, 256)
    (out["embedding"][0, 0] + out["glasses_type"].square().mean()).backward()
    for module in (encoder.patch_embed, encoder.blocks[-1], model.head, model.auxiliary_heads):
        assert any(p.grad is not None and torch.isfinite(p.grad).all()
                   and p.grad.abs().sum() > 0 for p in module.parameters())
