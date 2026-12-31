"""Offline E03 regression test using the real architecture without downloads."""
from pathlib import Path
import pytest
import torch
from featflow.metric import Config
from featflow.metric.models import EmbeddingModel


def test_e03_projection():
    pytest.importorskip("timm")
    root = Path(__file__).resolve().parents[2]
    cfg = Config.load(root / "experiments/eyewear-verification/configs/dinov3_projection.yaml")
    model = EmbeddingModel(cfg, load_pretrained=False).train()
    assert model.head.training and not model.backbone.encoder.training
    assert model.backbone.encoder.global_pool == "token"
    assert not any(p.requires_grad for p in model.backbone.parameters())
    x = torch.randn(2, 3, *cfg.imgsz)
    out = model.forward_tasks(x)
    assert out["embedding"].shape == (2, 256)
    loss = out["embedding"][0, 0] + out["glasses_type"].square().mean()
    loss.backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    for layer in (model.head, model.auxiliary_heads):
        assert any(p.grad is not None and torch.isfinite(p.grad).all()
                   and p.grad.abs().sum() > 0 for p in layer.parameters())
