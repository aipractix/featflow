"""E02: frozen CLS retrieval with optional paired checkpoint evaluation."""
import argparse
import json
import time
import platform
import subprocess
import yaml
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from featflow.metric import Config, MetricModel
from featflow.metric.data import Letterbox, dataset, validation_indices
from featflow.metric.evaluation import retrieval, verification
from featflow.metric.utils import resolve_device, file_hash

CONFIG = Path(__file__).resolve().parents[1] / "configs/dinov3_frozen.yaml"


def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def frozen(weights, name, pooling):
    if weights is None:
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download("timm/" + name, "model.safetensors")
    from safetensors.torch import load_file
    model = timm.create_model(name, pretrained=False, num_classes=0, global_pool=pooling)
    model.load_state_dict(load_file(str(weights)), strict=True)
    return model.eval().requires_grad_(False), weights


@torch.inference_mode()
def measure(model, ds, ids, cfg, device, batch, workers):
    loader = DataLoader(Subset(ds, ids), batch_size=batch, num_workers=workers)
    model = model.eval().to(device)
    vectors, labels = [], []
    for x, y in loader:
        x = x.to(device)
        z = torch.nn.functional.normalize(model(x).float(), dim=1)
        vectors.append(z.cpu().numpy())
        labels.append(y.numpy())
    z, y = np.concatenate(vectors), np.concatenate(labels)
    if not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4):
        raise ValueError("Non-finite or zero embedding")
    # Time one already-preprocessed image, excluding transfer and decoding.
    sample = x[:1].contiguous()
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    times = []
    for i in range(23):
        sync()
        start = time.perf_counter()
        model(sample)
        sync()
        if i >= 3:
            times.append((time.perf_counter() - start) * 1000)
    stats = dict(dim=z.shape[1], parameters=sum(p.numel() for p in model.parameters()),
                 forward_ms_batch1_median=float(np.median(times)))
    stats.update(retrieval(z, y))
    stats.update(verification(z, y, cfg.val_pairs, cfg.seed))
    for rate in ("0.01", "0.001", "0.0001"):
        stats["tar@" + rate] = 1 - stats["fnmr@" + rate]
    return z, y, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    config_path = p.parse_known_args()[0].config
    options = yaml.safe_load(config_path.read_text())
    protocol = config_path.parent / options["protocol"]
    p.add_argument("--data", help="Grouped validation directory")
    p.add_argument("--weights", type=Path, help="Local timm DINOv3 model.safetensors")
    p.add_argument("--baseline", type=Path, help="Trusted FeatFlow glasses best.pt")
    p.add_argument("--device", default=options["device"])
    p.add_argument("--output", type=Path, default=Path(options["output"]))
    p.add_argument("--batch", type=int, default=options["batch"])
    p.add_argument("--workers", type=int, default=options["workers"])
    args = p.parse_args()
    cfg = Config.load(protocol)
    if cfg.dataset_layout != "grouped" or any(n % 16 for n in cfg.imgsz):
        p.error("Expected grouped data and dimensions divisible by 16")
    device = resolve_device(args.device)
    data = args.data or cfg.valid
    ds = dataset(data, cfg, with_attributes=False)
    ids = validation_indices(ds.targets, cfg.val_max_images, cfg.seed, ds.groups)
    files = [str(Path(ds.samples[i][0]).relative_to(data)) for i in ids]
    print(f"Evaluating {len(ids)} images on {device}", flush=True)
    model, path = frozen(args.weights, options["model"], options["pooling"])
    prep = timm.data.resolve_model_data_config(model)
    ds.transform = transforms.Compose([Letterbox(cfg.imgsz), transforms.ToTensor(),
                                       transforms.Normalize(prep["mean"], prep["std"])])
    z, y, metrics = measure(model, ds, ids, cfg, device, args.batch, args.workers)
    if z.shape[1] != options["embedding_dim"]:
        raise ValueError("Embedding size differs from the experiment config")
    del model
    metrics.update(model=options["model"], pooling=options["pooling"], weights_hash=file_hash(path),
                   weights_bytes=Path(path).stat().st_size)
    report = dict(images=len(ids), identities=len(np.unique(y)), seed=cfg.seed,
                  imgsz=list(cfg.imgsz), device=str(device), torch=str(torch.__version__),
                  timm=timm.__version__, dinov3=metrics, git_commit=revision(),
                  hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
                  python=platform.python_version(), numpy=np.__version__, batch=args.batch,
                  workers=args.workers, val_max_images=cfg.val_max_images, val_pairs=cfg.val_pairs,
                  config_hash=file_hash(config_path), protocol_hash=file_hash(protocol))
    arrays = dict(dinov3=z, labels=y, files=np.asarray(files))
    if args.baseline:
        base = MetricModel(args.baseline, device=str(device))
        if base.cfg.dataset_layout != "grouped" or tuple(base.cfg.imgsz) != tuple(cfg.imgsz):
            p.error("Baseline must use matching grouped layout and image size")
        ref = dataset(data, base.cfg, with_attributes=False)
        if ref.samples != ds.samples:
            raise ValueError("Baseline image order mismatch")
        b, by, stats = measure(base._model, ref, ids, cfg, device, args.batch, args.workers)
        np.testing.assert_array_equal(y, by)
        stats.update(model=base.cfg.backbone, weights_hash=file_hash(args.baseline))
        arrays["baseline"] = b
        report["baseline"] = stats
    result = json.dumps(report, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "embeddings.npz", **arrays)
    (args.output / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
