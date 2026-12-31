"""Evaluate three frozen representations at two resolutions on identical rows."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from dinov3_frozen import CONFIG, frozen, measure, revision
from featflow.metric import Config, MetricModel
from featflow.metric.data import Letterbox, dataset, validation_indices
from featflow.metric.evaluation import retrieval, verification
from featflow.metric.utils import resolve_device, file_hash

MODES = ("cls", "mean_patch", "cls_mean")
FIELDS = ("recall@1", "recall@5", "recall@10", "eer_approx", "tar@0.001")


def unit(v):
    return F.normalize(v.float(), dim=-1)


def pool(tokens, prefix, mode):
    # Exclude all prefix tokens, including registers, from the patch average.
    if not 1 <= prefix < tokens.size(1):
        raise ValueError("Invalid prefix count")
    if mode == "cls":
        return unit(tokens[:, 0])
    mean = unit(tokens[:, prefix:].float().mean(1))
    if mode == "mean_patch":
        return mean
    if mode == "cls_mean":
        return unit(torch.cat([unit(tokens[:, 0]), mean], dim=1))
    raise ValueError(mode)


def latency(model, sample, mode):
    elapsed = []
    for i in range(23):
        if sample.is_cuda:
            torch.cuda.synchronize(sample.device)
        start = time.perf_counter()
        pool(model.forward_features(sample), model.num_prefix_tokens, mode)
        if sample.is_cuda:
            torch.cuda.synchronize(sample.device)
        if i >= 3:
            elapsed.append(1000 * (time.perf_counter() - start))
    return float(np.median(elapsed))


def save(out, report, key, size, mode, stats, z, labels, files, keep):
    if not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4):
        raise ValueError("Non-finite or zero embedding")
    row = dict(id=key, resolution="x".join(map(str, size)), pooling=mode, **stats)
    report["results"].append(row)
    if keep:
        np.savez_compressed(out / (key + ".npz"), embeddings=z, labels=labels, files=files)
    keys = ["id", "resolution", "pooling", "dim", *FIELDS, "forward_ms_batch1_median"]
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["results"])
    lines = ["| Method | H × W | Pool | Dim | R@1 | R@5 | R@10 | EER | TAR at FMR 0.1% | ms |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report["results"]:
        cells = [r["id"], r["resolution"], r["pooling"], str(r["dim"])]
        cells.extend(f"{r[k]:.2%}" for k in FIELDS)
        cells.append(f"{r['forward_ms_batch1_median']:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(lines[-1], flush=True)


@torch.inference_mode()
def main():
    opt = yaml.safe_load(CONFIG.read_text())
    protocol = CONFIG.parent / opt["protocol"]
    cfg = Config.load(protocol)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=cfg.valid)
    p.add_argument("--baseline", type=Path, help="Optional E01 checkpoint")
    p.add_argument("--weights", type=Path, help="Local timm DINOv3 safetensors")
    p.add_argument("--device", default=opt["device"])
    p.add_argument("--batch", type=int, default=opt["batch"])
    p.add_argument("--workers", type=int, default=opt["workers"])
    p.add_argument("--output", type=Path, default=Path("runs/eyewear") / time.strftime("frozen-%Y%m%d-%H%M%S"))
    p.add_argument("--save-embeddings", action="store_true")
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Choose a new or empty output directory")
    if tuple(cfg.imgsz) != (128, 256) or cfg.dataset_layout != "grouped":
        p.error("This sweep requires the grouped 128x256 eyewear protocol")
    device = resolve_device(args.device)
    ds = dataset(args.data, cfg, with_attributes=False)
    ids = validation_indices(ds.targets, cfg.val_max_images, cfg.seed, ds.groups)
    labels = np.asarray(ds.targets)[ids]
    files = np.asarray([str(Path(ds.samples[i][0]).relative_to(args.data)) for i in ids])
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"{len(ids)} images on {device} -> {args.output}", flush=True)
    report = dict(images=len(ids), identities=len(np.unique(labels)), seed=cfg.seed,
                  val_pairs=cfg.val_pairs, val_max_images=cfg.val_max_images,
                  model=opt["model"], git_commit=revision(), protocol_hash=file_hash(protocol),
                  config_hash=file_hash(CONFIG), script_hash=file_hash(__file__),
                  torch=str(torch.__version__), timm=timm.__version__, numpy=np.__version__,
                  python=platform.python_version(), device=str(device), batch=args.batch,
                  workers=args.workers, hardware=torch.cuda.get_device_name(device)
                  if device.type == "cuda" else platform.machine(), results=[])
    if args.baseline:
        base = MetricModel(args.baseline, device=str(device))
        if tuple(base.cfg.imgsz) != tuple(cfg.imgsz) or base.cfg.dataset_layout != "grouped":
            p.error("E01 must use grouped 128x256 input")
        ref = dataset(args.data, base.cfg, with_attributes=False)
        if ref.samples != ds.samples:
            p.error("Baseline order mismatch")
        z, by, stats = measure(base._model, ref, ids, cfg, device, args.batch, args.workers)
        np.testing.assert_array_equal(labels, by)
        stats.update(model=base.cfg.backbone, weights_hash=file_hash(args.baseline))
        save(args.output, report, "E01", cfg.imgsz, "trained", stats, z, labels, files, args.save_embeddings)
        del base, z
    model, path = frozen(args.weights, opt["model"], "token")
    model.to(device)
    prep = timm.data.resolve_model_data_config(model)
    report.update(weights_hash=file_hash(path), prefix_tokens=model.num_prefix_tokens)
    for size, keys in [((128, 256), ("E02a", "E02b", "E02c")),
                       ((224, 448), ("E02d", "E02e", "E02f"))]:
        print(f"Extracting {size} once for all three pools", flush=True)
        ds.transform = transforms.Compose([Letterbox(size), transforms.ToTensor(),
                                           transforms.Normalize(prep["mean"], prep["std"])])
        loader = DataLoader(Subset(ds, ids), batch_size=args.batch, num_workers=args.workers)
        chunks = {mode: [] for mode in MODES}
        seen = []
        for batch in loader:
            x = batch[0].to(device)
            tokens = model.forward_features(x)
            if tokens.shape[1] - model.num_prefix_tokens != size[0] * size[1] // 256:
                raise ValueError("Unexpected patch count")
            for mode in MODES:
                chunks[mode].append(pool(tokens, model.num_prefix_tokens, mode).cpu().numpy())
            seen.append(batch[1].numpy())
        np.testing.assert_array_equal(labels, np.concatenate(seen))
        for key, mode in zip(keys, MODES):
            z = np.concatenate(chunks.pop(mode))
            stats = dict(dim=z.shape[1], forward_ms_batch1_median=latency(model, x[:1], mode))
            stats.update(retrieval(z, labels))
            stats.update(verification(z, labels, cfg.val_pairs, cfg.seed))
            for rate in ("0.01", "0.001", "0.0001"):
                stats["tar@" + rate] = 1 - stats["fnmr@" + rate]
            save(args.output, report, key, size, mode, stats, z, labels, files, args.save_embeddings)
    print((args.output / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
