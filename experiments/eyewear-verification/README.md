# Eyewear verification

**DINOv3 retrieved the correct frame first for 4,044 of 5,000 validation queries** after full fine-tuning. ResNet50 matched 3,429. Which training choices explain the difference, and how well do the embeddings verify a pair of glasses?

[Results](#results-and-findings) · [Full fine-tuning recipes](E04.md) · [Frozen pooling sweep](FROZEN_SWEEP.md)

## Methods

| ID | Encoder | Training | Output | Recipe |
| --- | --- | --- | --- | --- |
| E01 | ResNet50, ImageNet initialization | ArcFace plus normal/smart classification | 256 | [YAML](configs/resnet50_arcface.yaml) |
| E02 | DINOv3 ViT-S/16, LVD-1689M | Frozen CLS token, no projection | 384 | [YAML](configs/dinov3_frozen.yaml) |
| E03 | DINOv3 ViT-S/16 | Frozen encoder, train projection and heads | 256 | [Guide](E03.md) |
| E04a | DINOv3 ViT-S/16 | Full, default proxy initialization, 30 epochs | 256 | [YAML](configs/dinov3_finetune.yaml) |
| E04b | DINOv3 ViT-S/16 | Full, proxy std 0.01, 30 epochs | 256 | [YAML](configs/dinov3_e04b.yaml) |
| E04c | DINOv3 ViT-S/16 | Full, proxy std 0.01, 80 epochs | 256 | [YAML](configs/dinov3_e04c.yaml) |

## Prepare data

Run all commands from the repository root. Use your own images. The private dataset and trained baseline are excluded.
Use paths such as `datasets/glasses/valid/normal/frame17/side.jpg` and
`datasets/glasses/valid/smart/frame42/front.jpg`. Each group/ID folder defines one identity.
Keep each physical frame in one split and one group. Include at least two IDs with two images each.
For E01 training, provide a separate train directory with both groups and enough images for a full batch.

In a fresh environment with compatible PyTorch and torchvision, install the extras.
The paired evaluation used timm 1.0.31.

```bash
python -m pip install -e '.[train,timm]' 'timm==1.0.31' safetensors huggingface_hub
EXP=experiments/eyewear-verification
DATA=datasets/glasses/valid
```

Keep these shell variables in the same terminal. Set DATA to your own validation path if needed.
On GPU use --device 0. The default auto selects CUDA if available.

## E02 · Evaluate without training

```bash
bash "$EXP/scripts/dinov3_frozen.sh" --data "$DATA"
```

The first run fetches [timm DINOv3 weights](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m).
For offline use, pass `--weights /path/to/model.safetensors` from that exact repository.
Check the model terms before reuse. The script loads weights strictly.
The default output is runs/glasses_dinov3_frozen/. A rerun replaces its report and vectors.

## E01 · Train only if a checkpoint is needed

```bash
bash "$EXP/scripts/resnet50_arcface.sh" --train datasets/glasses/train --valid "$DATA"
```

The reference recipe uses SGD, LR 0.02, batch 128, 120 epochs and seed 65.
The output is runs/glasses_r50/. For a new run use --output with a fresh directory.
Pass key=value overrides last. The generic configs/glasses.yaml can evolve independently.

## Compare E01 and E02

Set W to an existing trusted checkpoint or use the E01 output below.

```bash
W=runs/glasses_r50/weights/best.pt
bash "$EXP/scripts/dinov3_frozen.sh" --data "$DATA" --baseline "$W" \
    --output runs/eyewear/paired-01
```

Open metrics.json in that directory and check both dinov3 and baseline.
The [results guide](results/README.md) explains how to read and publish a run.

## Train E04c

```bash
bash scripts/train.sh experiments/eyewear-verification/configs/dinov3_e04c.yaml \
    --train datasets/glasses/train --valid datasets/glasses/valid --device 0
```

See [E04](E04.md) for 30-epoch controls, resume and evaluation.

## Protocol

E02 reads validation settings from the E01 recipe via the relative protocol path.
Both methods use the same 128 × 256 letterbox, image order, label mapping,
seed 65 and up to 5,000 images. Each model uses its own normalization.
Retrieval uses cosine similarity within each model and excludes the query itself.
Only identities with another image contribute queries. Verification samples
100,000 genuine and 100,000 impostor pairs with replacement using the same seed.
Repeated pairs cannot increase the number of distinct observations.

The primary metric is Recall@1. For verification inspect EER and TAR at an FMR
of 0.001. Low FMR estimates need many distinct impostor pairs. Report latency
on the same device. If validation was used to select best.pt, confirm final
claims on a separate untouched test split.

## Results and findings

The private identity validation sample contains 2,500 frame IDs with two images per ID.
Each query has one correct match after self-exclusion. The table reports one checkpoint per row.
TAR is measured at a target FMR of 0.1%.

| Method | Epoch | Recall@1 ↑ | Recall@5 ↑ | Recall@10 ↑ | EER ↓ | TAR ↑ | Training log |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E01 ResNet50 | 120 | 68.58% | 79.08% | 81.60% | 7.91% | 80.08% | [Recall@1](results/logs/e01.csv) |
| E02 Frozen CLS | — | 12.48% | 13.96% | 15.38% | 45.19% | 12.00% | [Eval only](results/metrics.json) |
| E03 Projection | 22 | 16.64% | — | — | — | — | [Partial](results/logs/e03.csv) |
| E04a Default initialization | 30 | 24.98% | 30.96% | 33.08% | 52.20% | 14.13% | [CSV](results/logs/e04a.csv) |
| E04b Small initialization | 30 | 73.48% | 87.76% | 91.10% | 2.26% | 88.16% | [CSV](results/logs/e04b.csv) |
| **E04c Best Recall@1** | **68** | **80.88%** | 91.44% | 94.04% | 2.09% | 92.30% | [CSV](results/logs/e04c.csv) |
| E04c Final | 80 | 80.66% | 91.48% | 93.90% | 2.13% | **92.58%** | [CSV](results/logs/e04c.csv) |

[Log coverage](results/logs/README.md) · E01 contains validation Recall@1 only. E02 used frozen features without training. Both E04c checkpoints share one training run.

E03 stopped after 22 completed epochs. Its final potential is unknown. The original frozen CLS
run is E02a in the sweep. E04c selects best.pt by Recall@1. Its lowest EER was 2.004% at
epoch 66, while the highest TAR at FMR 0.1% came at epoch 80.

![E04c training loss and validation Recall@1 over 80 epochs. Recall peaked at 80.88% at epoch 68.](results/e04c_training.svg)

Training loss fell from 4.66 at epoch 68 to 4.49 at epoch 80. Validation Recall@1 moved from 80.88% to 80.66% over the same period.

### What changed?

- With a 30-epoch schedule, switching to a proxy initialization standard deviation of 0.01 coincided with a 48.50 percentage point gain in Recall@1. Repeat across seeds before generalizing this effect.
- E04c changed the schedule from 30 to 80 epochs and warmup from three to five. At epoch 30 it reached 77.40%. The run peaked 7.40 points above E04b.
- E04c improved Recall@1 by 12.30 points over E01. The backbones, pretraining, optimizers and schedules differ, so this comparison cannot isolate the effect of the encoder.

### Smart glasses classification

The auxiliary classifier at epoch 68 achieved 99.70% accuracy across 15,185 images.
Among 429 smart glasses images, recall was 95.34% and precision was 94.02%.
This binary task uses a larger validation set than the identity metrics.

[Original E01/E02 report](results/metrics.json) · [E04c validation history](results/e04c_validation.csv)

All scores are internal validation estimates. Exact replication requires the private split.
Use a separate test set for deployment decisions and threshold calibration.
