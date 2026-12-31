# FeatFlow

**Visual recognition and retrieval, from training to deployment.**

*Learn. Match. Retrieve.*

FeatFlow is a Python toolkit for visual recognition and retrieval, developed by [AIPractix](https://aipractix.com). The project brings together deep metric learning, pretrained vision models, and deployment benchmarks.

**Developer preview** · The NumPy package compares embedding runs and ranks gallery items. Install the [training extra](#train-and-search) for image metric learning, validation, gallery search and ONNX export.

## Research and Experiments

We are interested in exploring practical questions in visual recognition and retrieval.

- How well do foundation models generalize to fine-grained recognition tasks?
- When does domain-specific training outperform pretrained representations?
- How much labeled data is required for effective adaptation?
- Can lightweight models approach the accuracy of larger foundation models?
- How does quantization affect embedding consistency and retrieval accuracy?

| Experiment | Question | Status |
| --- | --- | --- |
| [Eyewear verification](experiments/eyewear-verification/README.md) | How well can each model retrieve the same frame? | Recall@1 on 5,000 validation images · **80.88%** fine-tuned DINOv3 · **68.58%** ResNet50 · **12.48%** frozen CLS |
| Fashion visual retrieval | Can an image retrieve the same garment from another viewpoint? | Planned |
| Text-to-image retrieval | Can text retrieve the intended item from a gallery? | Planned |

**What changed during fine-tuning?** With the same 30-epoch schedule, DINOv3 reached
24.98% Recall@1 with default ArcFace centers and 73.48% with `proxy_init_std: 0.01`.
The 80-epoch run peaked at 80.88% on epoch 68. See the [training recipes and validation curves](experiments/eyewear-verification/E04.md).

![E04c training loss and validation Recall@1 over 80 epochs. Recall peaked at 80.88% at epoch 68.](experiments/eyewear-verification/results/e04c_training.svg)

See the [experiment index](experiments/README.md) for the protocol and contribution template.

## Quick start

Use Python 3.10 or later. From a fresh virtual environment, run

```bash
git clone https://github.com/aipractix/featflow.git
cd featflow
python -m pip install -e .
python examples/demo.py
featflow demo.npz
```

The demo asks a practical question. **If the embeddings barely change after export, will the model still retrieve the same items?**

In this synthetic example, four vectors sit close to a decision boundary. A small shift changes the nearest neighbor for two of them.

| Metric | Demo result |
| --- | ---: |
| Mean cosine similarity | 0.999999 |
| Top-1 agreement | 50% |
| Reference Recall@1 | 100% |
| Candidate Recall@1 | 50% |

The example illustrates a ranking change. It does not measure a specific model, runtime, or export format.

To run the same comparison with Bash, use `bash scripts/benchmark.sh demo.npz`.
For training, start with the [training scripts](#run-training-with-bash).

## Train and search

Install the optional training stack from the repository root. Choose a compatible
PyTorch and torchvision build for your hardware. The first example uses a tiny
CPU network and temporary synthetic images. It searches the gallery with one
of its own images to check the pipeline. Its scores are not a benchmark.

```bash
python -m pip install -e '.[train]'
python examples/train_cpu.py
```

| Recipe | Example input | Model |
| --- | --- | --- |
| configs/face.yaml | datasets/face/train/id001/1.jpg | IResNet18 with ArcFace |
| configs/face_partial_fc.yaml | datasets/face/train/id001/1.jpg | IResNet50 with sampled classes |
| configs/glasses.yaml | datasets/glasses/train/normal/id001/1.jpg | Pretrained ResNet50 with ArcFace and normal/smart classification |
| configs/product.yaml | datasets/product/train/sku001/1.jpg | ResNet18 with ArcFace and triplet loss |

Mirror the layout under `valid`. Reserve different identities for validation.
Use multiple images per identity and enough images for a full batch.
For glasses use both `normal` and `smart` groups. Pretrained weights may
require network access. Set `pretrained=false` to start from scratch.

### Proxy initialization

```yaml
loss: arcface
proxy_init_std: 0.01
```

Set a positive, finite standard deviation to sample class centers from a zero-mean
normal distribution. Omit the key or set it to `null` to preserve the loss implementation's
default. This applies to ArcFace, CosFace, ArcFace with triplet loss and their supported
Partial FC variants. Pure triplet loss has no centers. The option leaves the encoder and projection initialization unchanged.

The CLI accepts `proxy_init_std=0.01` after named options. Each run records the resolved value in
`config.yaml` and checkpoint configuration. A resume restores saved centers. Keep the setting
unchanged for new-format checkpoints. Older checkpoints lack this field and load with the default
unless you supply a known historical setting. The value cannot be inferred from trained weights.

### Run training with Bash

Run these commands from the repository root. Each launcher uses the matching
YAML recipe above. Choose the one that fits your dataset.

```bash
bash scripts/train.sh configs/face.yaml
bash scripts/train.sh configs/product.yaml
bash scripts/train.sh configs/glasses.yaml batch=32 epochs=30 schedule_epochs=30
```

For a custom recipe, pass the YAML file to the general training script.
Place options such as `--device cpu` or `--output` before any `key=value` overrides.

```bash
bash scripts/train.sh configs/face_partial_fc.yaml --output runs/partial_trial
```

After the glasses run, evaluate the best checkpoint and export it to ONNX.
If you changed the output directory, update `W` accordingly.

```bash
W=runs/glasses_r50/weights/best.pt
bash scripts/evaluate.sh "$W" datasets/glasses/valid
python -m pip install -e '.[train,onnx]'
bash scripts/export.sh "$W"
```

The exporter creates `runs/glasses_r50/export/model.onnx` and `model.json`.
Use `--output path/to/model.onnx` to choose a different destination.
See the [script guide](scripts/README.md) for interpreter and path settings.

<details>
<summary>Equivalent CLI commands for the glasses example</summary>

```bash
featflow train --config configs/glasses.yaml batch=32 epochs=30 schedule_epochs=30
W=runs/glasses_r50/weights/best.pt
featflow val --weights "$W" --data datasets/glasses/valid
featflow export --weights "$W" --output runs/glasses_r50/export/model.onnx
```

</details>

### Search and compare with the CLI

Build a gallery from the validation images. Supply your own query and reference
images for search and pairwise comparison.

```bash
W=runs/glasses_r50/weights/best.pt
featflow gallery --weights "$W" --data datasets/glasses/valid --output gallery.npz
featflow search --weights "$W" --gallery gallery.npz --image query.jpg --topk 5
featflow compare --weights "$W" --a query.jpg --b reference.jpg
```

Keep the query image out of the gallery. Rebuild the gallery after changing checkpoints.
To resume, repeat the training command with `--resume runs/glasses_r50/weights/last.pt`
before any key=value overrides. Only load trusted checkpoints.
ONNX verification compares model outputs on synthetic inputs. Evaluate retrieval
quality separately on held-out images.

### Python API

```python
from featflow.metric import MetricModel

model = MetricModel("runs/glasses_r50/weights/best.pt", device="auto")
vectors = model.embed(["query.jpg", "reference.jpg"])
print(model.predict("query.jpg"))
```

### Text-to-image search with external embeddings

Supply text and image vectors from the same aligned multimodal model.
FeatFlow provides cosine ranking. Bring your own encoders. Image-only ArcFace
checkpoints do not produce aligned text embeddings.

```python
import numpy as np
from featflow import retrieve

ids, scores = retrieve(np.load("text.npy"), np.load("images.npy"), k=5)
print(ids[0], scores[0])  # Gallery row numbers and scores for the first query
```

## Compare your own embeddings

Run both pipelines on the same images in the same order. For example, compare a PyTorch model with its ONNX export. Use two floating-point arrays of shape `(N, D)` and a label array of shape `(N,)`. Dequantize integer embeddings first.

```python
import numpy as np
from featflow import compare

reference = np.load("reference.npy")
candidate = np.load("candidate.npy")
labels = np.load("labels.npy")

results = compare(reference, candidate, labels)
print(results)

np.savez("runs.npz", reference=reference, candidate=candidate, labels=labels)
```

To print the same metrics as JSON from the command line, run

```bash
featflow runs.npz --batch-size 128
```

### How to read the metrics

| Metric | What it measures |
| --- | --- |
| Mean and minimum cosine similarity | How closely each candidate embedding matches its reference vector |
| Top-1 agreement | The fraction of queries that retrieve the same row in both runs |
| Recall@1 | The fraction of eligible queries whose nearest neighbor has the correct identity |

Each image queries every other image within its own run. Exact ties go to the earliest matching row. Identities with only one image remain in the gallery but are excluded from Recall@1. At least one identity needs two images.

Exact search takes quadratic time in the number of images. Reduce the batch size to lower peak memory use.

> If you plan to keep an existing gallery after a model upgrade, separately test new queries against old gallery embeddings. The current comparison evaluates each run against its own gallery.

## Applications

The project focuses on tasks where the definition of a match matters.

| Task | Example question |
| --- | --- |
| Visual search | Which catalog items look most like this photo? |
| Fine-grained recognition | Which frame model is this person wearing? |
| Instance verification | Are these two views of the same physical object? |
| Face verification | Does the probe match the enrolled identity? |
| Person re-identification | Which observations across cameras belong to the same person? |
| Image deduplication | Which images are near-duplicates despite cropping or compression? |
| Industrial inspection | Does the installed component match the reference part? |

## Roadmap

The goal is to compare pretrained features, fine-tuned backbones, and models trained from scratch under the same evaluation protocol.

```mermaid
flowchart TD
    A[Dataset and evaluation split] --> B[Frozen backbone]
    A --> C[Fine-tuning]
    A --> D[Training from scratch]
    B --> E[Recognition and retrieval evaluation]
    C --> E
    D --> E
    E --> F[Export and optimization]
    F --> G[Runtime benchmarks]
    G --> H[Compare with reference]
```

- [x] Compare aligned embeddings using cosine similarity and top-1 agreement
- [x] Evaluate leave-one-out Recall@1
- [x] Train image embeddings and check identity overlap
- [x] Export ONNX and verify output parity
- [x] Add dataset checks and identity-disjoint evaluation splits
- [x] Publish a ResNet and ArcFace training recipe
- [x] Compare frozen and fine-tuned DINOv3 features
- [ ] Evaluate global, patch-level, and multi-view matching
- [ ] Add Recall@K, mAP, and verification metrics at fixed false match rates
- [ ] Validate retrieval quality with ONNX Runtime
- [ ] Measure latency, throughput, memory, and accuracy after quantization
- [ ] Benchmark selected inference runtimes (e.g., OpenVINO, TensorRT, ncnn) on target hardware
- [ ] Explore multimodal retrieval, reranking, and knowledge distillation

## Development

Run the test suite from the repository root after installation.

```bash
python -m pip install -e '.[train,onnx,timm,dev]'
python -m pytest -q
```

Bug reports and reproducible experiments are welcome. Please include the command, environment, expected behavior, and observed result. Use synthetic examples when sharing private data would be inappropriate.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [upstream acknowledgments](NOTICE.md).

## About AIPractix

[AIPractix](https://aipractix.com) is an AI engineering company in Cần Thơ, Vietnam, specializing in face recognition, computer vision, and visual search.

[Website](https://aipractix.com) · [GitHub](https://github.com/aipractix) · [Contact](mailto:info@aipractix.com)
