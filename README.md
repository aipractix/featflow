# FeatFlow

**Visual recognition and retrieval, from training to deployment.**

*Learn. Match. Retrieve.*

FeatFlow is a Python toolkit for visual recognition and retrieval, developed by [AIPractix](https://aipractix.com). The project brings together deep metric learning, pretrained vision models, and deployment benchmarks.

**Developer preview** · The current release compares embeddings from two model runs. Training, fine-tuning, and model export are on the [roadmap](#roadmap).

## Research and Experiments

We are interested in exploring practical questions in visual recognition and retrieval.

- How well do foundation models generalize to fine-grained recognition tasks?
- When does domain-specific training outperform pretrained representations?
- How much labeled data is required for effective adaptation?
- Can lightweight models approach the accuracy of larger foundation models?
- How does quantization affect embedding consistency and retrieval accuracy?

Experimental results, training recipes, and reproducible benchmarks will be published as they become available.

### First planned experiment — Eyewear verification

Can a model recognize the same pair of glasses across viewpoints while distinguishing similar frames worn by the same person?

We plan to compare a ResNet50 baseline, frozen DINOv3 features, and DINOv3 fine-tuned with ArcFace. We will hold out frame identities, report false matches and false rejections by scenario, and measure inference latency on the same hardware.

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
- [ ] Add dataset checks and identity-disjoint evaluation splits
- [ ] Publish a reproducible ResNet and ArcFace training recipe
- [ ] Compare frozen and fine-tuned DINOv3 features
- [ ] Evaluate global, patch-level, and multi-view matching
- [ ] Add Recall@K, mAP, and verification metrics at fixed false match rates
- [ ] Export to ONNX and validate retrieval quality with ONNX Runtime
- [ ] Measure latency, throughput, memory, and accuracy after quantization
- [ ] Benchmark selected inference runtimes (e.g., OpenVINO, TensorRT, ncnn) on target hardware
- [ ] Explore multimodal retrieval, reranking, and knowledge distillation

## Development

Run the test suite from the repository root after installation.

```bash
python -m unittest discover -s tests
```

Bug reports and reproducible experiments are welcome. Please include the command, environment, expected behavior, and observed result. Use synthetic examples when sharing private data would be inappropriate.

## License

A distribution license has not yet been selected.

## About AIPractix

[AIPractix](https://aipractix.com) is an AI engineering company in Cần Thơ, Vietnam, specializing in face recognition, computer vision, and visual search.

[Website](https://aipractix.com) · [GitHub](https://github.com/aipractix) · [Contact](mailto:info@aipractix.com)
