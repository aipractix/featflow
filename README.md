# FeatFlow

**Visual Recognition and Retrieval, from Training to Deployment.**

FeatFlow is an open-source framework for building, evaluating,
optimizing and deploying visual recognition and retrieval models.

It brings together deep metric learning, foundation models and
efficient deployment in a unified workflow.

Developed by [AIPractix](https://aipractix.com).

## Try it

Use Python 3.10+ in a virtual environment. From the repository root, run

```bash
python -m pip install -e .
python examples/demo.py
featflow demo.npz
```

The demo places four synthetic vectors close to a decision boundary. Mean cosine similarity stays near 0.999999, yet two queries change their nearest neighbor. Recall@1 falls from 100% to 50%. This illustrates how a small shift can affect ranking. It is a constructed example, not a measurement of any particular runtime.

## Compare your own models

Run both pipelines on the same ordered image list. Save their outputs as floating-point matrices of shape (N, D), with one integer or string identity per row. Dequantize integer outputs first.

```python
import numpy as np
from featflow import compare

# Each file uses the same sample order.
a = np.load("pytorch.npy")
b = np.load("onnx.npy")
labels = np.load("labels.npy")
print(compare(a, b, labels))
np.savez("runs.npz", reference=a, candidate=b, labels=labels)
```

Run `featflow runs.npz --batch-size 128` to get JSON. Keep private embeddings out of version control.

| Metric | Interpretation |
| --- | --- |
| Mean and minimum cosine | Agreement between corresponding normalized embeddings |
| Top-1 agreement | Fraction of all queries retrieving the same row in both runs |
| Recall@1 | Fraction of eligible queries retrieving a matching identity within each run |

Each row queries the remaining rows. Ties select the earliest row. Singleton identities remain in the gallery but are excluded from Recall@1. Exact search takes quadratic time in the number of samples. Batching limits score memory. For deployments retaining an old gallery, evaluate cross-version retrieval separately.

## Roadmap

1. Add a reproducible PyTorch training recipe for visual product retrieval.
2. Export to ONNX and compare outputs using ONNX Runtime.
3. Benchmark mobile inference with ncnn, including preprocessing and latency.
4. Extend recipes to instance matching and person re-identification.

## Development

Run `python -m unittest discover -s tests`. The package and CLI are under development. A distribution license has yet to be selected.

Maintained by [AIPractix](https://aipractix.com).
