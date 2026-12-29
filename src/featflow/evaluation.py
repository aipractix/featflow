import numpy as np


def _normalize(matrix):
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty matrix")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any() or not np.isfinite(norms).all():
        raise ValueError("Invalid embedding norm")
    return x / norms


def compare(reference, candidate, labels, *, batch_size=256):
    """Compare aligned embeddings by cosine and leave-one-out retrieval."""
    a, b = map(_normalize, (reference, candidate))
    n = len(a)
    y = np.asarray(labels)
    if a.shape != b.shape or y.shape != (n,) or batch_size < 1:
        raise ValueError("Check matrix alignment, labels and batch size")
    _, ids, counts = np.unique(y, return_inverse=True, return_counts=True)
    eligible = counts[ids] > 1
    if not eligible.any():
        raise ValueError("Need at least one repeated identity")

    def nearest(x):
        result = np.empty(n, dtype=int)
        for start in range(0, n, batch_size):
            rows = np.arange(start, min(start + batch_size, n))
            scores = x[rows] @ x.T
            scores[np.arange(len(rows)), rows] = -np.inf
            result[rows] = scores.argmax(axis=1)
        return result

    left, right = nearest(a), nearest(b)
    similarity = np.clip((a * b).sum(axis=1), -1, 1)
    return {
        "samples": n,
        "eligible_queries": int(eligible.sum()),
        "mean_cosine": float(similarity.mean()),
        "min_cosine": float(similarity.min()),
        "top1_agreement": float((left == right).mean()),
        "reference_recall_at_1": float((ids[left] == ids)[eligible].mean()),
        "candidate_recall_at_1": float((ids[right] == ids)[eligible].mean()),
    }
