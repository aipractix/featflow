"""Cosine search for embeddings in a shared space."""
import numpy as np


def _normalize(rows):
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or not rows.size or not np.isfinite(rows).all():
        raise ValueError("Expected a nonempty finite matrix")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if (norms == 0).any() or not np.isfinite(norms).all():
        raise ValueError("Invalid embedding norm")
    return rows / norms


def retrieve(queries, gallery, *, k=5, batch_size=128):
    """Return gallery row indices and scores, breaking ties by input order."""
    q, g = _normalize(queries), _normalize(gallery)
    if q.shape[1] != g.shape[1]:
        raise ValueError("Embedding dimensions must match")
    for value in (k, batch_size):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("k and batch_size must be positive integers")
    indices, scores = [], []
    for start in range(0, len(q), batch_size):
        sim = np.clip(q[start:start + batch_size] @ g.T, -1, 1)
        order = np.argsort(-sim, axis=1, kind="stable")[:, :k]
        indices.append(order)
        scores.append(np.take_along_axis(sim, order, axis=1))
    return np.vstack(indices), np.vstack(scores)
