import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from factorization import EPS
from graph_learning import consensus_graph


def propagate(graph, labelled, codes, classes, steps=200):
    targets = np.zeros((graph.shape[0], classes))
    targets[labelled, codes] = 1.0
    transition = graph / np.maximum(graph.sum(axis=1, keepdims=True), EPS)
    scores = targets.copy()
    for _ in range(steps):
        scores = transition @ scores
        scores[labelled] = targets[labelled]
    return scores


def rrcg_nmf(views, labeled_indices, labeled_classes, seed=0):
    """Predict all rows using integer labels covering every class."""
    ids = np.asarray(labeled_indices)
    labels = np.asarray(labeled_classes)
    if (ids.ndim != 1 or ids.size == 0 or ids.shape != labels.shape
            or ids.dtype.kind not in "iu" or labels.dtype.kind not in "iu"):
        raise ValueError("Expected two nonempty integer vectors of equal length.")
    if np.unique(ids).size != ids.size:
        raise ValueError("Each labeled index must occur only once.")
    classes, codes = np.unique(labels, return_inverse=True)
    k = len(classes)
    normalized = []
    for view in views:
        if np.iscomplexobj(view):
            raise ValueError("Views must be real-valued.")
        v = np.asarray(view, dtype=np.float64)
        if v.ndim != 2 or not min(v.shape) or not np.isfinite(v).all():
            raise ValueError("Each view must be a nonempty finite matrix.")
        if normalized and v.shape[0] != normalized[0].shape[0]:
            raise ValueError("All views must have the same number of samples.")
        normalized.append(normalize(np.maximum(v, 0.0), norm="l2", axis=1))
    if not normalized:
        raise ValueError("At least one view is required.")
    n = normalized[0].shape[0]
    if ids.min() < 0 or ids.max() >= n:
        raise ValueError("Labeled index out of bounds.")
    if 3 * k > min(n, sum(v.shape[1] for v in normalized)):
        raise ValueError("NNDSVDAR requires at least 3K rows and 3K total features.")

    with threadpool_limits(limits=1):
        consensus = consensus_graph(normalized, k, seed)
        scores = propagate(consensus, ids, codes, k)
    return classes[scores.argmax(axis=1)]
