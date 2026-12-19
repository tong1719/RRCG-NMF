import numpy as np
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import normalize

from factorization import EPS, early_nndsvdar, shared_extended


def affinity(code: np.ndarray, neighbours: int = 10) -> np.ndarray:
    representation = normalize(np.maximum(code, EPS), norm="l2", axis=1)
    k = min(neighbours, len(representation) - 1)
    distance = kneighbors_graph(
        representation, n_neighbors=k, mode="distance", include_self=False, n_jobs=1
    ).toarray()
    positive = distance[distance > 0]
    sigma = float(np.median(positive)) if positive.size else 1.0
    graph = np.exp(-(distance**2) / (2.0 * sigma * sigma + EPS)) * (distance > 0)
    graph = np.maximum(graph, graph.T)
    np.fill_diagonal(graph, 1.0)
    return graph


def consensus_graph(normalized, k, seed):
    x = np.hstack([v / np.sqrt(len(normalized)) for v in normalized])
    graphs = []
    for rank in (k, 2 * k, 3 * k):
        early = early_nndsvdar(x, rank, seed)[0]
        shared = shared_extended(normalized, rank, seed, early)[0]
        graphs.append(affinity(shared))
    return np.median(np.stack(graphs), axis=0)
