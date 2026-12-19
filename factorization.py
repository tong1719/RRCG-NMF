import numpy as np
from sklearn.decomposition._nmf import _initialize_nmf

EPS = 1e-12
PLATEAU = 5e-4


def nmf_objective(xt: np.ndarray, basis: np.ndarray, code: np.ndarray, norm_x2: float) -> float:
    cross = basis.T @ xt
    gram_b = basis.T @ basis
    gram_h = code @ code.T
    return float(max(norm_x2 - 2.0 * np.sum(cross * code) + np.sum(gram_b * gram_h.T), 0.0))


def early_nndsvdar(x: np.ndarray, rank: int, seed: int):
    code_samples, components = _initialize_nmf(
        np.maximum(x, EPS), rank, init="nndsvdar", random_state=seed
    )
    basis = np.maximum(components.T, EPS)
    code = np.maximum(code_samples.T, EPS)
    xt = x.T
    norm_x2 = float(np.linalg.norm(xt, "fro") ** 2)
    iterations, objectives, stopped = [], [], False
    for iteration in range(1, 3001):
        code *= (basis.T @ xt) / np.maximum((basis.T @ basis) @ code, EPS)
        basis *= (xt @ code.T) / np.maximum(basis @ (code @ code.T), EPS)
        scale = np.maximum(np.linalg.norm(basis, axis=0), EPS)
        basis /= scale[None, :]
        code *= scale[:, None]
        if iteration % 10 == 0:
            iterations.append(iteration)
            objectives.append(nmf_objective(xt, basis, code, norm_x2))
            if iteration >= 600 and len(objectives) >= 6:
                decrease = (objectives[-6] - objectives[-1]) / max(abs(objectives[-6]), EPS)
                if decrease <= PLATEAU:
                    stopped = True
                    break
    return code.T, basis, iterations, objectives, stopped


def shared_objective(views, code, bases, weights, norms):
    gram_h = code.T @ code
    total = 0.0
    for x, basis, weight, norm_x2 in zip(views, bases, weights, norms):
        cross = code.T @ x
        gram_b = basis @ basis.T
        total += weight * max(
            norm_x2 - 2.0 * np.sum(cross * basis) + np.sum(gram_h * gram_b.T),
            0.0,
        )
    return float(total)


def shared_extended(views, rank, seed, init_code):
    rng = np.random.default_rng(seed)
    code = np.maximum(init_code.copy(), EPS)
    bases = [np.maximum(rng.random((rank, x.shape[1])), EPS) for x in views]
    weights = [1.0 / (np.linalg.norm(x, "fro") ** 2 + EPS) for x in views]
    norms = [float(np.linalg.norm(x, "fro") ** 2) for x in views]
    iterations, objectives, stopped = [], [], False
    for iteration in range(1, 2001):
        for index, x in enumerate(views):
            basis = bases[index]
            basis *= (code.T @ x) / np.maximum((code.T @ code) @ basis, EPS)
            bases[index] = np.maximum(basis, EPS)
        numerator = np.zeros_like(code)
        denominator = np.zeros_like(code)
        for weight, x, basis in zip(weights, views, bases):
            numerator += weight * (x @ basis.T)
            denominator += weight * (code @ (basis @ basis.T))
        code *= numerator / np.maximum(denominator, EPS)
        code = np.maximum(code, EPS)
        scale = np.maximum(code.sum(axis=0, keepdims=True), EPS)
        code /= scale
        for index in range(len(bases)):
            bases[index] *= scale.T
        if iteration % 10 == 0:
            iterations.append(iteration)
            objectives.append(shared_objective(views, code, bases, weights, norms))
            if iteration >= 500 and len(objectives) >= 6:
                decrease = (objectives[-6] - objectives[-1]) / max(abs(objectives[-6]), EPS)
                if decrease <= PLATEAU:
                    stopped = True
                    break
    return code, bases, iterations, objectives, stopped
