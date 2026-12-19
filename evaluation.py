import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix


def evaluate(y, prediction, labeled):
    u = np.ones(y.size, dtype=bool)
    u[labeled] = False
    if not u.any():
        raise ValueError("Evaluation requires unlabeled samples.")
    counts = contingency_matrix(y, prediction)
    rows, cols = linear_sum_assignment(-counts)
    return {
        "ACC": np.mean(y == prediction),
        "NMI": normalized_mutual_info_score(y, prediction),
        "ARI": adjusted_rand_score(y, prediction),
        "Macro-F1": f1_score(y, prediction, average="macro"),
        "matched_ACC": counts[rows, cols].sum() / y.size,
        "uACC": np.mean(y[u] == prediction[u]),
        "uNMI": normalized_mutual_info_score(y[u], prediction[u]),
        "uARI": adjusted_rand_score(y[u], prediction[u]),
    }
