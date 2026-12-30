"""Threshold optimization and average precision, solely on supplied validation scores."""
import numpy as np

def score_curve(y, s):
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if len(y) != len(s) or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Nonempty binary targets and matching scores required")
    if not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
        raise ValueError("Expected finite probabilities in [0,1]")
    if not 0 < y.sum() < len(y):
        raise ValueError("Both genuine and fake annotated frames required")
    order = np.argsort(-s, kind="stable")
    scores, labels = s[order], y[order]
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores)-1]
    tp = np.cumsum(labels)[ends]
    fp = ends + 1 - tp
    recall = tp / y.sum()
    precision = tp / (tp + fp)
    f1 = 2 * tp / (y.sum() + tp + fp)
    ap = float(np.sum(np.diff(np.r_[0., recall]) * precision))
    # Scores descend: first tied optimum is the most conservative threshold.
    k = int(np.argmax(f1))
    return {"threshold": float(scores[ends[k]]), "best_f1": float(f1[k]),
            "average_precision": ap, "positive_prevalence": float(y.mean())}
