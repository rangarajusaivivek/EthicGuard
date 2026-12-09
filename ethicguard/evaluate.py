import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def metrics(y, score, tau, users=None):
    pred = score > tau
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    out = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
           "fpr": fp / (fp + tn) if fp + tn else 0.0,
           "auc_roc": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan"),
           "avg_precision": float(average_precision_score(y, score)) if y.sum() else float("nan"),
           "tp": tp, "fp": fp, "fn": fn, "tn": tn, "tau": tau, "n_pos": int(y.sum()), "n": int(len(y))}
    if users is not None:
        ins = sorted(set(users[y == 1]))
        out["insiders_in_test"] = len(ins)
        out["insiders_detected"] = sum(1 for u in ins if (pred & (y == 1) & (users == u)).any())
    return out
