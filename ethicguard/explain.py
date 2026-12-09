"""SHAP explanations for flagged alerts (KernelExplainer on the ensemble score).

Explanations are computed on the privatised features, so they are post-processing of the
DP release and add no privacy cost. Their cost is time, which is what we report.
"""
import time

import numpy as np

from . import config as C


def _plain(name, value):
    if name.startswith("email_text_pc"):
        return f"email-content component {name.split('pc')[1]} ({value:+.2f})"
    if name == C.SENTIMENT_FEATURE:
        return f"30-day email sentiment trend ({value * C.SLOPE_CLIP:+.4f} per day)"
    return f"{name.replace('_', ' ')} at {value * C.Z_CLIP:+.1f} SD from the user's 90-day baseline"


def explain(score_fn, Xtrain, Xalerts, names, seed):
    import shap
    rng = np.random.default_rng(seed)
    bg = shap.kmeans(Xtrain[rng.choice(len(Xtrain), min(len(Xtrain), 20000), replace=False)],
                     C.SHAP_BACKGROUND)
    ex = shap.KernelExplainer(score_fn, bg)
    reports, times = [], []
    for x in Xalerts[:C.SHAP_MAX_ALERTS]:
        t0 = time.perf_counter()
        sv = ex.shap_values(x[None, :], nsamples=C.SHAP_NSAMPLES, silent=True)[0]
        times.append(time.perf_counter() - t0)
        top = np.argsort(-np.abs(sv))[:5]
        reports.append({"base": float(ex.expected_value), "score": float(score_fn(x[None, :])[0]),
                        "efficiency_gap": float(abs(ex.expected_value + sv.sum() - score_fn(x[None, :])[0])),
                        "top5": [{"feature": names[i], "shap": float(sv[i]), "text": _plain(names[i], float(x[i]))}
                                 for i in top]})
    return reports, {"alerts_explained": len(times),
                     "seconds_per_alert_mean": float(np.mean(times)) if times else float("nan"),
                     "seconds_per_alert_max": float(np.max(times)) if times else float("nan"),
                     "max_efficiency_gap": max((r["efficiency_gap"] for r in reports), default=float("nan"))}
