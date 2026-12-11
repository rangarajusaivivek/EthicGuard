"""Step 3: every configuration x every seed -> results/<config>/seed<k>.json.

    python -m ethicguard.run_experiments --work work --out results
"""
import argparse
import json
import os
import platform
import time

import numpy as np

from . import config as C
from . import dp, evaluate, explain, features, models


def run_ensemble(B, X, seed, sigma, shap_out=None, iforest_only=False):
    """Stage 3 on (optionally privatised) X. iforest_only=True is the post-hoc Isolation-Forest-only
    detector: no SMOTE, no MLP, w = 1; same privatisation, threshold rule, metrics and seed-file
    format as the ensemble. SHAP is not available on that path."""
    y, split = B["df"]["label"].values, B["split"]
    tr, va, te = split == 0, split == 1, split == 2
    rng = np.random.default_rng(10_000 + seed)
    Xp = dp.privatize(X, sigma, rng) if sigma else X
    s_if, if_fn = models.iforest(Xp[tr], Xp, seed)
    if iforest_only:
        if shap_out is not None:
            raise ValueError("SHAP is not wired for iforest_only configs")
        score = s_if
        tau = models.threshold(score[va], y[va])
        return score, tau, {"ensemble_weight_iforest": 1.0,
                            "weight_selection": {"fixed": True, "reason": "iforest_only (post-hoc)"},
                            "smote": {"applied": False, "reason": "iforest_only: no supervised component"},
                            "sigma": sigma, "iforest_only": True}
    Xs, ys, sm = models.smote(Xp[tr], y[tr], seed)
    p_clf, clf_fn = models.mlp(Xs, ys, Xp, seed)
    w, winfo = models.choose_weight(s_if[va], p_clf[va], y[va])
    score = w * s_if + (1 - w) * p_clf
    tau = models.threshold(score[va], y[va])
    info = {"ensemble_weight_iforest": w, "weight_selection": winfo, "smote": sm, "sigma": sigma}
    if shap_out is not None:
        flagged = np.where(te & (score > tau))[0]
        flagged = flagged[np.argsort(-score[flagged])]
        fn = lambda A: w * if_fn(A) + (1 - w) * clf_fn(A)
        names = B["names"][:X.shape[1]]
        reports, timing = explain.explain(fn, Xp[tr], Xp[flagged], names, seed)
        info["shap"] = timing
        for r, i in zip(reports, flagged):
            r.update(user=str(B["df"]["user"].values[i]), day=str(B["df"]["day"].values[i])[:10],
                     label=int(y[i]))
        with open(shap_out, "w") as f:
            json.dump(reports, f, indent=1)
    return score, tau, info


def run_supervised(B, X, seed, kind):
    y, split = B["df"]["label"].values, B["split"]
    tr, va = split == 0, split == 1
    Xs, ys, sm = models.smote(X[tr], y[tr], seed)
    score = models.xgb(Xs, ys, X, seed) if kind == "xgb" else models.mlp(Xs, ys, X, seed)[0]
    return score, models.threshold(score[va], y[va]), {"smote": sm}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=",".join(map(str, C.SEEDS)))
    ap.add_argument("--only", default="", help="comma list of configs to run")
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",")]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    B = features.build(a.work)
    y, split = B["df"]["label"].values, B["split"]
    users = B["df"]["user"].values
    te = split == 2
    counts = {n: {"user_days": int((split == k).sum()), "malicious_user_days": int(y[split == k].sum()),
                  "insiders": sorted(set(users[(split == k) & (y == 1)]))} for k, n in enumerate(["train", "val", "test"])}
    print(json.dumps(counts, indent=1), flush=True)
    if counts["test"]["malicious_user_days"] == 0:
        raise SystemExit("No malicious user-days in the chronological test split: nothing can be evaluated.")
    t_days = int(B["df"]["day"].nunique())
    d = C.FUSED_DIM
    P_rec = dp.params(C.EPSILON, C.DELTA, d, "record")
    P_usr = dp.params(C.EPSILON, C.DELTA, d, "user", t_days)
    sweep = {e: dp.params(e, C.DELTA, d, "record") for e in C.EPSILON_SWEEP}
    meta = {"split_dates": B["dates"], "counts": counts, "observation_days": t_days,
            "pca_explained_variance_64": B["pca_explained_variance"],
            "user_days_with_email": int(B["has_email"].sum()),
            "dp_record": P_rec, "dp_user": P_usr, "dp_sweep": {str(k): v for k, v in sweep.items()},
            "seeds": seeds, "python": platform.python_version()}
    try:
        import sklearn, torch, xgboost, shap
        meta["versions"] = {"sklearn": sklearn.__version__, "torch": torch.__version__,
                            "xgboost": xgboost.__version__, "shap": shap.__version__,
                            "cuda": torch.cuda.is_available()}
    except Exception:
        pass
    for f in ["preprocess_meta.json", "embed_meta.json"]:
        p = os.path.join(a.work, f)
        if os.path.exists(p):
            meta[f.replace(".json", "")] = json.load(open(p))
    with open(os.path.join(a.out, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)

    X, S, E = B["X"], B["S"], B["E"]
    cfgs = {
        "lstm_uba": lambda s: (lambda sc: (sc, models.threshold(sc[split == 1], y[split == 1]), {}))(
            models.lstm(S, users, split == 0, y, s)),
        "iforest": lambda s: (lambda sc: (sc, models.threshold(sc[split == 1], y[split == 1]), {}))(
            models.iforest(S[split == 0], S, s)[0]),
        # Text-only baseline (BERT-ITD analogue): MLP on the 64 PCA text scores, i.e. the T block
        # of the fused features X[:, N_STRUCT:] that EthicGuard itself uses, with SMOTE on training
        # rows. Not the raw 768-dim embeddings E: SMOTE + torch copies of E exceed Colab's 12.7 GB.
        "text_only": lambda s: run_supervised(B, X[:, C.N_STRUCT:], s, "mlp"),
        "xgboost_ba": lambda s: run_supervised(B, S, s, "xgb"),
        "struct_only_ensemble": lambda s: run_ensemble(B, S, s, None),
        "ethicguard_nopp": lambda s: run_ensemble(B, X, s, None),
        "ethicguard_noxai": lambda s: run_ensemble(B, X, s, P_rec["sigma_analytic"]),
        "ethicguard_full_record": lambda s: run_ensemble(
            B, X, s, P_rec["sigma_analytic"], os.path.join(a.out, f"shap_alerts_seed{s}.json")),
        "ethicguard_full_user": lambda s: run_ensemble(B, X, s, P_usr["sigma_analytic"]),
    }
    for e, P in sweep.items():
        cfgs[f"sweep_eps_{e:g}"] = (lambda sig: (lambda s: run_ensemble(B, X, s, sig)))(P["sigma_analytic"])
    # Post-hoc (Dec 10): Isolation-Forest-only detector, added after the fused ensemble's supervised
    # MLP was found to invert on the test scenarios. Existing configs above are unchanged.
    cfgs["iforest_only"] = lambda s: run_ensemble(B, X, s, None, iforest_only=True)
    cfgs["iforest_only_struct"] = lambda s: run_ensemble(B, S, s, None, iforest_only=True)
    cfgs["iforest_only_record"] = lambda s: run_ensemble(B, X, s, P_rec["sigma_analytic"], iforest_only=True)
    cfgs["iforest_only_user"] = lambda s: run_ensemble(B, X, s, P_usr["sigma_analytic"], iforest_only=True)
    for e, P in sweep.items():
        cfgs[f"iforest_only_sweep_eps_{e:g}"] = (lambda sig: (lambda s: run_ensemble(B, X, s, sig, iforest_only=True)))(
            P["sigma_analytic"])
    only = [c for c in a.only.split(",") if c]
    for name, fn in cfgs.items():
        if only and name not in only:
            continue
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
        for s in seeds:
            dst = os.path.join(a.out, name, f"seed{s}.json")
            if os.path.exists(dst):
                continue  # resumable
            t1 = time.time()
            score, tau, info = fn(s)
            res = {"config": name, "seed": s, "test": evaluate.metrics(y[te], score[te], tau, users[te]),
                   "val": evaluate.metrics(y[split == 1], score[split == 1], tau), "info": info,
                   "seconds": round(time.time() - t1, 1)}
            with open(dst, "w") as f:
                json.dump(res, f, indent=1, default=float)
            m = res["test"]
            print(f"[{time.time()-t0:7.0f}s] {name:26s} seed {s}: F1 {m['f1']:.3f} AUC {m['auc_roc']:.3f} "
                  f"FPR {m['fpr']:.4f}", flush=True)


if __name__ == "__main__":
    main()
