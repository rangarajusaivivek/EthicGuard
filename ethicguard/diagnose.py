"""Diagnose the fused-ensemble inversion (read-only: never touches results/).

    python -m ethicguard.diagnose --work work --results results --out diag --seed 0

Re-fits, for one seed and exactly as run_experiments.run_ensemble does with no DP, the
Isolation Forest, the SMOTE+MLP and their validation-chosen ensemble on the fused X (88) and on
the structured S (24), and reports AUC-ROC on validation and test: overall, per insider, and
for each malicious test day the MLP's score percentile among benign test days, also with the
text block or the structured block zeroed. It then re-fits MLP variants on X: no SMOTE, SMOTE
capped at 10x the positives, text block only, structured block only, and a balanced logistic
regression. Pass --struct-only to skip everything that needs the embeddings.
"""
import argparse
import json
import os
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C
from . import features, models

N_S = C.N_STRUCT


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def report(name, score, y, split, users):
    out = {}
    for k, sp in ((1, "val"), (2, "test")):
        m = split == k
        yy, ss, uu = y[m], score[m], users[m]
        r = {"auc": auc(yy, ss), "ap": float(average_precision_score(yy, ss)) if yy.sum() else float("nan"),
             "per_insider_auc": {}}
        for u in sorted(set(uu[yy == 1])):
            keep = (yy == 0) | (uu == u)
            r["per_insider_auc"][u] = {"auc": auc(yy[keep], ss[keep]), "days": int(((uu == u) & (yy == 1)).sum())}
        out[sp] = r
    v, t = out["val"], out["test"]
    ins = "; ".join(f"{u} {d['auc']:.3f} ({d['days']}d)" for u, d in t["per_insider_auc"].items())
    insv = "; ".join(f"{u} {d['auc']:.3f} ({d['days']}d)" for u, d in v["per_insider_auc"].items())
    print(f"  {name:34s} val AUC {v['auc']:.3f} [{insv}] | test AUC {t['auc']:.3f} [{ins}]", flush=True)
    return out


def smote_capped(X, y, seed, mult=10):
    from imblearn.over_sampling import SMOTE
    npos = int(y.sum())
    return SMOTE(sampling_strategy={1: npos * mult}, k_neighbors=min(5, npos - 1), random_state=seed).fit_resample(X, y)


def percentile_among_benign(score, y, split, users):
    te = split == 2
    ben = np.sort(score[te & (y == 0)])
    rows = np.flatnonzero(te & (y == 1))
    return {f"{users[i]}#{n}": float(np.searchsorted(ben, score[i]) / len(ben)) for n, i in enumerate(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--struct-only", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0, seed, D = time.time(), a.seed, {}
    if a.results:
        D["saved_weights"] = {}
        for cfg in ("ethicguard_nopp", "struct_only_ensemble"):
            w = {}
            for s in C.SEEDS:
                p = os.path.join(a.results, cfg, f"seed{s}.json")
                if os.path.exists(p):
                    r = json.load(open(p))
                    w[s] = {"w_iforest": r["info"]["ensemble_weight_iforest"], "test_auc": r["test"]["auc_roc"],
                            "val_auc": r["val"]["auc_roc"]}
            D["saved_weights"][cfg] = w
            print(cfg, {s: (v["w_iforest"], round(v["test_auc"], 3)) for s, v in w.items()})
    B = features.build(a.work)
    y, split, users = B["df"]["label"].values, B["split"], B["df"]["user"].values
    tr, va = split == 0, split == 1
    X, S = B["X"], B["S"]
    print(f"[{time.time()-t0:5.0f}s] build done; email user-days {int(B['has_email'].sum())}", flush=True)
    inputs = [("S", S)] if a.struct_only else [("S", S), ("X", X)]
    for name, Z in inputs:
        print(f"== ensemble components on {name} ({Z.shape[1]} dims), seed {seed}", flush=True)
        s_if, _ = models.iforest(Z[tr], Z, seed)
        Zs, ys, sm = models.smote(Z[tr], y[tr], seed)
        p_clf, clf_fn = models.mlp(Zs, ys, Z, seed)
        w, winfo = models.choose_weight(s_if[va], p_clf[va], y[va])
        ens = w * s_if + (1 - w) * p_clf
        R = {"w_iforest": w, "smote": sm,
             "iforest": report(f"{name}: Isolation Forest alone", s_if, y, split, users),
             "mlp": report(f"{name}: MLP alone (SMOTE {sm.get('positives_after')})", p_clf, y, split, users),
             "ensemble": report(f"{name}: ensemble (w_iforest={w})", ens, y, split, users)}
        R["mlp_test_day_percentiles"] = percentile_among_benign(p_clf, y, split, users)
        if name == "X":
            Zt = Z.copy(); Zt[:, N_S:] = 0.0
            Zx = Z.copy(); Zx[:, :N_S] = 0.0
            R["mlp_text_zeroed"] = report("X: same MLP, text block zeroed", clf_fn(Zt), y, split, users)
            R["mlp_struct_zeroed"] = report("X: same MLP, struct block zeroed", clf_fn(Zx), y, split, users)
            R["mlp_text_zeroed_test_day_percentiles"] = percentile_among_benign(clf_fn(Zt), y, split, users)
            R["mlp_struct_zeroed_test_day_percentiles"] = percentile_among_benign(clf_fn(Zx), y, split, users)
            del Zt, Zx
            print("== MLP variants on X", flush=True)
            R["variants"] = {}
            R["variants"]["no_smote"] = report("X: MLP, no SMOTE", models.mlp(Z[tr], y[tr], Z, seed)[0], y, split, users)
            Xc, yc = smote_capped(Z[tr], y[tr], seed)
            R["variants"]["smote_capped_10x"] = report(f"X: MLP, SMOTE capped ({int(yc.sum())})",
                                                       models.mlp(Xc, yc, Z, seed)[0], y, split, users)
            del Xc, yc
            for nm, cols in (("text_block_only", slice(N_S, None)), ("struct_block_only", slice(0, N_S))):
                Zb, yb, _ = models.smote(np.ascontiguousarray(Z[tr][:, cols]), y[tr], seed)
                R["variants"][nm] = report(f"X: MLP on {nm.replace('_', ' ')}",
                                           models.mlp(Zb, yb, np.ascontiguousarray(Z[:, cols]), seed)[0], y, split, users)
                del Zb, yb
            lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Z[tr], y[tr])
            R["variants"]["logreg_balanced"] = report("X: logistic regression (balanced)", lr.decision_function(Z), y, split, users)
            coef = lr.coef_[0]
            R["logreg_abs_coef_mass"] = {"struct": float(np.abs(coef[:N_S]).sum()), "text": float(np.abs(coef[N_S:]).sum())}
        D[name] = R
    with open(os.path.join(a.out, f"diagnose_seed{seed}.json"), "w") as f:
        json.dump(D, f, indent=1, default=float)
    print(f"[{time.time()-t0:5.0f}s] wrote {os.path.join(a.out, f'diagnose_seed{seed}.json')}")


if __name__ == "__main__":
    main()
