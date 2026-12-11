"""Step 4: results/*.json -> Tables II/III, DP parameters, epsilon sweep, significance tests.

    python -m ethicguard.make_tables --results results --out tables

No number in the paper is typed by hand: every table cell comes from this script.
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import ttest_rel

TABLE2 = [("1", "LSTM-UBA", "lstm_uba"), ("2", "Isolation Forest", "iforest"),
          ("3", "Text-only (BERT-ITD analogue)", "text_only"), ("4", "XGBoost-BA", "xgboost_ba"),
          ("5", "EthicGuard-NoPP (no DP)", "ethicguard_nopp"),
          ("6", "EthicGuard-NoXAI (record-level DP, no SHAP)", "ethicguard_noxai"),
          ("", "EthicGuard (record-level DP + SHAP)", "ethicguard_full_record"),
          ("", "EthicGuard (user-level DP + SHAP)", "ethicguard_full_user")]
TABLE3 = [("Structured logs only (24)", "struct_only_ensemble", "none"),
          ("+ email text (88) = NoPP", "ethicguard_nopp", "none"),
          ("+ record-level DP", "ethicguard_full_record", "record"),
          ("+ user-level DP (instead)", "ethicguard_full_user", "user")]
# Post-hoc (Dec 10) Isolation-Forest-only rows. Kept in separate lists so the pre-specified rows, their
# order and the Bonferroni m of the t-tests (computed from TABLE2 only) are unchanged.
TABLE2_POSTHOC = [("", "Post-hoc: Isolation Forest only, fused X (88), no DP", "iforest_only"),
                  ("", "Post-hoc: Isolation Forest only, structured S (24), no DP", "iforest_only_struct")]
TABLE3_POSTHOC = [("Post-hoc IF-only: structured logs only (24)", "iforest_only_struct", "none"),
                  ("Post-hoc IF-only: + email text (88)", "iforest_only", "none"),
                  ("Post-hoc IF-only: + record-level DP", "iforest_only_record", "record"),
                  ("Post-hoc IF-only: + user-level DP (instead)", "iforest_only_user", "user")]
METRICS = ["precision", "recall", "f1", "auc_roc", "fpr"]


def load(results):
    R = {}
    for p in glob.glob(os.path.join(results, "*", "seed*.json")):
        r = json.load(open(p))
        R.setdefault(r["config"], {})[r["seed"]] = r
    return R


def ms(vals, nd=3):
    v = np.array(vals, float)
    return f"{np.nanmean(v):.{nd}f} ± {np.nanstd(v, ddof=1) if len(v) > 1 else 0:.{nd}f}"


def col(R, cfg, m):
    return [R[cfg][s]["test"][m] for s in sorted(R[cfg])]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    R, meta = load(a.results), json.load(open(os.path.join(a.results, "run_meta.json")))
    L, J = [], {"meta": meta}
    if meta.get("preprocess_meta", {}).get("synthetic"):
        L += ["> **SYNTHETIC TEST FIXTURE — these numbers test the code and are NOT results.**", ""]
    c = meta["counts"]
    L += ["## Data and split", "",
          f"Chronological split by day: train to {meta['split_dates']['train_end']}, validation "
          f"{meta['split_dates']['val_start']}–{meta['split_dates']['val_end']}, test "
          f"{meta['split_dates']['test_start']}–{meta['split_dates']['test_end']}.", "",
          "| Split | User-days | Malicious user-days | Insiders present |", "|---|---:|---:|---:|"]
    for k in ["train", "val", "test"]:
        L.append(f"| {k} | {c[k]['user_days']:,} | {c[k]['malicious_user_days']} | {len(c[k]['insiders'])} |")
    L += ["", "## Table II — test set, mean ± std over seeds", "",
          "| # | Method | Precision | Recall | F1 | AUC-ROC | FPR | Insiders detected |",
          "|---|---|---|---|---|---|---|---|"]
    J["table2"] = {}
    for num, label, cfg in TABLE2:
        if cfg not in R:
            L.append(f"| {num} | {label} | not run | | | | | |")
            continue
        det = col(R, cfg, "insiders_detected")
        L.append(f"| {num} | {label} | " + " | ".join(ms(col(R, cfg, m), 4 if m == 'fpr' else 3) for m in METRICS)
                 + f" | {np.mean(det):.1f} / {R[cfg][min(R[cfg])]['test']['insiders_in_test']} |")
        J["table2"][cfg] = {m: col(R, cfg, m) for m in METRICS + ["insiders_detected"]}
    J["table2_posthoc"] = {}
    for num, label, cfg in TABLE2_POSTHOC:
        if cfg not in R:
            L.append(f"| {num} | {label} | not run | | | | | |")
            continue
        det = col(R, cfg, "insiders_detected")
        L.append(f"| {num} | {label} | " + " | ".join(ms(col(R, cfg, m), 4 if m == 'fpr' else 3) for m in METRICS)
                 + f" | {np.mean(det):.1f} / {R[cfg][min(R[cfg])]['test']['insiders_in_test']} |")
        J["table2_posthoc"][cfg] = {m: col(R, cfg, m) for m in METRICS + ["insiders_detected"]}
    L += ["", "## Table III — ablation (test set)", "",
          "| Configuration | F1 | AUC-ROC | FPR | Privacy guarantee |", "|---|---|---|---|---|"]
    for label, cfg, unit in TABLE3:
        if cfg not in R:
            continue
        g = "none" if unit == "none" else f"({meta['dp_' + unit]['epsilon']:g}, {meta['dp_' + unit]['delta']:g})-DP, {unit}-level"
        L.append(f"| {label} | {ms(col(R, cfg, 'f1'))} | {ms(col(R, cfg, 'auc_roc'))} | {ms(col(R, cfg, 'fpr'), 4)} | {g} |")
    if "ethicguard_full_record" in R:
        t = [R["ethicguard_full_record"][s]["info"].get("shap", {}).get("seconds_per_alert_mean", np.nan)
             for s in sorted(R["ethicguard_full_record"])]
        L.append(f"| + SHAP explanations | same as record-level row (detection unchanged) | | | cost: {np.nanmean(t):.2f} s per alert |")
    J["table3_posthoc"] = {}
    for label, cfg, unit in TABLE3_POSTHOC:
        if cfg not in R:
            continue
        g = "none" if unit == "none" else f"({meta['dp_' + unit]['epsilon']:g}, {meta['dp_' + unit]['delta']:g})-DP, {unit}-level"
        L.append(f"| {label} | {ms(col(R, cfg, 'f1'))} | {ms(col(R, cfg, 'auc_roc'))} | {ms(col(R, cfg, 'fpr'), 4)} | {g} |")
        J["table3_posthoc"][cfg] = {m: col(R, cfg, m) for m in ("f1", "auc_roc", "fpr")}
    L += ["", "## Differential-privacy parameters (Stage 2)", "",
          "| Unit | ε | δ | dim | T (days) | L2 sensitivity | σ (analytic GM, used) | σ (classic bound) |",
          "|---|---|---|---|---|---|---|---|"]
    for k in ["dp_record", "dp_user"]:
        p = meta[k]
        L.append(f"| {p['unit']} | {p['epsilon']:g} | {p['delta']:g} | {p['dim']} | {p['t_days'] or '—'} | "
                 f"{p['l2_sensitivity']:.2f} | {p['sigma_analytic']:.2f} | {p['sigma_classic']:.2f} |")
    L.append("\nEvery fused feature lies in [-1, 1] before noise.")
    sw = sorted((float(k), k) for k in meta["dp_sweep"])
    rows = [(e, f"sweep_eps_{e:g}") for e, _ in sw]
    if any(cfg in R for _, cfg in rows):
        L += ["", "## Privacy budget sweep (record-level, test F1)", "", "| ε | σ | F1 | AUC-ROC | FPR |", "|---|---|---|---|---|"]
        for (e, cfg), (_, key) in zip(rows, sw):
            if cfg in R:
                L.append(f"| {e:g} | {meta['dp_sweep'][key]['sigma_analytic']:.2f} | {ms(col(R, cfg, 'f1'))} | "
                         f"{ms(col(R, cfg, 'auc_roc'))} | {ms(col(R, cfg, 'fpr'), 4)} |")
        if "ethicguard_nopp" in R:
            L.append(f"| ∞ (no DP) | 0 | {ms(col(R, 'ethicguard_nopp', 'f1'))} | {ms(col(R, 'ethicguard_nopp', 'auc_roc'))} | "
                     f"{ms(col(R, 'ethicguard_nopp', 'fpr'), 4)} |")
    rows_ph = [(e, f"iforest_only_sweep_eps_{e:g}") for e, _ in sw]
    if any(cfg in R for _, cfg in rows_ph):
        L += ["", "## Privacy budget sweep — post-hoc Isolation Forest only (record-level, test F1)", "",
              "| ε | σ | F1 | AUC-ROC | FPR |", "|---|---|---|---|---|"]
        J["sweep_posthoc"] = {}
        for (e, cfg), (_, key) in zip(rows_ph, sw):
            if cfg in R:
                L.append(f"| {e:g} | {meta['dp_sweep'][key]['sigma_analytic']:.2f} | {ms(col(R, cfg, 'f1'))} | "
                         f"{ms(col(R, cfg, 'auc_roc'))} | {ms(col(R, cfg, 'fpr'), 4)} |")
                J["sweep_posthoc"][cfg] = {m: col(R, cfg, m) for m in ("f1", "auc_roc", "fpr")}
        if "iforest_only" in R:
            L.append(f"| ∞ (no DP) | 0 | {ms(col(R, 'iforest_only', 'f1'))} | {ms(col(R, 'iforest_only', 'auc_roc'))} | "
                     f"{ms(col(R, 'iforest_only', 'fpr'), 4)} |")
    ref = "ethicguard_full_record"
    comps = [cfg for _, _, cfg in TABLE2 if cfg in R and cfg != ref]
    if ref in R and comps:
        m = len(comps)
        L += ["", f"## Paired t-tests on test F1 vs EthicGuard (record-level DP), Bonferroni m = {m}", "",
              "| Comparison | mean ΔF1 (other − EthicGuard) | t | p | p × m (Bonferroni) |", "|---|---|---|---|---|"]
        J["tests"] = {}
        for cfg in comps:
            seeds = sorted(set(R[ref]) & set(R[cfg]))
            x = np.array([R[cfg][s]["test"]["f1"] for s in seeds]); r = np.array([R[ref][s]["test"]["f1"] for s in seeds])
            if len(seeds) < 2 or np.allclose(x - r, (x - r)[0]):
                L.append(f"| {cfg} | {np.mean(x - r):+.4f} | — | — | — (zero variance) |")
                continue
            t, p = ttest_rel(x, r)
            L.append(f"| {cfg} | {np.mean(x - r):+.4f} | {t:.2f} | {p:.4f} | {min(1.0, p * m):.4f} |")
            J["tests"][cfg] = {"delta": float(np.mean(x - r)), "t": float(t), "p": float(p), "p_bonf": min(1.0, p * m)}
    if "ethicguard_nopp" in R and ref in R:
        a_, b_ = np.mean(col(R, "ethicguard_nopp", "f1")), np.mean(col(R, ref, "f1"))
        L += ["", f"**Privacy cost (computed once, used everywhere):** mean test F1 {a_:.3f} (no DP) → {b_:.3f} "
              f"(record-level DP) = {a_ - b_:+.3f} absolute, {100 * (a_ - b_) / a_ if a_ else float('nan'):.1f}% relative."]
        J["privacy_cost"] = {"f1_nopp": a_, "f1_dp_record": b_, "abs": a_ - b_, "rel_pct": 100 * (a_ - b_) / a_ if a_ else None}
    if "iforest_only" in R and "iforest_only_record" in R:
        a_, b_ = np.mean(col(R, "iforest_only", "f1")), np.mean(col(R, "iforest_only_record", "f1"))
        L += ["", f"**Privacy cost, post-hoc Isolation-Forest-only detector:** mean test F1 {a_:.3f} (no DP) → {b_:.3f} "
              f"(record-level DP) = {a_ - b_:+.3f} absolute, {100 * (a_ - b_) / a_ if a_ else float('nan'):.1f}% relative."]
        J["privacy_cost_iforest_only_posthoc"] = {"f1_no_dp": a_, "f1_dp_record": b_, "abs": a_ - b_,
                                                  "rel_pct": 100 * (a_ - b_) / a_ if a_ else None}
    open(os.path.join(a.out, "tables.md"), "w").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(a.out, "tables.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
