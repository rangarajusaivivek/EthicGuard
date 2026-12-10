"""Rebuild ONLY labels.parquet (and the label counts in preprocess_meta.json) from the
answer key, without re-running preprocess. Takes seconds.

    python -m ethicguard.relabel --answers data/answers --work work

The previous labels are kept once as work/labels_before_relabel.parquet, and every changed
(user, day) is printed with its split, so the change can be audited. Exits non-zero if a
validation or test label changes, unless --allow-eval-change is given.
"""
import argparse
import json
import os
import shutil
from datetime import datetime, timezone

import pandas as pd

from . import cert
from .features import chronological_split


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--release", default="6.2")
    ap.add_argument("--allow-eval-change", action="store_true")
    a = ap.parse_args(argv)
    lab_path = os.path.join(a.work, "labels.parquet")
    meta_path = os.path.join(a.work, "preprocess_meta.json")
    keys = pd.read_parquet(os.path.join(a.work, "struct_counts.parquet"), columns=["user", "day"])
    keys["day"] = pd.to_datetime(keys["day"])
    split, dates = chronological_split(keys.sort_values(["user", "day"]).reset_index(drop=True))
    days = sorted(keys["day"].unique())
    val0, test0 = pd.Timestamp(dates["val_start"]), pd.Timestamp(dates["test_start"])
    name = lambda d: "train" if d < val0 else ("val" if d < test0 else "test")

    new, ins, audit = cert.labels(a.answers, a.release)
    old = pd.read_parquet(lab_path) if os.path.exists(lab_path) else new.iloc[0:0]
    old["day"] = pd.to_datetime(old["day"])
    k = lambda df: set(zip(df["user"], pd.to_datetime(df["day"])))
    present = k(keys)
    added, removed = sorted(k(new) - k(old)), sorted(k(old) - k(new))
    changes = [{"change": c, "user": u, "day": str(d.date()), "split": name(d), "has_activity_row": (u, d) in present}
               for c, rows in (("added", added), ("removed", removed)) for u, d in rows]
    for c in changes:
        print(f"  {c['change']:7s} {c['user']} {c['day']}  split={c['split']}  activity_row={c['has_activity_row']}")
    eval_changes = [c for c in changes if c["split"] != "train" and c["has_activity_row"]]
    if eval_changes and not a.allow_eval_change:
        raise SystemExit(f"{len(eval_changes)} validation/test labels would change; refusing (use --allow-eval-change)")

    def per_split(df):
        m = df[["user", "day"]].merge(keys, on=["user", "day"])   # labels that reach a row
        return {s: int((m["day"].map(name) == s).sum()) for s in ("train", "val", "test")}
    backup = os.path.join(a.work, "labels_before_relabel.parquet")
    if os.path.exists(lab_path) and not os.path.exists(backup):
        shutil.copyfile(lab_path, backup)
    new.to_parquet(lab_path, index=False)

    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    before = {f: meta.get(f) for f in ("malicious_user_days", "malicious_user_days_without_activity")}
    meta.update(cert.label_meta(new, keys))
    meta["insiders"] = sorted(ins["user"].str.strip().unique().tolist())
    meta["label_audit"] = audit
    meta["relabel"] = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "before": before,
                       "labelled_rows_per_split_before": per_split(old), "labelled_rows_per_split_after": per_split(new),
                       "split_dates": dates, "changes": changes}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(json.dumps({k: meta[k] for k in ("malicious_user_days", "malicious_user_days_without_activity",
                                           "malicious_user_days_by_basis")}, indent=1))
    print("labelled rows per split  before:", meta["relabel"]["labelled_rows_per_split_before"],
          " after:", meta["relabel"]["labelled_rows_per_split_after"])
    print("split dates:", dates)


if __name__ == "__main__":
    main()
