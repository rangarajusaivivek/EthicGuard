"""Step 1 (laptop, CPU): raw CERT release -> compact per-user-day tables.

    python -m ethicguard.preprocess --cert <dir with logon.csv ...> --answers <answers dir> --out work

Writes work/struct_counts.parquet, work/email_text/part-*.parquet, work/labels.parquet,
work/preprocess_meta.json. Nothing here is learned; it is counting.
"""
import argparse
import hashlib
import json
import os
import time

import pandas as pd

from . import cert
from . import config as C


def vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    a = SentimentIntensityAnalyzer()
    return lambda t: a.polarity_scores(t)["compound"] if t else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cert", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--release", default="6.2")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0, meta = time.time(), {"release": a.release, "files": {}}
    frames = []
    for kind, fn in [("logon", cert.logon_features), ("device", cert.device_features),
                     ("file", cert.file_features), ("http", cert.http_features)]:
        p = cert.find(a.cert, kind)
        meta["files"][kind] = {"path": p, "bytes": os.path.getsize(p)}
        print(f"[{time.time()-t0:7.0f}s] {kind}: {p}", flush=True)
        frames.append(fn(p))
    p = cert.find(a.cert, "email")
    meta["files"]["email"] = {"path": p, "bytes": os.path.getsize(p)}
    print(f"[{time.time()-t0:7.0f}s] email: {p}", flush=True)
    frames.append(cert.email_features(p, os.path.join(a.out, "email_text"), vader()))
    df = frames[0]
    for f in frames[1:]:
        df = df.merge(f, on=["user", "day"], how="outer")
    df = df.fillna(0)
    for c in C.STRUCT_FEATURES:
        if c not in df:
            df[c] = 0
    df = df[["user", "day"] + C.STRUCT_FEATURES].sort_values(["user", "day"])
    df.to_parquet(os.path.join(a.out, "struct_counts.parquet"), index=False)
    lab, ins = cert.labels(a.answers, a.release)
    lab.to_parquet(os.path.join(a.out, "labels.parquet"), index=False)
    meta.update(user_days=int(len(df)), users=int(df["user"].nunique()),
                first_day=str(df["day"].min().date()), last_day=str(df["day"].max().date()),
                insiders=sorted(ins["user"].str.strip().unique().tolist()),
                malicious_user_days=int(len(lab)),
                malicious_user_days_without_activity=int(len(lab.merge(df[["user", "day"]], how="left",
                                                                       indicator=True).query("_merge=='left_only'"))),
                seconds=round(time.time() - t0))
    for cand in [os.path.join(a.cert, "FIXTURE.json"), os.path.join(os.path.dirname(os.path.abspath(a.cert)), "FIXTURE.json")]:
        if os.path.exists(cand):
            meta["synthetic"] = True   # test fixture: tables are stamped NOT RESULTS
    with open(os.path.join(a.out, "preprocess_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({k: v for k, v in meta.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
