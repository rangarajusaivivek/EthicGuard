"""Stage 1: user-specific baseline normalisation, sentiment trajectory, text PCA, fusion.

All fused features are bounded to [-1, 1] by construction (this is what makes the DP
sensitivity in dp.py exact). Only past days enter a user's baseline.
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from . import config as C


def load(work):
    s = pd.read_parquet(os.path.join(work, "struct_counts.parquet"))
    s["day"] = pd.to_datetime(s["day"])
    parts = sorted(glob.glob(os.path.join(work, "embeddings", "part-*.parquet")))
    if parts:
        e = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        e["day"] = pd.to_datetime(e["day"])
        emb = np.vstack(e["emb"].values).astype(np.float32)
        e = e.drop(columns=["emb"])
        e["row"] = np.arange(len(e))
        g = e.groupby(["user", "day"])
        rows = g["row"].apply(list)
        vec = np.vstack([emb[r].mean(0) for r in rows.values])
        vec /= np.linalg.norm(vec, axis=1, keepdims=True).clip(min=1e-8)
        ed = pd.DataFrame({"user": [k[0] for k in rows.index], "day": [k[1] for k in rows.index],
                           "sentiment": g["sentiment"].mean().values})
        ed["emb_idx"] = np.arange(len(ed))
        s = s.merge(ed, on=["user", "day"], how="left")
    else:
        vec = np.zeros((0, C.EMBED_DIM), np.float32)
        s["sentiment"], s["emb_idx"] = np.nan, np.nan
    lab = pd.read_parquet(os.path.join(work, "labels.parquet"))
    lab["day"] = pd.to_datetime(lab["day"])
    s = s.merge(lab[["user", "day", "label"]], on=["user", "day"], how="left")
    s["label"] = s["label"].fillna(0).astype(np.int8)
    return s.sort_values(["user", "day"]).reset_index(drop=True), vec


def baseline_z(df):
    """z = (x - mean_past90) / (std_past90 + 1), clipped to [-Z_CLIP, Z_CLIP], scaled to [-1, 1]."""
    out = np.zeros((len(df), len(C.STRUCT_FEATURES)), np.float32)
    idx = df.set_index("day")
    win = f"{C.BASELINE_DAYS}D"
    for j, col in enumerate(C.STRUCT_FEATURES):
        r = idx.groupby("user")[col].rolling(win, closed="left")
        mu = r.mean().values
        sd = r.std(ddof=0).values
        n = r.count().values
        x = df[col].values.astype(np.float64)  # df is sorted by user, day: same order as groupby
        z = (x - np.nan_to_num(mu)) / (np.nan_to_num(sd) + 1.0)
        z[(n < C.MIN_BASELINE_RECORDS) | np.isnan(mu)] = 0.0
        out[:, j] = np.clip(z, -C.Z_CLIP, C.Z_CLIP) / C.Z_CLIP
    return out


def sentiment_slope(df):
    """Least-squares slope of daily sentiment over the past 30 days (email days only), forward-filled."""
    out = np.zeros(len(df), np.float32)
    t_all = (df["day"].values.astype("datetime64[D]").astype(np.int64))
    s_all = df["sentiment"].values
    for _, ix in df.groupby("user").indices.items():
        ix = np.sort(ix)
        has = ~np.isnan(s_all[ix])
        t, s = t_all[ix][has], s_all[ix][has]
        slopes = np.zeros(len(t))
        lo = 0
        for i in range(len(t)):
            while t[lo] < t[i] - (C.SENTIMENT_WINDOW_DAYS - 1):
                lo += 1
            tt, ss = t[lo:i + 1], s[lo:i + 1]
            if len(tt) >= 3 and tt.var() > 0:
                slopes[i] = ((tt - tt.mean()) * (ss - ss.mean())).sum() / ((tt - tt.mean()) ** 2).sum()
        full = np.full(len(ix), np.nan)
        full[has] = slopes
        full = pd.Series(full).ffill().fillna(0.0).values
        out[ix] = np.clip(full, -C.SLOPE_CLIP, C.SLOPE_CLIP) / C.SLOPE_CLIP
    return out


def chronological_split(df):
    days = np.sort(df["day"].unique())
    a = int(round(len(days) * C.SPLIT[0]))
    b = int(round(len(days) * (C.SPLIT[0] + C.SPLIT[1])))
    split = np.where(df["day"].values < days[a], 0, np.where(df["day"].values < days[b], 1, 2))
    return split, {"train_end": str(pd.Timestamp(days[a - 1]).date()),
                   "val_start": str(pd.Timestamp(days[a]).date()), "val_end": str(pd.Timestamp(days[b - 1]).date()),
                   "test_start": str(pd.Timestamp(days[b]).date()), "test_end": str(pd.Timestamp(days[-1]).date())}


def text_features(df, vec, split):
    """PCA(768 -> 64) fitted on training user-days with email; scores of unit vectors lie in [-2, 2]."""
    has = df["emb_idx"].notna().values
    T = np.zeros((len(df), C.TEXT_DIM), np.float32)
    E = np.zeros((len(df), C.EMBED_DIM), np.float32)
    if has.any():
        E[has] = vec[df.loc[has, "emb_idx"].astype(int).values]
        fit = has & (split == 0)
        pca = PCA(n_components=C.TEXT_DIM, random_state=0).fit(E[fit])
        T[has] = np.clip(pca.transform(E[has]) / 2.0, -1, 1)
        evr = float(pca.explained_variance_ratio_.sum())
    else:
        evr = 0.0
    return T, E, has, evr


def build(work):
    df, vec = load(work)
    split, dates = chronological_split(df)
    S = np.hstack([baseline_z(df), sentiment_slope(df)[:, None]])
    T, E, has_email, evr = text_features(df, vec, split)
    X = np.hstack([S, T]).astype(np.float32)
    assert X.shape[1] == C.FUSED_DIM and np.abs(X).max() <= 1.0 + 1e-6
    names = C.STRUCT_FEATURES + [C.SENTIMENT_FEATURE] + [f"email_text_pc{i+1}" for i in range(C.TEXT_DIM)]
    return dict(df=df[["user", "day", "label"]].copy(), split=split, dates=dates, X=X, S=S, E=E,
                has_email=has_email, names=names, pca_explained_variance=evr)
