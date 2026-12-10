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


CHUNK_ROWS = 65_536   # rows per block for copies/transforms over the 768-dim embeddings
EMB_BATCH_ROWS = 16_384  # rows per parquet record batch when streaming embeddings


def _emb_batches(path, batch_rows=EMB_BATCH_ROWS):
    """Yield one part's embeddings as (n, 768) float32 blocks, read in record batches so a
    part of any size never sits in memory whole."""
    import pyarrow.parquet as pq
    for rb in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=["emb"]):
        col = rb.column(0)
        flat = col.flatten().to_numpy(zero_copy_only=False)
        if col.null_count or len(flat) != len(col) * C.EMBED_DIM:
            raise ValueError(f"{path}: every embedding must have {C.EMBED_DIM} values")
        yield flat.reshape(len(col), C.EMBED_DIM).astype(np.float32)


def _mean_embeddings(parts, capacity=0):
    """Per-(user, day) mean of the email embeddings, L2-normalised.

    Streams every part in record batches into float32 per-group sums, so neither all
    embedding rows nor one whole part is ever held at once. Groups are numbered in
    groupby(["user", "day"]) order (sorted), which defines emb_idx. A group's rows are
    added in file order, as the original per-group mean did, so results are identical.

    The sums buffer gets max(groups, capacity) rows; the returned vec is a view of its
    first rows. build() reuses the spare rows to expand vec into E in place.
    """
    import pyarrow.parquet as pq
    keys = [pq.read_table(p, columns=["user", "day", "sentiment"]).to_pandas() for p in parts]
    k = pd.concat(keys, ignore_index=True)
    del keys
    k["day"] = pd.to_datetime(k["day"])
    g = k.groupby(["user", "day"], sort=True)
    codes = g.ngroup().to_numpy()
    n_groups = int(codes.max()) + 1
    buf = np.zeros((max(n_groups, capacity), C.EMBED_DIM), np.float32)
    sums = buf[:n_groups]
    off = 0
    for p in parts:
        for emb in _emb_batches(p):
            c = codes[off:off + len(emb)]
            order = np.argsort(c, kind="stable")
            cs = c[order]
            starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
            sums[cs[starts]] += np.add.reduceat(emb[order], starts, axis=0)
            off += len(emb)
    if off != len(codes):
        raise ValueError(f"embedding rows ({off}) do not match key rows ({len(codes)})")
    vec = sums
    vec /= np.bincount(codes, minlength=n_groups).astype(np.float32)[:, None]
    for i in range(0, n_groups, CHUNK_ROWS):
        v = vec[i:i + CHUNK_ROWS]
        v /= np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-8)
    idx = g.size().index
    ed = pd.DataFrame({"user": idx.get_level_values(0), "day": idx.get_level_values(1),
                       "sentiment": g["sentiment"].mean().values})
    ed["emb_idx"] = np.arange(n_groups)
    return ed, vec


def load(work):
    s = pd.read_parquet(os.path.join(work, "struct_counts.parquet"))
    s["day"] = pd.to_datetime(s["day"])
    parts = sorted(glob.glob(os.path.join(work, "embeddings", "part-*.parquet")))
    if parts:
        ed, vec = _mean_embeddings(parts, capacity=len(s))
        s = s.merge(ed, on=["user", "day"], how="left")
        del ed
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


def expand_embeddings(df, vec):
    """E[i] = vec[emb_idx[i]] for user-days with email, zeros otherwise.

    When vec is a view of a buffer with at least len(df) rows (as load() returns it) and
    every email user-day's row is at or after its group's row (true when both are sorted by
    (user, day) and every email day has a struct row), vec is expanded into E inside that
    buffer, moving blocks from the end backwards, so no second 768-wide array is
    allocated. vec is overwritten in that case. Otherwise E is a fresh array, filled in
    blocks. Either way E is identical.
    """
    has = df["emb_idx"].notna().values
    rows = np.flatnonzero(has)
    src = df["emb_idx"].values[rows].astype(np.int64)
    buf = vec.base
    in_place = (buf is not None and buf.ndim == 2 and buf.shape[0] >= len(df)
                and vec.ctypes.data == buf.ctypes.data and bool(np.all(rows >= src))
                and bool(np.all(np.diff(src) > 0)))
    if in_place:
        E = buf[:len(df)]
        stop = len(rows)
        while stop > 0:  # descending blocks: every pending source sits below every write
            start = max(0, stop - CHUNK_ROWS)
            E[rows[start:stop]] = vec[src[start:stop]]   # RHS is copied before the write
            stop = start
        E[~has] = 0.0
        return E, has
    E = np.zeros((len(df), C.EMBED_DIM), np.float32)
    for i in range(0, len(rows), CHUNK_ROWS):
        E[rows[i:i + CHUNK_ROWS]] = vec[src[i:i + CHUNK_ROWS]]
    return E, has


def text_features(E, has, split):
    """PCA(768 -> 64) fitted on training user-days with email; scores of unit vectors lie in [-2, 2].

    Only the training rows are copied for the fit; the transform runs in row blocks
    (PCA.transform is row-wise, so the result equals one full-size transform).
    """
    T = np.zeros((len(E), C.TEXT_DIM), np.float32)
    if not has.any():
        return T, 0.0
    fit_rows = E[has & (split == 0)]
    pca = PCA(n_components=C.TEXT_DIM, random_state=0).fit(fit_rows)
    del fit_rows
    rows = np.flatnonzero(has)
    for i in range(0, len(rows), CHUNK_ROWS):
        r = rows[i:i + CHUNK_ROWS]
        T[r] = np.clip(pca.transform(E[r]) / 2.0, -1, 1)
    return T, float(pca.explained_variance_ratio_.sum())


def build(work):
    df, vec = load(work)
    split, dates = chronological_split(df)
    S = np.hstack([baseline_z(df), sentiment_slope(df)[:, None]])
    E, has_email = expand_embeddings(df, vec)
    del vec  # free (or, if expanded in place, drop the stale view of) the group means before the PCA fit
    T, evr = text_features(E, has_email, split)
    X = np.hstack([S, T]).astype(np.float32)
    assert X.shape[1] == C.FUSED_DIM and np.abs(X).max() <= 1.0 + 1e-6
    names = C.STRUCT_FEATURES + [C.SENTIMENT_FEATURE] + [f"email_text_pc{i+1}" for i in range(C.TEXT_DIM)]
    return dict(df=df[["user", "day", "label"]].copy(), split=split, dates=dates, X=X, S=S, E=E,
                has_email=has_email, names=names, pca_explained_variance=evr)
