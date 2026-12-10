"""The streaming, in-place features code must give exactly what the original
all-in-memory algorithm gave: same per-(user, day) means, same E, same PCA scores."""
import glob
import os
import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from ethicguard import config as C, features


def _reference(work):
    """The original algorithm (v5-rebuild 25747df), kept here as the oracle."""
    s = pd.read_parquet(os.path.join(work, "struct_counts.parquet"))
    s["day"] = pd.to_datetime(s["day"])
    parts = sorted(glob.glob(os.path.join(work, "embeddings", "part-*.parquet")))
    e = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    e["day"] = pd.to_datetime(e["day"])
    emb = np.vstack(e["emb"].values).astype(np.float32)
    e["row"] = np.arange(len(e))
    g = e.drop(columns=["emb"]).groupby(["user", "day"])
    rows = g["row"].apply(list)
    vec = np.vstack([emb[r].mean(0) for r in rows.values])
    vec /= np.linalg.norm(vec, axis=1, keepdims=True).clip(min=1e-8)
    ed = pd.DataFrame({"user": [k[0] for k in rows.index], "day": [k[1] for k in rows.index],
                       "sentiment": g["sentiment"].mean().values, "emb_idx": np.arange(len(rows))})
    s = s.merge(ed, on=["user", "day"], how="left").sort_values(["user", "day"]).reset_index(drop=True)
    split, _ = features.chronological_split(s)
    has = s["emb_idx"].notna().values
    E = np.zeros((len(s), C.EMBED_DIM), np.float32)
    E[has] = vec[s.loc[has, "emb_idx"].astype(int).values]
    pca = PCA(n_components=C.TEXT_DIM, random_state=0).fit(E[has & (split == 0)])
    T = np.zeros((len(s), C.TEXT_DIM), np.float32)
    T[has] = np.clip(pca.transform(E[has]) / 2.0, -1, 1)
    return s, vec, E, T


@pytest.fixture(scope="module")
def works(tmp_path_factory):
    from ethicguard import embed, preprocess, synth
    d = tmp_path_factory.mktemp("mem")
    synth.main(["--out", str(d / "fx"), "--users", "24", "--days", "80"])
    preprocess.main(["--cert", str(d / "fx" / "r6.2"), "--answers", str(d / "fx" / "answers"), "--out", str(d / "w1")])
    embed.main(["--work", str(d / "w1"), "--encoder", "hashing"])
    rng = np.random.default_rng(0)
    e = pd.concat([pd.read_parquet(p) for p in glob.glob(str(d / "w1" / "embeddings" / "part-*.parquet"))],
                  ignore_index=True)
    dup = e.sample(frac=0.2, random_state=1).copy()   # same user-day split across parts
    dup["emb"] = [(x.astype(np.float32) + rng.normal(0, .1, C.EMBED_DIM)).astype(np.float16) for x in dup["emb"]]
    dup["sentiment"] = rng.uniform(-1, 1, len(dup))
    multi = pd.concat([e, dup], ignore_index=True).sample(frac=1, random_state=2).reset_index(drop=True)
    out = {}
    for name, extra_days in [("multi", None), ("orphans", 5000)]:
        w = d / name
        shutil.copytree(d / "w1", w)
        for p in glob.glob(str(w / "embeddings" / "part-*.parquet")):
            os.remove(p)
        m = multi.copy()
        if extra_days:  # email user-days with no struct row: forces the copy fallback
            o = m.head(15).copy()
            o["day"] = pd.to_datetime(o["day"]) + pd.Timedelta(days=extra_days)
            m = pd.concat([m, o], ignore_index=True)
        for i, ix in enumerate(np.array_split(np.arange(len(m)), 3)):
            m.iloc[ix].to_parquet(w / "embeddings" / f"part-{i:05d}.parquet", index=False)
        out[name] = str(w)
    return out


@pytest.mark.parametrize("name,in_place", [("multi", True), ("orphans", False)])
def test_streaming_matches_reference(works, name, in_place, monkeypatch):
    monkeypatch.setattr(features, "EMB_BATCH_ROWS", 37)   # force many batches per part
    monkeypatch.setattr(features, "CHUNK_ROWS", 29)       # and many copy/transform blocks
    w = works[name]
    s_ref, vec_ref, E_ref, T_ref = _reference(w)
    df, vec = features.load(w)
    np.testing.assert_array_equal(df["emb_idx"].values, s_ref["emb_idx"].values)
    np.testing.assert_allclose(df["sentiment"].values, s_ref["sentiment"].values, rtol=0, atol=1e-12)
    np.testing.assert_allclose(vec, vec_ref, rtol=1e-6, atol=1e-7)
    base = vec.base
    E, has = features.expand_embeddings(df, vec)
    assert (E.base is base) == in_place
    np.testing.assert_array_equal(E, E_ref)
    B = features.build(w)
    np.testing.assert_array_equal(B["E"], E_ref)
    np.testing.assert_allclose(B["X"][:, C.N_STRUCT:], T_ref, rtol=1e-5, atol=1e-6)
