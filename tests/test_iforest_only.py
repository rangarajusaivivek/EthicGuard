"""Post-hoc Isolation-Forest-only configs: w = 1, no SMOTE/MLP, same seed-file format."""
import json

import numpy as np
import pytest

from ethicguard import config as C, models, run_experiments


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    from ethicguard import embed, preprocess, synth
    d = tmp_path_factory.mktemp("ifo")
    synth.main(["--out", str(d / "fx"), "--users", "24", "--days", "80"])
    preprocess.main(["--cert", str(d / "fx" / "r6.2"), "--answers", str(d / "fx" / "answers"), "--out", str(d / "w")])
    embed.main(["--work", str(d / "w"), "--encoder", "hashing"])
    return d


def test_iforest_only_path(work):
    from ethicguard import features
    B = features.build(str(work / "w"))
    y, split = B["df"]["label"].values, B["split"]
    score, tau, info = run_experiments.run_ensemble(B, B["X"], 0, None, iforest_only=True)
    assert info["ensemble_weight_iforest"] == 1.0 and info["smote"]["applied"] is False
    np.testing.assert_array_equal(score, models.iforest(B["X"][split == 0], B["X"], 0)[0])
    assert tau == models.threshold(score[split == 1], y[split == 1])
    with pytest.raises(ValueError):
        run_experiments.run_ensemble(B, B["X"], 0, None, shap_out=str(work / "x.json"), iforest_only=True)


def test_iforest_only_configs_write_seed_files(work):
    names = ["iforest_only", "iforest_only_struct", "iforest_only_record", "iforest_only_user"] + \
            [f"iforest_only_sweep_eps_{e:g}" for e in C.EPSILON_SWEEP]
    run_experiments.main(["--work", str(work / "w"), "--out", str(work / "res"), "--seeds", "0", "--only", ",".join(names)])
    for n in names:
        r = json.load(open(work / "res" / n / "seed0.json"))
        assert r["config"] == n and r["info"]["ensemble_weight_iforest"] == 1.0
        assert {"precision", "recall", "f1", "auc_roc", "fpr", "insiders_detected"} <= set(r["test"])
    assert not (work / "res" / "ethicguard_nopp").exists()   # --only ran nothing else
