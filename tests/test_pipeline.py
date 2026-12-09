"""End-to-end test on the synthetic fixture. Checks that the code runs and that the
design invariants hold. It does not test (and must never be read as) detection results."""
import json
import math
import os

import numpy as np
import pytest

from ethicguard import config as C, dp


def test_dp_sigma():
    s = dp.record_sensitivity(88)
    assert math.isclose(s, 2 * math.sqrt(88))
    sa, sc = dp.analytic_sigma(1.0, 1e-5, s), dp.classic_sigma(1.0, 1e-5, s)
    assert 0 < sa < sc                                   # analytic GM is tighter
    assert dp._delta_of(sa, 1.0, s) <= 1e-5 + 1e-12      # and meets delta
    assert dp._delta_of(sa * 0.98, 1.0, s) > 1e-5        # and is (near) minimal
    assert dp.user_sensitivity(88, 100) == pytest.approx(s * 10)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from ethicguard import embed, make_tables, preprocess, run_experiments, synth
    d = tmp_path_factory.mktemp("eg")
    synth.main(["--out", str(d / "fx")])
    preprocess.main(["--cert", str(d / "fx" / "r6.2"), "--answers", str(d / "fx" / "answers"), "--out", str(d / "work")])
    embed.main(["--work", str(d / "work"), "--encoder", "hashing"])
    run_experiments.main(["--work", str(d / "work"), "--out", str(d / "res"), "--seeds", "0",
                          "--only", "iforest,xgboost_ba,ethicguard_nopp,ethicguard_full_record"])
    make_tables.main(["--results", str(d / "res"), "--out", str(d / "tab")])
    return d


def test_features_bounded_and_split_chronological(run):
    from ethicguard import features
    B = features.build(str(run / "work"))
    assert B["X"].shape[1] == C.FUSED_DIM == 88
    assert np.abs(B["X"]).max() <= 1.0 + 1e-6
    days = B["df"]["day"].values
    assert days[B["split"] == 0].max() < days[B["split"] == 1].min() <= days[B["split"] == 1].max() < days[B["split"] == 2].min()


def test_smote_only_on_training_rows(run):
    r = json.load(open(run / "res" / "xgboost_ba" / "seed0.json"))
    sm = r["info"]["smote"]
    meta = json.load(open(run / "res" / "run_meta.json"))
    assert sm["positives_before"] == meta["counts"]["train"]["malicious_user_days"]


def test_tables_are_stamped_synthetic(run):
    t = open(run / "tab" / "tables.md").read()
    assert "NOT results" in t
    assert "Table II" in t and "σ (analytic GM, used)" in t


def test_shap_efficiency(run):
    r = json.load(open(run / "res" / "ethicguard_full_record" / "seed0.json"))
    assert r["info"]["shap"]["max_efficiency_gap"] < 1e-3 or r["info"]["shap"]["alerts_explained"] == 0
