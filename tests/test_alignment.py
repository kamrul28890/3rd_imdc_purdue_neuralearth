"""Regression tests for the alignment and stale-cache bugs fixed in December 2026."""
import os

import numpy as np
import pandas as pd
import pytest
import torch

from imdc.config import DATA_RAW
from imdc.data.folds import get_folds
from imdc.evaluation.baselines import ClimatologicalQuantileModel
from imdc.features import panel
from imdc.models.dl_sequence import DLSequenceModel
from imdc.models.dl_sequence_wis import DLSequenceWISModel


@pytest.mark.parametrize("week, expected", [(10, {8, 9, 10, 11, 12}), (1, {52, 53, 1, 2, 3}),
                                            (53, {51, 52, 53, 1, 2})])
def test_climatology_windows_are_centred(week, expected):
    """The climatology must pool w-2..w+2; it used to pool w-3..w+1."""
    dates = pd.date_range("2014-01-05", "2021-01-03", freq="W-SUN")  # 2014 and 2020 have 53 epiweeks
    df = pd.DataFrame({"uf": "SP", "date": dates})
    df["casos"] = panel._epiweek(df["date"])  # label each observation with its own epiweek
    pooled = ClimatologicalQuantileModel().fit(df, None)._pooled["SP"][week]
    assert set(pooled) == expected


@pytest.mark.slow  # loads the real case and climate tables
@pytest.mark.parametrize("cls", [DLSequenceModel, DLSequenceWISModel])
def test_gru_training_input_ends_at_origin(cls, monkeypatch):
    """predict() feeds a sequence ending AT the origin, so training must too.

    The one-week-ahead label of origin t is then the last input value of origin t+1.
    """
    seen = {}
    monkeypatch.setattr(cls, "_train_one", lambda self, model, *tensors: seen.setdefault("t", tensors))
    model = cls(disease="dengue", n_ensemble=1).fit(None, get_folds("dengue")[0])
    seqs, state_idx, labels = seen["t"][0].cpu(), seen["t"][1].cpu(), seen["t"][4].cpu()
    if cls is DLSequenceModel:  # labels are counts; the WIS variant's are already log-incidence
        labels = torch.log1p(labels / seen["t"][6].cpu() * panel.INCIDENCE_SCALE)
    same_state = state_idx[:-1] == state_idx[1:]
    label = ((labels[:-1, 0] - model._mean["log_inc"]) / model._std["log_inc"])[same_state]
    np.testing.assert_allclose(label, seqs[1:, -1, 0][same_state], atol=1e-3)


def test_feature_cache_rebuilds_after_raw_refresh(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "DATA_PROCESSED", tmp_path)
    old, new = pd.DataFrame({"x": [1]}), pd.DataFrame({"x": [2]})
    assert panel._cached("t", lambda: old)["x"][0] == 1
    assert panel._cached("t", lambda: new)["x"][0] == 1  # fresh cache is reused
    before_raw = max(p.stat().st_mtime for p in DATA_RAW.glob("*.csv.gz")) - 60
    os.utime(tmp_path / "t.parquet", (before_raw, before_raw))
    assert panel._cached("t", lambda: new)["x"][0] == 2
