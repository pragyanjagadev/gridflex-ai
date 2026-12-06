"""Validation fold (D-25): carved from the end of train, embargoed, never touches *_test."""
import json

import pandas as pd
import pytest

from gridflex.forecasting import tuning
from gridflex.forecasting.datasets import read_partition


def _split(svc, target):
    return svc.db.scalar("SELECT split_id FROM split_definitions WHERE target=?", (target,))


@pytest.mark.parametrize("target", ["demand", "price"])
def test_validation_fold_inside_train_and_embargoed(svc, target):
    sid = _split(svc, target)
    train = read_partition(svc.db, target, "train", sid)
    fold = tuning.validation_fold(train, svc.scenario.forecast.split.validation_weeks)
    train_days = set(pd.to_datetime(train["delivery_date"]).dt.date)
    assert set(fold.fit_days) | set(fold.val_days) <= train_days
    assert max(fold.fit_days) < min(fold.val_days)
    assert max(fold.val_days) == max(train_days)            # fold ends where train ends
    fit = train[pd.to_datetime(train["delivery_date"]).dt.date.isin(fold.fit_days)]
    assert (fit["target_utc"] + pd.Timedelta(hours=1)).max() <= fold.val_origin_start


def test_trials_persisted_and_one_selected(svc):
    for target in ("demand", "price"):
        tr = svc.db.query("SELECT * FROM tuning_trials WHERE split_id=?", (_split(svc, target),))
        assert len(tr) > 1 and tr["selected"].sum() == 1
        assert "default" in set(tr["trial_id"])
        best = tr.loc[tr["selected"] == 1].iloc[0]
        assert best["val_mae"] == pytest.approx(tr["val_mae"].min(), abs=1e-4)
        test_first = svc.db.scalar("SELECT test_first_delivery FROM split_definitions WHERE split_id=?",
                                   (_split(svc, target),))
        assert (tr["val_last_delivery"] < test_first).all()


def test_tuning_never_reads_test_partition(svc, monkeypatch):
    real = tuning.read_partition

    def guarded(db, target, part, split_id):
        assert part == "train", "tuning must not read the test partition"
        return real(db, target, part, split_id)
    monkeypatch.setattr(tuning, "read_partition", guarded)
    out = tuning.tune(svc.db, "demand", _split(svc, "demand"), weeks=4, grid={"max_leaf_nodes": [7]}, persist=False)
    assert out["n_trials"] == 2


def test_active_gbm_uses_selected_params(svc):
    from gridflex.forecasting.registry import load_active_model
    sid = _split(svc, "demand")
    sel = json.loads(svc.db.scalar("SELECT params_json FROM tuning_trials WHERE split_id=? AND selected=1", (sid,)))
    model = load_active_model(svc.db, "demand", svc.scenario.factory_id)
    assert model["model"].params == sel
