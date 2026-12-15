import numpy as np
import pandas as pd
import pytest

from encounterlab.audit import join
from encounterlab.features import cohort
from encounterlab.models import bootstrap, complete, estimate, features, folds, metrics, shuffle, weights
from encounterlab.store import hashobj, temp
from encounterlab.study import StudyConfig
from encounterlab.synthetic import simulate


def test_paired():
    d = pd.DataFrame(
        dict(
            anchor_id=range(6),
            mode="fixture",
            recording_id=list("AABBBB"),
            y=[1, 0, 0, 0, 1, 1],
            M1=[0.4, 0.4, 0.2, 0.3, 0.6, 0.8],
            M2=[0.7, 0.2, 0.3, 0.2, 0.7, 0.9],
            P=0.5,
            M0=0.6,
        )
    )
    s, e = metrics(d, 42)
    assert np.allclose(e.delta, [0.195, 0.025])
    assert np.isclose(s["delta"], 0.110) and np.isclose(s["pooled_delta"], 0.08166666667)
    assert np.allclose(s["interval"], [0.025, 0.195])
    assert bootstrap(e.delta, 42) == s["interval"]
    one = metrics(d[d.y == 0], 42)[0]
    assert one["models"]["M1"]["ap"] is None
    d.loc[0, "M2"] = 2
    with pytest.raises(ValueError):
        metrics(d, 42)
    w = weights(d.recording_id)
    assert w.mean() == 1 and w[0] == 2 * w[3]


def test_order():
    r, _ = simulate(0, "train", 60, 42, "constant")
    _, d, _, s = cohort(r, 0.5)
    d = d[complete(d, s)]
    p = shuffle(d, s, 17)
    pd.testing.assert_frame_equal(p[features(s, 1)], d[features(s, 1)])
    assert set(features(s, 0)) < set(features(s, 1)) < set(features(s, 2))
    assert set(s[s.quality].name) <= set(features(s, 0))
    cols = s[s.level == 2].name
    a, b = [x[cols].to_numpy().reshape(len(d), 9, 8) for x in [d, p]]
    assert len(a) and not np.array_equal(a, b)
    for i, j in zip(a, b, strict=True):
        assert sorted(map(tuple, i)) == sorted(map(tuple, j))
    d = d.copy()
    d.loc[d.index[0], "support0"] = 0.5
    with pytest.raises(ValueError):
        shuffle(d, s, 17)


def test_groups():
    g = pd.Series(list("abbccddeeff"))
    assert folds(g, 3) == folds(g[::-1], 3)
    f = g.map(folds(g, 3))
    X = np.arange(len(g) * 2, dtype=float).reshape(-1, 2)
    y = np.arange(len(g)) % 2
    idx = f != f.iloc[0]
    assert not set(g[idx]) & set(g[~idx])

    def fit(p):
        return estimate(X[idx], y[idx], g[idx], p, 7, 5)

    a = fit(-0.1)
    X[~idx] = 1e6
    b = fit(-0.1)
    assert np.allclose(a[0].statistics_, b[0].statistics_) and np.allclose(a[1].mean_, b[1].mean_)
    assert not fit(7).early_stopping
    assert np.isclose(fit(0), pd.Series(y[idx], index=g[idx]).groupby(level=0).mean().mean())


def test_guard(tmp_path):
    d = pd.DataFrame(dict(anchor_id=[1, 2]))
    with pytest.raises(ValueError):
        join(d, d.iloc[:1])
    with pytest.raises(ValueError):
        join(d, pd.concat([d, d]))
    for opt in [dict(cutoff=-1), dict(leaves=[]), dict(horizon=-1), dict(roles=["p", "r"])]:
        with pytest.raises(ValueError):
            StudyConfig(**opt)
    assert hashobj(dict(a=1, b=2)) == hashobj(dict(b=2, a=1))
    with pytest.raises(RuntimeError):
        with temp(tmp_path / "test") as p:
            p.write_text("partial")
            raise RuntimeError
    assert not (tmp_path / "test").exists()
