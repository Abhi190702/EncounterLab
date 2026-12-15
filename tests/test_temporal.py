import io
import json

import numpy as np
import pandas as pd
import pytest

from encounterlab.data import VOCAB, Recording, native
from encounterlab.features import angle, cohort, outcome, past, shift, wrap
from encounterlab.synthetic import hazard, simulate


def fixture():
    return dict(
        keypoints=np.arange(91 * 28).reshape(91, 2, 2, 7).tolist(),
        scores=np.ones((91, 2, 7)).tolist(),
        annotations=[3] * 90 + [1],
        metadata=dict(vocab=VOCAB),
    )


def parse(obj):
    return list(native(io.BytesIO(json.dumps(obj).encode()), "train"))


def test_native():
    d = fixture()
    r = parse({"group.alternate": {"opaque": d}})[0]
    assert r.positions[10, 1, 6, 0] == 300 and r.positions[10, 0, 2, 1] == 289
    assert cohort(r, 0.5)[2].primary_y.iloc[0] == 1
    with pytest.raises(ValueError):
        parse({"a": {"z": d}, "b": {"z": d}})
    for bad in [
        dict(scores=None),
        dict(annotations=[4] * 91),
        dict(metadata=dict(vocab=VOCAB, roles=["intruder", "resident"])),
    ]:
        with pytest.raises(ValueError):
            parse({"a": {"z": d | bad}})
    del d["scores"]
    with pytest.raises(ValueError):
        parse({"a": {"z": d}})


@pytest.mark.parametrize(
    "offset,code,answer", [(1, 1, 1), (30, 1, 1), (31, 1, 0), (2, 2, 0), (2, 0, 0), (2, -1, None)]
)
def test_target(offset, code, answer):
    y = np.full(110, 3)
    y[60 + offset] = code
    if code != 1:
        y[64] = 1
    assert outcome(y, 60)[1] == answer
    assert outcome(y[:80], 60)[1] is None


def test_past():
    r, _ = simulate(0, "train", 5, 4, "null_history")
    s = np.ones_like(r.scores)
    x = np.nan_to_num(r.positions)
    y = np.full(len(x), 3)

    def calc(n):
        return cohort(Recording("a", "train", x[:n].copy(), s[:n].copy(), y[:n].copy(), r.metadata), 0.5)

    c, f, t, schema = calc(61)
    assert len(f) == 1
    x[61:] = np.nan
    s[61:] = np.nan
    y[61:] = 1
    cc, ff, tt, _ = calc(len(x))
    pd.testing.assert_frame_equal(f, ff)
    pd.testing.assert_frame_equal(c, cc.iloc[:1])
    assert tt.primary_y.iloc[0] == 1 and not cc.eligible.iloc[1]
    y[60] = -1
    assert not calc(61)[0].eligible.any()
    assert (schema.latest <= 0).all()
    assert shift(y, 3)[64] == 1 and (shift(y, 3)[:3] == -1).all()
    assert (shift(y, -3)[-3:] == -1).all()


def test_bins():
    x = np.zeros((61, 2, 7, 2))
    x[:, :, 3, 0] = 2
    x[:, :, 0, 0] = 3
    x[:, 0, :, 0] += np.arange(61)[:, None]
    x[:, 1, :, 0] += 200 - 2 * np.arange(61)[:, None]
    s = np.ones(x.shape[:-1])

    def get():
        return past(x, s, np.array([60]), 0.5)

    c, f, m = get()
    assert np.isclose(c.closing[0], 90) and np.isclose(c.toward[0], 30)
    for i in range(10):
        assert f[f"p{i}_dx"][0] == -12 and f[f"r{i}_speed"][0] == 30
        v = m.set_index("name").loc[f"p{i}_dx"]
        assert v.start == 6 * i - 60 and v.end == 6 * i - 54 and v.level == (1 if i == 9 else 2)
    s[6, 1, 0] = 0
    c, f, _ = get()
    assert f.p0_dx[0] == -10 and f.p1_dx[0] == -10 and c.gap_s[0] == 2 / 30
    s[7:11, 1, 0] = 0
    assert get()[0].reason[0] == "long_gap"
    x[:] = 0
    s[:] = 1
    c, f, _ = get()
    assert np.isnan(c.closing[0]) and f.p0_speed[0] == 0 and np.isnan(angle(x[0, 0, 0]))
    assert np.isclose(wrap(np.pi * 2 - 0.1), -0.1)
    with pytest.raises(ValueError):
        past(x, s, np.array([59]), 0.5)


def test_latent():
    assert hazard(200, -1, "history_signal") < hazard(200, 1, "history_signal")
    assert hazard(200, -1, "null_history") == hazard(200, 1, "null_history")
    assert hazard(20, -1, "constant") == hazard(200, 1, "constant")
