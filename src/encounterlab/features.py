"""All functions use the regular source clock. Annotation access is separate."""

import numpy as np
import pandas as pd

from .store import require


def shift(y, n):
    out = np.full(len(y), -1, dtype=int)
    idx = np.arange(len(y)) - n
    ok = (idx >= 0) & (idx < len(y))
    out[ok] = y[idx[ok]]
    return out


def at_risk(y, k):
    return k >= 60 and (y[k - 30 : k + 1] == 3).all()


def outcome(y, k, h=30):
    require(h > 0 and k >= 0, "Invalid time window")
    z = y[k + 1 : k + 1 + h]
    if len(z) < h:
        return "recording_end", None, None
    if (z < 0).any():
        return "missing_followup", None, None
    ix = np.flatnonzero(z != 3)
    if not len(ix):
        return "no_social_onset", 0, None
    v = z[ix[0]]
    return ("attack_first", "investigation_first", "mount_first")[v], int(v == 1), int(ix[0]) + 1


def norm(a):
    return np.linalg.norm(a, axis=-1)


def angle(a):
    return np.where(norm(a) > 0, np.arctan2(a[..., 1], a[..., 0]), np.nan)


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def project(v, axis):
    return np.stack(
        [
            v[..., 0] * np.cos(axis) + v[..., 1] * np.sin(axis),
            v[..., 1] * np.cos(axis) - v[..., 0] * np.sin(axis),
        ],
        -1,
    )


def reduce_bin(x, op="mean"):
    ok = np.isfinite(x)
    counts = ok.sum(2)
    avg = np.nansum(x, 2) / np.where(counts, counts, np.nan)
    if op == "sum":
        return avg * counts
    if op == "sd":
        return np.sqrt(reduce_bin((x - avg[:, :, None, :]) ** 2))
    return avg


def past(x, s, k, q):
    """Vectorized gathers for all cutoffs in one recording. No labels passed."""
    require(0 <= q <= 1 and np.all(k >= 60) and np.all(k < len(x)), "Invalid score or frame")
    frames = k[:, None] + np.arange(-60, 1)
    scores = s[frames]
    points = x[frames] * [1, -1]
    valid = (scores >= q) & np.isfinite(points).all(-1)
    points[~valid] = np.nan
    joint = valid[:, :, :, [0, 3, 6]].all((2, 3))
    intervals = joint[:, 1:] & joint[:, :-1]
    gaps = np.arange(1, 61) - np.maximum.accumulate(intervals * np.arange(1, 61), axis=1)
    support = intervals.mean(1)
    gap = gaps.max(1)
    reason = np.select(
        [~joint[:, -1], gap > 3, support < 0.9], ["current", "long_gap", "coverage"], default="accepted"
    )
    info = pd.DataFrame(dict(reason=reason, coverage=support, gap_s=gap / 30))
    center = (points[:, :, :, 3] + points[:, :, :, 6]) / 2
    body = angle(points[:, :, :, 3] - points[:, :, :, 6])
    head = angle(points[:, :, :, 0] - points[:, :, :, 3])
    axis = body[:, -1, 0]
    rel = center[:, -1, 1] - center[:, -1, 0]
    sep = norm(rel)
    f = {}
    schema = []

    def add(name, v, formula, unit="ratio", level=0, a=0, b=0, quality=False):
        f[name] = v
        for key, desc, u, lev, isq in [(name, formula, unit, level, quality)] + (
            [] if quality else [("missing_" + name, "undefined " + name, "flag", 0, True)]
        ):
            if key != name:
                f[key] = (~np.isfinite(v)).astype(int)
            schema.append(
                dict(
                    name=key,
                    models=" ".join(["M0", "M1", "M2"][lev:]),
                    level=lev,
                    quality=isq,
                    formula=desc,
                    units=u,
                    start=a,
                    end=b,
                    latest=0 if "aligned" in formula else b,
                    source="keypoints + scores",
                    missing="NaN if undefined, invalid or empty support",
                    transform="raw trees / training median and standardization for logit",
                )
            )

    add("separation", sep, "Euclidean midpoint distance", "px")
    add("coverage", support, "joint interval fraction", a=-60, quality=True)
    add("gap", gap / 30, "longest unusable interval run", "s", a=-60, quality=True)
    rotated = project(points[:, -1] - center[:, -1, 0, None, None, :], axis[:, None, None])
    for j, r in enumerate(["r", "p"]):
        for landmark in range(7):
            for d, c in enumerate("xy"):
                add(
                    f"{r}{landmark}_{c}",
                    rotated[:, j, landmark, d],
                    "resident aligned landmark offset",
                    "px",
                )
            add(
                f"{r}{landmark}_confidence",
                np.nan_to_num(scores[:, -1, j, landmark], nan=-1),
                "current score, -1 if absent",
                quality=True,
            )
        for landmark in (0, 3, 6):
            add(
                f"{r}_nose_to_{landmark}",
                norm(points[:, -1, j, 0] - points[:, -1, 1 - j, landmark]),
                "nose to opposite landmark",
                "px",
            )
        for name, theta in [
            ("body", body[:, -1, j]),
            ("head", head[:, -1, j]),
            ("relative", body[:, -1, j] - axis),
        ]:
            for trig in (np.sin, np.cos):
                add(f"{r}_{name}_{trig.__name__}", trig(theta), name + " orientation " + trig.__name__)
    delta = np.diff(center, axis=1)
    delta[~intervals] = np.nan
    local = project(delta, axis[:, None, None])

    def bins(z):
        return z.reshape(len(k), 10, 6, 2)

    speed = bins(norm(delta) * 30)
    omega = wrap(np.diff(body, axis=1)) * 30
    tilt = head[:, 1:] - body[:, 1:]
    omega[~intervals] = np.nan
    tilt[~intervals] = np.nan
    summaries = [
        ("dx", reduce_bin(bins(local[..., 0]), "sum"), "aligned sum of observed x differences", "px"),
        ("dy", reduce_bin(bins(local[..., 1]), "sum"), "aligned sum of observed y differences", "px"),
        ("speed", reduce_bin(speed), "mean interval speed", "px/s"),
        ("sd", reduce_bin(speed, "sd"), "population SD of interval speed", "px/s"),
        ("turn", reduce_bin(bins(omega)), "mean wrapped body angular velocity", "rad/s"),
        ("abs_turn", reduce_bin(bins(abs(omega))), "mean absolute wrapped angular velocity", "rad/s"),
        ("head_sin", reduce_bin(bins(np.sin(tilt))), "mean sine head minus body", "ratio"),
        ("head_cos", reduce_bin(bins(np.cos(tilt))), "mean cosine head minus body", "ratio"),
    ]
    for i in range(10):
        a = -60 + i * 6
        add(
            f"support{i}",
            intervals[:, i * 6 : i * 6 + 6].mean(1),
            "joint observed intervals / 6",
            "ratio",
            0,
            a,
            a + 6,
            True,
        )
        add(
            f"score{i}",
            np.nan_to_num(scores[:, i * 6 + 1 : i * 6 + 7], nan=-1).mean((1, 2, 3)),
            "mean endpoint scores, missing -1",
            "ratio",
            0,
            a,
            a + 6,
            True,
        )
        for j, r in enumerate(["r", "p"]):
            for key, val, desc, unit in summaries:
                add(
                    f"{r}{i}_{key}",
                    val[:, i, j],
                    desc,
                    unit,
                    0 if not j else (1 if i == 9 else 2),
                    a,
                    a + 6,
                )
    u = rel / np.where(sep > 0, sep, np.nan)[:, None]
    v = reduce_bin(bins(delta[..., 0]))[:, -1], reduce_bin(bins(delta[..., 1]))[:, -1]
    toward = (np.stack(v, -1) * 30 * u[:, None]).sum(-1) * [1, -1]
    info["toward"] = toward[:, 0]
    info["closing"] = toward.sum(1)
    info["distance"] = sep
    return info, pd.DataFrame(f), pd.DataFrame(schema)


def cohort(rec, q):
    k = np.arange(60, len(rec.labels), 30)
    info, f, schema = past(rec.positions, rec.scores, k, q)
    info["recording_id"] = rec.id
    info["frame"] = k
    info["time_s"] = k / 30
    info["anchor_id"] = [f"{rec.id}@{t}" for t in k]
    info["risk"] = [at_risk(rec.labels, t) for t in k]
    info["eligible"] = info.risk & (info.reason == "accepted")
    f.insert(0, "anchor_id", info.anchor_id)
    targets = {"anchor_id": info.anchor_id}
    for shift_n, h, name in [
        (0, 30, "primary"),
        (0, 15, "short"),
        (0, 60, "long"),
        (-3, 30, "early"),
        (3, 30, "late"),
    ]:
        y = shift(rec.labels, shift_n)
        rows = [outcome(y, t, h) if at_risk(y, t) else ("past_ineligible", None, None) for t in k]
        for j, col in enumerate(["status", "y", "delay"]):
            values = [a[j] for a in rows]
            targets[name + "_" + col] = np.asarray(values, dtype=str if j == 0 else float)
    return info, f[info.eligible], pd.DataFrame(targets), schema
