"""Simulated coordinates with independent label draws, never used as real data."""

import numpy as np
from scipy.special import expit

from .data import VOCAB, Recording, save
from .store import hashobj, require, write


def hazard(distance, older, scenario):
    require(scenario in ("constant", "null_history", "history_signal"), "Unknown scenario")
    if scenario == "constant":
        return 0.18
    return expit(-1.5 + (230 - distance) / 160 + (1.6 * older if scenario == "history_signal" else 0))


def simulate(index, split, seconds, seed, scenario):
    rng = np.random.default_rng([seed, index, int(split == "test")])
    n = seconds * 30
    t = np.arange(n)[:, None] / 30
    phi = t * rng.uniform(0.6, 1.7, (1, 2)) + rng.uniform(0, 6, (1, 2))
    a = phi + 0.7 * np.sin(3 * phi)
    center = np.stack(
        [np.array([430, 590]) + 145 * np.sin(phi) + 24 * np.cos(3 * a), 280 + 130 * np.cos(a)], -1
    )
    direction = np.stack([np.cos(a), np.sin(a)], -1)
    offsets = np.array([[54, 0], [39, -13], [39, 13], [25, 0], [-12, -17], [-12, 17], [-25, 0]])
    x = (
        center[:, :, None]
        + direction[:, :, None] * offsets[:, 0, None]
        + direction[:, :, None, ::-1] * [-1, 1] * offsets[:, 1, None]
    )
    scores = rng.uniform(0.8, 0.99, (n, 2, 7))
    scores[rng.random(scores.shape) < 0.001] = 0.2
    x[rng.random(scores.shape) < 0.0002] = np.nan
    draws = rng.random((seconds, 4))
    y = np.full(n, 3)
    truth = []
    for k in range(60, n - 30, 30):
        d = np.linalg.norm(center[k, 1] - center[k, 0])
        hist = np.tanh((np.linalg.norm(center[k - 30, 1] - center[k - 36, 1]) - 35) / 15)
        p = hazard(d, hist, scenario)
        u, v, b, w = draws[k // 30]
        onset = k + 1 + int(v * 20)
        truth.append(dict(frame=k, older=hist, probability=p))
        if u < p or b < 0.13:
            y[onset : onset + int(5 + 10 * w)] = 1 if u < p else (0 if b < 0.07 else 2)
    return Recording(
        f"synthetic_{split}_{index:02}", split, x, scores, y, dict(vocab=VOCAB, scenario=scenario)
    ), truth


def generate(root, seed, scenario, smoke):
    settings = dict(
        mode="synthetic", scenario=scenario, seed=seed, seconds=45 if smoke else 180, smoke=smoke
    )
    for split, count in [("train", 6 if smoke else 12), ("test", 3 if smoke else 4)]:
        records = []
        for i in range(count):
            r, truth = simulate(i, split, settings["seconds"], seed, scenario)
            records.append(save(r, root / split))
            write(root / "simulation_truth" / (r.id + ".json"), truth)
        write(root / (split + ".json"), dict(**settings, sha=hashobj(settings), records=records))
