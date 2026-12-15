"""Descriptive checks on committed results only."""

import numpy as np
import pandas as pd

from .audit import join
from .store import read, require, table, write


def supplementary(run, checks):
    root = run / "evaluation"
    report = run / "reports"
    edges = read(run / "strata.json")["edges"]
    coverage = []
    for split in ["train", "test"]:
        for variant in ["low", "main", "high"]:
            path = run / "cohort" / split / variant
            c = read(path / "counts.json")
            coverage.append(dict(split=split, **{k: v for k, v in c.items() if not isinstance(v, dict)}))
            d = join(table(path / "eligibility.csv"), table(path / "outcomes.csv"))
            d = d[d.risk].copy()
            d["distance_band"] = (
                pd.cut(d.distance, [-np.inf, *sorted(set(edges)), np.inf])
                .astype(str)
                .fillna("unavailable")
            )
            for key in ["recording_id", "distance_band", "primary_status"]:
                x = (
                    d.groupby([key, "mode"], dropna=False, observed=True)
                    .eligible.agg(["sum", "size", "mean"])
                    .reset_index()
                )
                write(
                    report / "selection" / f"{split}_{variant}_{key}.csv",
                    x.rename(columns=dict(size="at_risk", sum="eligible", mean="retention")),
                )
    write(report / "retention.csv", pd.DataFrame(coverage))
    primary = table(root / "primary/predictions.csv")
    delays = primary[primary.delay.notna()].copy()
    delays["seconds"] = delays.delay / 30
    write(report / "delays.csv", delays[["mode", "recording_id", "frame", "status", "seconds"]])
    for k, x in checks.items():
        if "delta" not in x:
            continue
        p = table(root / k / "predictions.csv")
        effects = table(root / k / "recording_effects.csv")
        require(
            len(p) == x["n"]
            and int(p.y.sum()) == x["positives"]
            and np.isclose(effects.delta.mean(), x["delta"])
            and np.isclose((effects.M1 - effects.M2).mean(), x["delta"]),
            "Contrast mismatch",
        )
        if k.startswith("perm"):
            orig = table(root / "ordered/predictions.csv")
            require(
                p.anchor_id.equals(orig.anchor_id) and np.allclose(p.M1, orig.M1),
                "Order subset mismatch",
            )
        if k in ("early", "late", "primary_common", "late_common", "early_common"):
            a = primary.set_index("anchor_id").loc[p.anchor_id]
            require(
                np.array_equal(a[["M1", "M2"]].to_numpy(), p[["M1", "M2"]].to_numpy()),
                "Shift refit error",
            )
    return pd.DataFrame(coverage), delays
