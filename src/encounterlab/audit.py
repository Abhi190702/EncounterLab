"""Prepare aligned feature, support and outcome tables for each split."""

import numpy as np
import pandas as pd

from .data import restore
from .features import cohort
from .store import read, require, table, write


def build(data, split, out, cut):
    manifest = read(data / f"{split}.json")
    items = manifest["records"]
    require(len(set(i["id"] for i in items)) == len(items) and items, "Repeated or missing recording")
    groups = []
    stats = []
    for item in items:
        r = restore(data / split, item)
        require(r.split == split, "Split mismatch")
        groups.append(cohort(r, cut))
        stats.append(
            dict(
                recording_id=r.id,
                frames=len(r.labels),
                missing_scores=np.isnan(r.scores).sum(),
                **dict(
                    zip(
                        ["p05", "median", "p95"],
                        np.nanquantile(r.scores, [0.05, 0.5, 0.95]),
                        strict=True,
                    )
                ),
                **{f"frames_{k}": (r.labels == v).sum() for k, v in r.metadata["vocab"].items()},
            )
        )
    c, f, t = [pd.concat([g[i] for g in groups], ignore_index=True) for i in range(3)]
    mode = manifest["mode"]
    for key, x in [
        ("candidates", c[["anchor_id", "recording_id", "frame", "time_s"]]),
        ("eligibility", c),
        ("features", f),
        ("outcomes", t),
        ("quality", pd.DataFrame(stats)),
    ]:
        write(out / (key + ".csv"), x.assign(mode=mode))
    merged = join(c, t)
    for name, df in [
        ("exclusions", merged[~merged.eligible]),
        ("censored", merged[merged.eligible & merged.primary_y.isna()]),
    ]:
        if len(df):
            write(out / (name + ".csv"), df.assign(mode=mode))
    valid = merged[merged.eligible & merged.primary_y.notna()]
    positive = valid[valid.primary_y == 1]
    counts = dict(
        mode=mode,
        recordings=len(items),
        frames=sum(i["frames"] for i in items),
        candidates=len(c),
        risk=int(c.risk.sum()),
        eligible=int(c.eligible.sum()),
        censored=int(c.eligible.sum() - len(valid)),
        scored=len(valid),
        groups=valid.recording_id.nunique(),
        positive_groups=positive.recording_id.nunique(),
        positives=len(positive),
        events=valid.primary_status.value_counts().to_dict(),
        cutoff=cut,
        reasons=c[c.risk].reason.value_counts().to_dict(),
    )
    write(out / "counts.json", counts)
    write(out / "schema.csv", groups[0][3])
    print(split, counts, flush=True)
    return counts


def join(left, right):
    require(set(left.anchor_id) == set(right.anchor_id), "Mismatched anchor keys")
    return left.merge(right, on="anchor_id", validate="one_to_one", suffixes=("", "_aux"))


def matrix(out, target="primary"):
    c = table(out / "eligibility.csv")
    t = table(out / "outcomes.csv").drop(columns="mode")
    f = table(out / "features.csv").drop(columns="mode")
    d = join(c, t)
    d = join(d[d.eligible], f)
    d["y"] = d[target + "_y"]
    d["status"] = d[target + "_status"]
    d["delay"] = d[target + "_delay"]
    return d[d.y.notna()].reset_index(drop=True)


def inspect_pack(folder, dest, seed):
    d = join(table(folder / "eligibility.csv"), table(folder / "outcomes.csv"))
    cases = {
        "quality": d.risk & ~d.eligible,
        "boundary": d.eligible & (d.primary_delay <= 3),
        **{
            i: d.eligible & (d.primary_status == i)
            for i in ["investigation_first", "no_social_onset", "attack_first", "mount_first"]
        },
    }
    rows = []
    for name, mask in cases.items():
        rows.append(d[mask].sample(n=min(7, int(mask.sum())), random_state=seed).assign(selection=name))
    pack = pd.concat(rows).drop_duplicates("anchor_id")
    write(dest / "training.csv", pack)
    write(
        dest / "selection.json",
        dict(seed=seed, method="up to seven uniform per category, deduplicated", human_review="pending"),
    )


def gate(c):
    return (
        c["groups"] >= 8
        and c["positive_groups"] >= 4
        and c["positives"] >= 100
        and c["scored"] > c["positives"]
    )
