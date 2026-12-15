"""Development, lock and access ledger for the fixed Task 1 study."""

import importlib.metadata as md
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator
from threadpoolctl import threadpool_limits

from .audit import build, gate, inspect_pack, matrix
from .data import _convert, verify
from .models import complete, fit, forecast, metrics, shuffle
from .store import digest, hashobj, now, read, require, table, write

ROOT = Path(__file__).parent
VARIANTS = [
    "primary",
    "short",
    "long",
    "low",
    "high",
    "logistic",
    "ordered",
    "perm17",
    "perm29",
    "perm41",
]


class Runtime(BaseModel):
    model_config = ConfigDict(extra="forbid")
    threads: int = Field(2, ge=1, le=4)


class StudyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[1] = 1
    seed: int = Field(2027, ge=0, le=2**31 - 1)
    cutoff: float = Field(0.5, gt=0.3, lt=0.7)
    leaves: tuple[int, ...] = (7, 15)
    iterations: int = Field(60, ge=1, le=200)
    runtime: Runtime = Runtime()

    @field_validator("leaves")
    @classmethod
    def valid(cls, v):
        require(
            0 < len(v) <= 4 and tuple(sorted(set(v))) == v and min(v) >= 2 and max(v) <= 31,
            "Invalid leaf grid",
        )
        return v


def sources():
    files = [
        "store.py",
        "features.py",
        "data.py",
        "models.py",
        "audit.py",
        "synthetic.py",
        "study.py",
        "protocol.md",
    ]
    return {name: digest(ROOT / name) for name in files}


def environment():
    return {
        x: md.version(x)
        for x in (
            "numpy",
            "pandas",
            "scikit-learn",
            "scipy",
            "ijson",
            "skops",
            "threadpoolctl",
            "pydantic",
            "matplotlib",
            "streamlit",
        )
    }


def git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def stage(run, name, **extra):
    write(run / "stage_status.json", dict(stage=name, at=now(), human_review="pending", **extra))


def setup(data, run, cfg):
    meta = read(data / "train.json")
    identity = dict(
        science=cfg.model_dump(exclude={"runtime"}),
        source=sources(),
        data=digest(data / "train.json"),
        environment=environment(),
    )
    if (run / "manifest.json").exists():
        require(
            read(run / "manifest.json")["identity"] == hashobj(identity),
            "Changed inputs or code. Start a new run.",
        )
        return
    write(
        run / "manifest.json",
        dict(
            schema=1,
            created=now(),
            identity=hashobj(identity),
            mode=meta["mode"],
            run=run.name,
            parent=None,
        ),
    )
    write(
        run / "provenance.json",
        dict(
            **identity,
            platform=platform.platform(),
            python=platform.python_version(),
            command=[Path(a).name if "/" in a or "\\" in a else a for a in sys.argv],
            git=git("rev-parse", "HEAD"),
            dirty=bool(git("status", "--porcelain")),
        ),
    )
    write(run / "data_manifest.json", meta)
    write(run / "cache.local", str(data.resolve()))
    write(run / "effective_config.json", cfg.model_dump())
    write(run / "protocol.md", (ROOT / "protocol.md").read_bytes())
    stage(run, "protocol_draft")


def files(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def checkpoint(folder, action):
    mark = folder / "done.json"
    if mark.exists():
        saved = read(mark)
        require(
            saved["files"] == {k: v for k, v in files(folder).items() if k != "done.json"},
            "Stale checkpoint",
        )
        return
    start = time.monotonic()
    action()
    write(mark, dict(seconds=time.monotonic() - start, files=files(folder)))


def prepare_tables(data, run, cfg, split, pilot=False):
    dest = run / "cohort" / split
    for name, cut in [("main", cfg.cutoff), ("low", 0.3), ("high", 0.7)]:
        if pilot and name != "main":
            break
        p = dest / name
        checkpoint(p, lambda p=p, cut=cut: build(data, split, p, cut))
    return read(dest / "main/counts.json")


def dataset(run, split, key, schema):
    folder = run / "cohort" / split / (key if key in ("low", "high") else "main")
    d = matrix(folder, key if key in ("short", "long") else "primary")
    require(list(table(folder / "schema.csv").name) == list(schema.name), "Schema changed")
    if key == "ordered" or key.startswith("perm"):
        d = d.loc[complete(d, schema)].reset_index(drop=True)
        if key.startswith("perm") and len(d):
            d = shuffle(d, schema, int(key[4:]) + (10000 if split == "test" else 0))
    return d


def develop(data: Path, run: Path, cfg: StudyConfig, pilot=False):
    setup(data, run, cfg)
    if (run / "freeze/protocol_lock.json").exists():
        check_lock(run, data)
        return True
    meta = read(run / "data_manifest.json")
    summary = prepare_tables(data, run, cfg, "train", pilot)
    folder = run / "cohort/train/main"
    inspect_pack(folder, run / "inspection", cfg.seed)
    write(run / "feature_manifest.csv", (folder / "schema.csv").read_bytes())
    stage(run, "real_data_audited" if meta["mode"] == "CalMS21" else "synthetic_validation")
    if pilot:
        return False
    if meta["mode"] == "CalMS21" and not gate(summary):
        write(run / "reports/feasibility.md", "# Insufficient development support\n\n" + str(summary))
        return False
    schema = table(run / "feature_manifest.csv")
    train = dataset(run, "train", "primary", schema)
    positive = train.loc[train.toward > 0, "toward"]
    write(
        run / "strata.json",
        dict(
            edges=train.distance.quantile([1 / 3, 2 / 3]).tolist(),
            speed=float(positive.median()) if len(positive) else 1.0,
        ),
    )
    with threadpool_limits(limits=cfg.runtime.threads):
        for key in VARIANTS:
            out = run / "development" / key

            def job(key=key, out=out):
                d = dataset(run, "train", key, schema)
                if d.recording_id.nunique() < 3 or d.y.nunique() < 2:
                    write(
                        out / "unsupported.json", dict(reason="Insufficient groups or classes", n=len(d))
                    )
                    return
                fit(d, schema, out, cfg, key)

            checkpoint(out, job)
    require(
        (run / "development/primary/selected_models.json").exists(), "Unsupported primary development"
    )
    write(
        run / "split_manifest.json",
        dict(
            assignment=table(run / "development/primary/fold_assignments.csv").to_dict("records"),
            seed=cfg.seed,
            unit="recording",
            test="official test held back" if meta["mode"] == "CalMS21" else "synthetic",
        ),
    )
    stage(run, "development_complete")
    return True


def snapshot(run, data):
    manifest = read(run / "manifest.json")
    cfg = StudyConfig(**read(run / "effective_config.json"))
    ident = dict(
        science=cfg.model_dump(exclude={"runtime"}),
        source=sources(),
        data=digest(data / "train.json"),
        environment=environment(),
    )
    require(
        hashobj(ident) == manifest["identity"]
        and read(data / "train.json") == read(run / "data_manifest.json"),
        "Stale study identity",
    )
    require(digest(run / "protocol.md") == digest(ROOT / "protocol.md"), "Protocol mismatch")
    for i in read(run / "data_manifest.json")["records"]:
        require(digest(data / "train" / i["file"]) == i["sha"], "Changed data")
    return dict(
        identity=manifest["identity"],
        schema=digest(run / "feature_manifest.csv"),
        protocol=digest(run / "protocol.md"),
        settings=ident["science"],
        sources=ident["source"],
        data=ident["data"],
        models=files(run / "development"),
        training=files(run / "cohort/train"),
        thresholds=read(run / "strata.json"),
        splits=digest(run / "split_manifest.json"),
        variants=VARIANTS,
    )


def freeze(run, data):
    lock = run / "freeze/protocol_lock.json"
    if lock.exists():
        return check_lock(run, data)
    require(read(run / "stage_status.json")["stage"] == "development_complete", "Development incomplete")
    for key in VARIANTS:
        checkpoint(run / "development" / key, lambda: require(False, "Missing model checkpoint"))
    state = snapshot(run, data)
    write(
        lock,
        dict(locked=now(), description=(run / "protocol.md").read_text(encoding="utf8"), state=state),
    )
    write(run / "freeze/file_hashes.json", {"protocol_lock.json": digest(lock)})
    stage(run, "protocol_frozen")


def check_lock(run, data):
    lock = run / "freeze/protocol_lock.json"
    require(
        lock.exists() and digest(lock) == read(run / "freeze/file_hashes.json")["protocol_lock.json"],
        "No intact protocol lock",
    )
    require(
        hashobj(snapshot(run, data)) == hashobj(read(lock)["state"]),
        "Lock no longer matches scientific inputs",
    )


def assess(run, key, d, cfg):
    out = run / "evaluation" / key
    if not len(d):
        write(out / "metrics.json", dict(reason="No scored anchors", n=0))
        return
    stats, effects = metrics(d, cfg.seed)
    write(out / "predictions.csv", d)
    write(out / "recording_effects.csv", effects)
    write(out / "metrics.json", stats)


def sensitivity(run, cfg):
    base = table(run / "evaluation/primary/predictions.csv")
    targets = (
        table(run / "cohort/test/main/outcomes.csv")
        .set_index("anchor_id")
        .loc[base.anchor_id]
        .reset_index()
    )
    common = targets.early_y.notna() & targets.late_y.notna()
    ledger = {}
    for key in ("early", "late"):
        keep = targets[key + "_y"].notna()
        ledger[key] = dict(
            lost=int((~keep).sum()),
            original=base.loc[~keep, "status"].value_counts().to_dict(),
            reasons=targets.loc[~keep, key + "_status"].value_counts().to_dict(),
        )
        pred = base.copy()
        for field in ("y", "delay", "status"):
            pred[field] = targets[key + "_" + field]
        assess(run, key, pred[keep], cfg)
        assess(run, key + "_common", pred[common], cfg)
    write(run / "evaluation/shift_exclusions.json", ledger)
    assess(run, "primary_common", base[common], cfg)
    strata = read(run / "strata.json")
    tiers = np.searchsorted(strata["edges"], base.distance)
    for i in range(3):
        assess(run, "distance" + str(i + 1), base[tiers == i], cfg)
    assess(
        run,
        "approach_like",
        base[(tiers == 0) & (base.closing > 0) & (base.toward > strata["speed"]) & (base.support9 == 1)],
        cfg,
    )
    write(
        run / "inspection/errors.csv", base.assign(error=(base.y - base.M2).abs()).nlargest(20, "error")
    )
    write(
        run / "evaluation/sensitivities.json",
        {p.parent.name: read(p) for p in (run / "evaluation").glob("*/metrics.json")},
    )


def evaluate(run, data):
    check_lock(run, data)
    marker = run / "completed.json"
    if marker.exists():
        require(read(marker)["results"] == files(run / "evaluation"), "Result integrity failure")
        return
    cfg = StudyConfig(**read(run / "effective_config.json"))
    meta = read(run / "data_manifest.json")
    start = time.monotonic()
    if meta["mode"] == "CalMS21":
        archive = Path((data / "archive.local").read_text(encoding="utf8"))
        require(verify(archive) == meta["sha"], "Archive identity changed")
    ledger = run / "logs/access.json"
    write(
        ledger,
        (read(ledger) if ledger.exists() else [])
        + [dict(at=now(), lock=digest(run / "freeze/protocol_lock.json"), mode=meta["mode"])],
    )
    test = (
        _convert(archive, data, "test", meta["sha"])
        if meta["mode"] == "CalMS21"
        else read(data / "test.json")
    )
    require(
        meta["sha"] == test["sha"]
        and not set(i["id"] for i in meta["records"]) & set(i["id"] for i in test["records"]),
        "Test split identity",
    )
    write(run / "test_manifest.json", test)
    prepare_tables(data, run, cfg, "test")
    schema = table(run / "feature_manifest.csv")
    with threadpool_limits(limits=cfg.runtime.threads):
        for key in VARIANTS:
            model = run / "development" / key
            if (model / "unsupported.json").exists():
                write(run / "evaluation" / key / "metrics.json", read(model / "unsupported.json"))
                continue
            d = dataset(run, "test", key, schema)
            assess(run, key, forecast(d, schema, model) if len(d) else d, cfg)
    require((run / "evaluation/primary/predictions.csv").exists(), "No scored test rows")
    sensitivity(run, cfg)
    write(marker, dict(seconds=time.monotonic() - start, at=now(), results=files(run / "evaluation")))
    stage(run, "heldout_evaluated")
