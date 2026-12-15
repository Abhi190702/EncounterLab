"""Local, atomic run storage."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(p, method="sha256"):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, method).hexdigest()


def encode(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(str(type(x)))


def dumps(x):
    return json.dumps(x, default=encode, allow_nan=False, sort_keys=True, indent=2)


def hashobj(x):
    return hashlib.sha256(dumps(x).encode()).hexdigest()


@contextmanager
def temp(p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=p.parent, suffix=p.suffix)
    os.close(fd)
    try:
        yield Path(name)
        os.replace(name, p)
    finally:
        Path(name).unlink(missing_ok=True)


def write(p, x):
    with temp(p) as tmp:
        if isinstance(x, pd.DataFrame):
            x.to_csv(tmp, index=False)
        elif isinstance(x, bytes):
            tmp.write_bytes(x)
        else:
            tmp.write_text(x if isinstance(x, str) else dumps(x), encoding="utf8")


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def table(p):
    return pd.read_csv(p, float_precision="round_trip", dtype={"recording_id": str})


def require(test, reason):
    if not test:
        raise ValueError(reason)
