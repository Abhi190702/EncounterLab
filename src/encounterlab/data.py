"""CaltechDATA Task 1. Stream groups without materializing whole splits."""

import hashlib
import shutil
import stat
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import ijson
import numpy as np
import requests

from .store import digest, now, read, require, temp, write

NAME = "task1_classic_classification.zip"
BASE = "https://data.caltech.edu/records/s0vdx-0k302"
SIZE = 457357950
MD5 = "8a02654fddae28614ee24a6a082261b8"
VOCAB = {"attack": 0, "investigation": 1, "mount": 2, "other": 3}
ROLES = ("resident", "intruder")
POINTS = ("nose", "left ear", "right ear", "neck", "left hip", "right hip", "tail base")


def verify(path):
    require(
        path.stat().st_size == SIZE and digest(path, "md5") == MD5, "Task 1 size or checksum mismatch"
    )
    with zipfile.ZipFile(path) as z:
        names = set()
        for obj in z.infolist():
            key = obj.filename
            require(
                key not in names
                and not key.startswith("/")
                and not set(key.split("/")) & {"..", "."}
                and "\\" not in key
                and ":" not in key
                and not stat.S_ISLNK(obj.external_attr >> 16)
                and obj.file_size <= max(1, obj.compress_size) * 500,
                "Unsafe archive member",
            )
            names.add(key)
        require(sum(i.file_size for i in z.infolist()) < 12_000_000_000, "Expansion limit")
        for split in ["train", "test"]:
            require(member(split) in names, "Missing raw member")
    return digest(path)


def member(split):
    return f"task1_classic_classification/calms21_task1_{split}.json"


def fetch(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for suffix, url in [
        ("record.json", BASE + "/export/json"),
        ("readme.md", BASE + "/files/readme.md?download=1"),
    ]:
        if not (out / suffix).exists():
            with requests.get(url, timeout=30, stream=True) as r:
                r.raise_for_status()
                payload = r.raw.read(2000001, decode_content=True)
                require(len(payload) <= 2000000 and b"<html" not in payload.lower(), "Invalid metadata")
                write(out / suffix, payload)
    meta = read(out / "record.json")
    entries = meta["files"]["entries"]
    require(
        entries["readme.md"]["checksum"] == "md5:" + digest(out / "readme.md", "md5"), "README checksum"
    )
    entry = entries[NAME]
    url = entry["links"]["content"]
    require(
        url == "https://data.caltech.edu/api/records/s0vdx-0k302/files/" + NAME + "/content"
        and entry["size"] == SIZE
        and entry["checksum"] == "md5:" + MD5,
        "Unexpected source release",
    )
    path = out / NAME
    if not path.exists():
        require(shutil.disk_usage(out).free > SIZE, "Insufficient storage")
        part = out / (NAME + ".part")
        require(not part.is_symlink(), "Unsafe download target")
        for attempt in range(3):
            pos = part.stat().st_size if part.exists() else 0
            if pos == SIZE:
                break
            try:
                with requests.get(
                    url,
                    stream=True,
                    timeout=(15, 60),
                    headers={"Range": f"bytes={pos}-", "Accept-Encoding": "identity"},
                    allow_redirects=False,
                ) as r:
                    require(
                        r.status_code in (200, 206) and "html" not in r.headers.get("Content-Type", ""),
                        "Invalid response",
                    )
                    if r.status_code == 200:
                        pos = 0
                    else:
                        require(
                            r.headers["Content-Range"].startswith(f"bytes {pos}-"),
                            "Incorrect resume position",
                        )
                    with part.open("ab" if pos else "wb") as f:
                        for chunk in r.iter_content(2**20):
                            require(f.tell() + len(chunk) <= SIZE, "Download exceeds expected size")
                            f.write(chunk)
                            if f.tell() % (16 * 2**20) < 2**20:
                                print(f"{f.tell()}/{SIZE}", flush=True)
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2)
        try:
            verify(part)
        except ValueError:
            if part.exists() and part.stat().st_size >= SIZE:
                part.replace(out / (NAME + ".invalid"))
            raise
        part.replace(path)
    sha = verify(path)
    write(
        out / "source.json",
        dict(
            retrieved=now(),
            url=url,
            sha256=sha,
            md5=MD5,
            record=digest(out / "record.json"),
            rights=meta["metadata"]["rights"],
        ),
    )
    print(sha)


@dataclass(frozen=True)
class Recording:
    id: str
    split: str
    positions: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    metadata: dict
    fps: int = 30

    def __post_init__(self):
        n = len(self.labels)
        require(
            self.id and self.split in ("train", "test") and self.fps == 30 and n > 0,
            "Unknown recording clock or role",
        )
        require(
            self.positions.shape == (n, 2, 7, 2)
            and self.scores.shape == (n, 2, 7)
            and self.labels.shape == (n,),
            "Inconsistent shape",
        )
        require(
            self.labels.dtype.kind in "iu" and np.isin(self.labels, [-1, 0, 1, 2, 3]).all(),
            "Invalid label",
        )
        require(
            not np.isinf(self.positions).any() and not ((self.scores < 0) | (self.scores > 1)).any(),
            "Invalid scores or coordinates",
        )
        require(
            self.metadata["vocab"] == VOCAB and tuple(self.metadata.get("roles", ROLES)) == ROLES,
            "Vocabulary or role mismatch",
        )
        for a in (self.positions, self.scores, self.labels):
            a.setflags(write=False)

    @property
    def frames(self):
        return np.arange(len(self.labels))

    @property
    def seconds(self):
        return self.frames / self.fps

    @property
    def missing(self):
        return self.labels == -1


def native(stream, split):
    seen = set()
    events = ijson.basic_parse(stream, use_float=True)
    require(next(events)[0] == "start_map", "Expected annotator groups")
    for event, group in events:
        if event == "end_map":
            break
        require(event == "map_key" and next(events)[0] == "start_map", "Expected group")
        for kind, key in events:
            if kind == "end_map":
                break
            require(kind == "map_key" and key not in seen, "Duplicate or invalid recording")
            seen.add(key)
            builder = ijson.ObjectBuilder()
            depth = 0
            for typ, v in events:
                require(typ != "boolean", "Invalid boolean")
                builder.event(typ, v)
                depth += int(typ.startswith("start_")) - int(typ.startswith("end_"))
                if depth == 0:
                    break
            data = builder.value
            require(
                isinstance(data, dict)
                and {"keypoints", "scores", "metadata", "annotations"} <= data.keys(),
                "Expected keypoints, scores, metadata, annotations",
            )

            def numeric(field, data=data):
                a = np.asarray(data[field])
                if a.dtype.kind == "O":
                    require(
                        all(x is None or type(x) in (float, int) for x in a.flat),
                        "Invalid numeric token",
                    )
                else:
                    require(a.dtype.kind in "iuf", "Invalid numeric type")
                return a.astype(float)

            xy = numeric("keypoints")
            labels = numeric("annotations")
            require(
                np.isin(labels[~np.isnan(labels)], list(VOCAB.values())).all(), "Invalid annotation code"
            )
            require(xy.shape == (len(labels), 2, 2, 7), "Unexpected native axes")
            yield Recording(
                key,
                split,
                xy.transpose(0, 1, 3, 2),
                numeric("scores"),
                np.nan_to_num(labels, nan=-1).astype(int),
                dict(data["metadata"], group=group),
            )
            del data, builder
    require(seen and next(events, None) is None, "No data or trailing tokens")


def save(rec, out):
    key = hashlib.sha256(rec.id.encode()).hexdigest()[:24]
    path = out / (key + ".npz")
    with temp(path) as tmp:
        np.savez(tmp, positions=rec.positions, scores=rec.scores, labels=rec.labels)
    info = dict(
        id=rec.id,
        split=rec.split,
        metadata=rec.metadata,
        frames=len(rec.labels),
        fps=30,
        roles=ROLES,
        points=POINTS,
        clock="frame/30 s",
        file=path.name,
        sha=digest(path),
    )
    write(path.with_suffix(".json"), info)
    return info


def restore(root, info):
    p = root / info["file"]
    require(
        p.is_file() and digest(p) == info["sha"],
        "Cache unavailable or changed. Restore original arrays or use --data.",
    )
    with np.load(p, allow_pickle=False) as data:
        return Recording(
            info["id"],
            info["split"],
            data["positions"],
            data["scores"],
            data["labels"],
            info["metadata"],
        )


def prepare(path, out):
    sha = verify(path)
    return _convert(path, out, "train", sha)


def _convert(path, out, split, sha):
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        print([(i.filename, i.file_size) for i in z.infolist()], flush=True)
        require(
            shutil.disk_usage(out).free > z.getinfo(member(split)).file_size + 500_000_000,
            "Insufficient cache space",
        )
        with z.open(member(split)) as f:
            records = []
            for r in native(f, split):
                records.append(save(r, out / split))
                if len(records) % 10 == 1:
                    print(split, len(records), r.id, len(r.labels), r.metadata, flush=True)
    manifest = dict(mode="CalMS21", source=NAME, sha=sha, member=member(split), records=records)
    write(out / (split + ".json"), manifest)
    write(out / "archive.local", str(path.resolve()))
    return manifest
