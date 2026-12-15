"""Independent, read-only audit of delivered artifacts, using only Python's standard library."""

import base64
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def verify(run):
    def doc(p):
        return json.loads((run / p).read_text(encoding="utf8"))

    def rows(p):
        with (run / p).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    def sha(p):
        return hashlib.sha256((run / p).read_bytes()).hexdigest()

    lock = doc("freeze/protocol_lock.json")
    accesses = doc("logs/access.json")
    assert all(
        e["at"] >= lock["locked"] and e["lock"] == sha("freeze/protocol_lock.json") for e in accesses
    )
    for name, value in doc("completed.json")["results"].items():
        assert sha("evaluation/" + name) == value
    for name, value in lock["state"]["models"].items():
        assert sha("development/" + name) == value
    tr = {x["id"] for x in doc("data_manifest.json")["records"]}
    te = {x["id"] for x in doc("test_manifest.json")["records"]}
    assert not tr.intersection(te)
    stats = doc("evaluation/sensitivities.json")
    assert len(stats) == 19
    for task, m in stats.items():
        if "delta" not in m:
            assert m["reason"]
            continue
        y = rows("evaluation/" + task + "/predictions.csv")
        grouped = defaultdict(list)
        for r in y:
            assert r["recording_id"] in te
            assert (float(r["y"]) == 1) == (r["status"] == "investigation_first")
            v = [float(r[k]) for k in ["M1", "M2"]]
            assert all(0 <= p <= 1 for p in v)
            grouped[r["recording_id"]].append((float(r["y"]) - v[0]) ** 2 - (float(r["y"]) - v[1]) ** 2)
        estimate = statistics.mean(statistics.mean(z) for z in grouped.values())
        assert math.isclose(estimate, m["delta"], abs_tol=1e-12)
        assert len(y) == m["n"] and len(grouped) == m["recordings"]
    s = stats["primary"]
    html = (run / "reports/report.html").read_text(encoding="utf8")
    assert f"{s['delta']:+.5f}" in html and str(s["positives"]) in html
    images = re.findall("base64,([a-zA-Z0-9+/=]+)", html)
    assert len(images) == 5
    assert {base64.b64decode(i) for i in images} == {
        p.read_bytes() for p in (run / "figures").glob("*.png")
    }
    assert all(
        (run / "figures" / (k + ".svg")).stat().st_size > 2000 for k in doc("figures/captions.json")
    )
    print(
        run.name,
        "PASS",
        s["mode"],
        s["n"],
        s["delta"],
        s["interval"],
        "inspection",
        len(rows("inspection/training.csv")),
        "test accesses",
        len(accesses),
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        verify(Path(arg))
