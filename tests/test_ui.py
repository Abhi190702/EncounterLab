import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

import encounterlab
from encounterlab.player import replay
from encounterlab.synthetic import simulate

UI = Path(encounterlab.__file__).with_name("ui.py")


def test_empty(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENCOUNTER_RUN", raising=False)
    app = AppTest.from_file(str(UI), default_timeout=90).run()
    assert not app.exception and any("Explore" in x.value for x in app.title) and app.button


def test_forecast_payload():
    r, _ = simulate(1, "train", 10, 22, "history_signal")
    import json

    for review, n in [(False, 61), (True, 91)]:
        html = replay(r, 60, review)
        obj = json.loads(html.split("const data=")[1].split(",el=")[0])
        assert len(obj["p"]) == len(obj["y"]) == n


def check_run(path):
    os.environ["ENCOUNTER_RUN"] = str(path.resolve())
    app = AppTest.from_file(str(UI), default_timeout=120).run()
    assert not app.exception
    assert any("SYNTHETIC" in c.value for c in app.caption)

    def change(label):
        app.sidebar.radio[0].set_value(label).run()
        assert not app.exception

    change("Data and quality")
    app.main.selectbox[1].select("low").run()
    app.main.selectbox[2].select_index(1).run()
    assert not app.exception
    change("Encounter explorer")
    app.main.selectbox[1].select_index(1).run()
    assert not app.exception
    app.main.radio[0].set_value("Retrospective review").run()
    assert not app.exception and any("Simulated label" in m.value for m in app.markdown)
    change("Comparisons")
    change("Reports")
    assert len(app.get("download_button")) >= 7
    print(
        "Observed run, synthetic label, eligibility filters, recording change, review, comparisons, exports"
    )


if __name__ == "__main__":
    import sys

    check_run(Path(sys.argv[1]))
