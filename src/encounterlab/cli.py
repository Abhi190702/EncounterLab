"""Command-line interface for local workspaces."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="encounterlab", description="Forecast annotated resident investigation"
    )
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("doctor")
    p = subs.add_parser("fetch")
    p.add_argument("--dataset", choices=["calms21-task1"], default="calms21-task1")
    p.add_argument("--output", type=Path, default=Path("data/raw"))
    p = subs.add_parser("prepare")
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("data/processed"))
    for cmd in ["study", "audit", "develop", "demo", "freeze", "evaluate", "report", "app"]:
        p = subs.add_parser(cmd)
        if cmd in ("study", "audit", "develop", "demo"):
            p.add_argument("--output", type=Path, required=True)
        else:
            p.add_argument("--run", type=Path, required=cmd != "app")
        if cmd in ("study", "audit", "develop", "freeze", "evaluate"):
            p.add_argument("--data", type=Path, required=cmd in ("study", "audit", "develop"))
        if cmd in ("study", "develop", "audit"):
            p.add_argument("--config", type=Path, default=Path(__file__).with_name("default.json"))
        if cmd == "audit":
            p.add_argument("--split", choices=["train"], default="train")
        if cmd == "evaluate":
            p.add_argument("--split", choices=["official-test"], default="official-test")
        if cmd == "app":
            p.add_argument("--port", type=int, default=8501)
        if cmd == "demo":
            p.add_argument("--seed", type=int, default=2027)
            p.add_argument(
                "--scenario",
                choices=["constant", "history_signal", "null_history"],
                default="history_signal",
            )
            p.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cmd = args.command
    if cmd == "app":
        env = dict(os.environ, ENCOUNTER_RUN=str(args.run.resolve()) if args.run else "")
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(Path(__file__).with_name("ui.py")),
                "--server.address=127.0.0.1",
                "--server.headless=true",
                "--browser.gatherUsageStats=false",
                "--server.port",
                str(args.port),
            ],
            env=env,
        )
    try:
        from .data import fetch, prepare
        from .store import read
        from .study import StudyConfig, develop, environment, evaluate, freeze
        from .synthetic import generate
    except ImportError as exc:
        parser.error(f"{exc}. Install with python -m pip install . from EncounterLab")
    if cmd == "doctor":
        import importlib.metadata as md

        with tempfile.TemporaryFile(dir="."):
            print(
                "EncounterLab",
                md.version("encounterlab"),
                sys.version,
                environment(),
                "Writable. Free bytes",
                shutil.disk_usage(".").free,
            )
        return
    if cmd == "fetch":
        fetch(args.output)
        return
    if cmd == "prepare":
        prepare(args.archive, args.output)
        return
    run = (getattr(args, "output", None) or args.run).resolve()
    if cmd in ("demo", "study", "audit", "develop"):
        if cmd == "demo":
            data = run / "cache"
            cfg = StudyConfig(
                seed=args.seed,
                iterations=5 if args.smoke else 30,
                leaves=(7,) if args.smoke else (7, 15),
            )
            if (data / "train.json").exists():
                meta = read(data / "train.json")
                if (meta["scenario"], meta["seed"], meta["smoke"]) != (
                    args.scenario,
                    args.seed,
                    args.smoke,
                ):
                    parser.error("Choose a new output for changed simulation")
            else:
                generate(data, args.seed, args.scenario, args.smoke)
        else:
            data, cfg = args.data.resolve(), StudyConfig(**read(args.config))
        ok = develop(data, run, cfg, cmd == "audit")
        if not ok or cmd == "develop":
            print(read(run / "stage_status.json"))
            return
    elif cmd != "report":
        data = args.data or Path((run / "cache.local").read_text(encoding="utf8"))
    if cmd in ("freeze", "study", "demo"):
        freeze(run, data)
    if cmd in ("evaluate", "study", "demo"):
        evaluate(run, data)
    if cmd in ("report", "study", "demo"):
        from .reporting import report

        report(run)
        print(run / "reports/report.html")
        print(f'encounterlab app --run "{run}"')
