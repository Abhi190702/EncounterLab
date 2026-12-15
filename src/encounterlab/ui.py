"""EncounterLab study viewer. No test access before evaluation or automatic fitting."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from encounterlab.data import restore
from encounterlab.player import replay
from encounterlab.reporting import fmt, interval
from encounterlab.store import digest, read, table

st.set_page_config(page_title="EncounterLab", page_icon="◉", layout="wide")
st.html("""<style>.block-container{max-width:1160px;padding-top:3rem}h1,h2,h3{letter-spacing:-.025em}
[data-testid=stMetric]{border-top:3px solid #178779;padding:12px 0}
[data-testid=stSidebar]{border-right:1px solid #8da2b144}
</style>""")
st.sidebar.title("EncounterLab")
st.sidebar.caption("Social movement  /  Task 1")
entry = os.environ.get("ENCOUNTER_RUN")
root = Path(entry).resolve().parent if entry else Path("runs").resolve()
choices = [
    p
    for p in sorted(root.glob("*"))
    if (p / "manifest.json").is_file() and (p / "stage_status.json").exists()
]
if not choices:
    st.title("Explore your first forecast")
    st.write("Run a generated example locally. The simulation uses two sets of tracked coordinates.")
    st.code("encounterlab demo --output runs/demo --seed 2027")
    if st.button("Build small offline demo"):
        with st.spinner("Fitting simulated recordings"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "encounterlab",
                    "demo",
                    "--smoke",
                    "--output",
                    str(root / "quick"),
                ],
                check=True,
            )
        st.rerun()
    st.stop()
run = st.sidebar.selectbox(
    "Study run",
    choices,
    index=choices.index(Path(entry)) if entry and Path(entry) in choices else 0,
    format_func=lambda p: p.name,
)
status = read(run / "stage_status.json")
meta = read(run / "data_manifest.json")
ready = status["stage"] == "heldout_evaluated" and (run / "completed.json").exists()
label = (
    "SYNTHETIC  /  " + meta["scenario"]
    if meta["mode"] == "synthetic"
    else "CalMS21  /  Public pose data"
)
page = st.sidebar.radio(
    "Workspace", ["Overview", "Data and quality", "Encounter explorer", "Comparisons", "Reports"]
)
st.sidebar.divider()
st.sidebar.caption("Review pending  ·  Local workspace")
st.caption(label + "     •     " + status["stage"].replace("_", " ").title())
if ready:
    results = run / "evaluation"
    s = read(results / "primary/metrics.json")
if page == "Overview":
    st.title("What happens next?")
    st.subheader("Does earlier intruder movement help forecast a new investigation?")
    st.write(
        "After one second marked Other, predict whether the resident’s first social onset in the next second will be investigation. The two forecasts share current pose, recent movement and the resident’s history."
    )
    if ready:
        cols = st.columns(4)
        for c, k, n in zip(
            cols,
            ["Recordings scored", "Scored cutoffs", "Investigation first", "Brier gain"],
            [s["recordings"], s["n"], s["positives"], fmt(s["delta"])],
            strict=True,
        ):
            c.metric(k, n)
        st.write("95% paired recording interval  ·  " + interval(s))
        st.caption(
            "Positive values favor adding 1.8 seconds of earlier intruder movement. An interval crossing zero leaves the direction uncertain."
        )
        if (run / "figures/paired.png").exists():
            st.image(str(run / "figures/paired.png"), width="stretch")
    else:
        st.info("Evaluation pending. The test outcomes are unavailable.")
    st.caption(
        "This retrospective forecast requires earlier expert labels. It cannot establish intent or causality."
    )
elif page in ("Data and quality", "Encounter explorer"):
    st.title(page)
    split = st.selectbox("Split", ["train", "test"] if ready else ["train"], index=int(ready))
    base = run / "cohort" / split
    q = (
        st.selectbox(
            "Saved quality rule",
            [x for x in ["main", "low", "high"] if (base / x / "counts.json").exists()],
        )
        if page == "Data and quality"
        else "main"
    )
    base = base / q
    if not (base / "counts.json").exists():
        st.info("Cohort tables are pending.")
        st.stop()
    c = read(base / "counts.json")
    d = table(base / "eligibility.csv")
    if page == "Data and quality":
        st.write(
            f"Point threshold {c['cutoff']}. Scores reflect estimator confidence. They do not establish landmark accuracy."
        )
        st.bar_chart(
            pd.Series({k: c[k] for k in ["candidates", "risk", "eligible", "censored", "scored"]}),
            horizontal=True,
        )
        st.write(c["events"])
        rec = st.selectbox("Recording", ["All", *sorted(d.recording_id.unique())])
        qtab = table(base / "quality.csv")
        if rec != "All":
            d = d[d.recording_id == rec]
            qtab = qtab[qtab.recording_id == rec]
        st.dataframe(qtab)
        reason = st.selectbox("Quality decision", ["All", *sorted(d.reason.unique())])
        if reason != "All":
            d = d[d.reason == reason]
        st.dataframe(d)
    else:
        view = st.radio("Time shown", ["Forecast", "Retrospective review"], horizontal=True)
        review = view != "Forecast"
        if (
            split == "train"
            and (run / "inspection/training.csv").exists()
            and st.checkbox("Inspection sample only", value=True)
        ):
            d = d[d.anchor_id.isin(table(run / "inspection/training.csv").anchor_id)]
        else:
            d = d[d.eligible]
        if d.empty:
            st.info("No available cutoffs.")
            st.stop()
        rec = st.selectbox("Recording", sorted(d.recording_id.unique()))
        d = d[d.recording_id == rec]
        frame = st.selectbox("Cutoff frame", list(d.frame))
        row = d[d.frame == frame].iloc[0]
        st.caption(
            f"Coordinate rendering  ·  30 Hz  ·  {frame / 30:.2f} s  ·  {row.reason}  ·  raw estimates"
        )
        cache = Path(
            os.environ.get("ENCOUNTER_CACHE") or (run / "cache.local").read_text(encoding="utf8")
        )
        index = meta if split == "train" else read(run / "test_manifest.json")
        info = next(i for i in index["records"] if i["id"] == rec)
        try:
            r = restore(cache / split, info)
        except (OSError, ValueError):
            st.warning("Restore original arrays or set ENCOUNTER_CACHE to their new location.")
            st.stop()
        st.iframe(replay(r, int(frame), review), alt="Resident and intruder pose replay")
        st.caption(
            "Timeline   ·   Blue-grey Other   ·   Green Investigation   ·   Red Attack   ·   Violet Mount. The orange tick marks the forecast."
        )
        if review:
            from encounterlab.video import matched_video

            try:
                video = matched_video(cache, info)
                if video:
                    st.video(str(video), start_time=(int(frame) - 60) / 30, end_time=int(frame) / 30 + 1)
            except (OSError, ValueError, KeyError, ImportError) as exc:
                st.warning(f"Cannot verify mapped video. {exc}")
            targets = table(base / "outcomes.csv")
            st.write(
                "Expert annotation" if meta["mode"] != "synthetic" else "Simulated label",
                targets.loc[targets.anchor_id == row.anchor_id, "primary_status"].item(),
            )
        if st.checkbox("Show model forecasts", value=split == "test"):
            path = (
                results / "primary/predictions.csv"
                if split == "test"
                else run / "development/primary/oof_predictions.csv"
            )
            if path.exists():
                p = table(path)
                z = p[p.anchor_id == row.anchor_id]
                if len(z):
                    st.dataframe(z[["P", "M0", "M1", "M2"]], hide_index=True)
                else:
                    st.caption("No scored forecast for this cutoff.")
            else:
                st.caption("Development pending.")
elif not ready:
    st.info("Available after evaluation.")
elif page == "Comparisons":
    st.title("How much does history add?")
    st.write(
        "P uses training prevalence. M0 uses current pose, resident history and quality. M1 adds the latest 0.2 s of intruder movement. M2 includes the preceding 1.8 s."
    )
    st.dataframe(pd.DataFrame(s["models"]).T)
    st.caption("Primary comparison · M1 minus M2, equal recording weights")
    st.dataframe(table(results / "primary/recording_effects.csv"))
    st.subheader("Development")
    st.dataframe(table(run / "development/primary/cv_scores.csv"))
    st.write(
        {k: v["parameter"] for k, v in read(run / "development/primary/selected_models.json").items()}
    )
    st.subheader("Secondary checks")
    st.dataframe(
        pd.DataFrame(
            [
                dict(
                    check=k,
                    cutoffs=v["n"],
                    gain=v.get("delta"),
                    limits=interval(v),
                    note=v.get("reason", ""),
                )
                for k, v in read(results / "sensitivities.json").items()
            ]
        )
    )
    for key in ("calibration", "sensitivity"):
        path = run / "figures" / (key + ".png")
        if path.exists():
            st.image(str(path))
else:
    st.title("Reports and reproducibility")
    st.write(
        "Data from Sun et al., CalMS21, or labeled simulations. The local protocol is frozen. Student inspection remains pending."
    )
    st.caption("Source digest  ·  " + meta["sha"])
    st.code(f'encounterlab report --run "{run}"')
    st.json(read(run / "provenance.json"), expanded=False)
    for name in [
        "reports/report.html",
        "reports/poster.md",
        "reports/report.md",
        "feature_manifest.csv",
        "protocol.md",
        "evaluation/primary/recording_effects.csv",
        "evaluation/sensitivities.json",
        "inspection/training.csv",
    ] + ["figures/" + p.name for p in sorted((run / "figures").glob("*.svg"))]:
        path = run / name
        if path.is_file():
            st.download_button(
                "Download " + path.name,
                path.read_bytes(),
                file_name=run.name + "-" + path.name,
                key=name + digest(path)[:8],
            )
