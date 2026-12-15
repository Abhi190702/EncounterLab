# EncounterLab

**Does a mouse's earlier movement help predict when its partner will begin investigating it?**

EncounterLab tests this question using paired mouse trajectories and expert annotations from [CalMS21 Task 1](https://data.caltech.edu/records/s0vdx-0k302). It includes a Python analysis pipeline, a Streamlit pose explorer and an offline simulation.

[Read the paper](research/paper.md) · [Download the PDF](research/EncounterLab.pdf) · [Explore the results](results/README.md) · [Reproduce the study](docs/reproduce.md)

## What changed when the model saw more history?

Both models knew each mouse's current pose, the resident's preceding two seconds of movement and the intruder's most recent 0.2 seconds of movement. One also saw the intruder's preceding 1.8 seconds.

Across **1,728 forecasts from 19 held-out recordings**, the longer history reduced mean squared probability error by **2.8%**. The improvement was small and sensitive to tracking quality. The study found little evidence that the order of earlier movements explained the gain.

![The one-second forecast improved under the primary specification. Intervals cross zero for the alternative horizons, confidence threshold, logistic model and complete-history subset.](results/forecast.png)

| Held-out comparison | Result |
| --- | ---: |
| Recent movement only, Brier score | 0.08021 |
| Extended history, Brier score | 0.07796 |
| Mean paired improvement | +0.00224 |
| 95% recording bootstrap interval | +0.00029 to +0.00428 |
| Recordings favoring longer history | 13 / 19 |

Lower Brier scores indicate better probability forecasts. The primary estimate gives every recording equal weight. Only 39.5% of candidate times meeting the annotation rule passed the tracking filter. When the confidence threshold fell from 0.5 to 0.3, the estimated improvement changed sign.

## Try it locally

Use Python 3.13, the version tested on Windows. The analysis runs on a CPU. After installation, the synthetic demo requires no network access.

```bash
git clone https://github.com/Abhi190702/EncounterLab.git
cd EncounterLab
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -e ".[dev]"
python -m encounterlab doctor
python -m encounterlab demo --output runs/demo --seed 2027
python -m encounterlab app --run runs/demo --port 8517
```

Open [the local dashboard](http://127.0.0.1:8517). In **Encounter explorer**, use **Forecast** to watch the two mice up to the prediction time. Switch to **Retrospective review** to reveal the next second and its annotation. The animation renders tracked landmarks. The standalone report is in `runs/demo/reports/report.html`.

## Reproduce the real analysis

The official archive is about 457 MB. Allow at least 4 GB of free storage in addition to the Python environment. The commands below download the pose and annotation release, validate the archive, prepare training data and run the study. The raw test labels are opened after the local protocol and fitted models are locked.

```bash
python -m encounterlab fetch --dataset calms21-task1 --output data/raw
python -m encounterlab prepare --archive data/raw/task1_classic_classification.zip --output data/processed
python -m encounterlab study --data data/processed --config configs/calms21_primary.json --output runs/reproduction
python tests/verify_run.py runs/reproduction
python research/export_results.py runs/reproduction runs/reproduction/aggregate
```

Compare the new aggregate files with [the published estimates](results/comparisons.csv). Use a fresh output directory for any change in scientific settings. The [reproduction guide](docs/reproduce.md) covers staged training, evaluation, recovery and reports.

## Methods and verification

- [Protocol](research/protocol.md) and [statistical methods](docs/methods.md) define the forecast, competing events, validation folds and uncertainty calculation.
- [Feature reference](docs/feature_reference.md) and [data dictionary](docs/data_dictionary.md) describe the movement variables and file formats.
- [Related work](research/related_work.csv) documents the scope of the literature review.
- [Tests](tests) cover time direction, target boundaries, grouping, model comparisons, lock integrity and user interface behavior.

```bash
python -m pytest -q
python -m ruff check .
python tests/test_ui.py runs/demo
node tests/player_contract.cjs
```

The last two commands require a completed demo and Node.js, respectively.

## Research status and data access

This is an AI-assisted secondary analysis and working paper. Independent scientific review is pending. The forecast requires prior expert labels. It cannot establish memory, intention or causal influence.

Sun and colleagues collected and released [CalMS21](https://doi.org/10.22002/D1.1991). Cite their work when using the data. This repository contains code, a manuscript and aggregate statistics. Datasets, videos, individual predictions and trained models stay local. The [MIT license](LICENSE) applies to the project code. See [source and reuse notes](research/novelty_assessment.md) before redistributing data.
