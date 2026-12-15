# Reproducing the experiment

Use the [README installation steps](../README.md). To reproduce the Windows environment on CPython 3.13, install the [recorded package versions](../requirements-windows-py313.txt) before installing the editable project. Each run records its environment and scientific file hashes in provenance.json. Git identity supplements those hashes.

## Running individual steps

    python -m encounterlab doctor
    python -m encounterlab fetch --output data/raw
    python -m encounterlab prepare --archive data/raw/task1_classic_classification.zip --output data/processed
    python -m encounterlab audit --data data/processed --split train --output runs/pilot_check
    python -m encounterlab develop --data data/processed --config configs/calms21_primary.json --output runs/reproduction
    python -m encounterlab freeze --run runs/reproduction
    python -m encounterlab evaluate --run runs/reproduction --split official-test
    python -m encounterlab report --run runs/reproduction
    python -m encounterlab app --run runs/reproduction --port 8517

Preparation reads only training data. Audit writes training support, the schema and an inspection sample. Examine your sample before interpreting the study. Development creates one folder per task. Each contains fold assignments, recording-averaged grid scores, out-of-fold predictions and selected model descriptors. The descriptors carry feature order, training groups, versions and class mapping. A constant predictor stores its value. Trained estimators use local skops bundles. Load only trusted local runs. Unusable analyses get an unsupported record.

The freeze stage checks the input identity and training artifact inventory. Only the locked path opens the raw test JSON. It compares the two official splits and writes logs/access.json. A successful evaluation writes completed.json with result hashes. Reports check these again. Regenerating reports refreshes derived files without overwriting fitted estimates. Keep a copy of an older report before changing presentation. A run after the original holdout is a reproduction or an exploratory amendment. Record that relationship explicitly in the diary.

## Validation

    python -m pytest -q
    python tests/test_ui.py runs/demo
    python -m ruff check .
    python -m ruff format --check src tests examples
    python -m pip wheel --no-deps . -w dist
    python -m pip check

The workflow test uses a small synthetic dataset and simulates a failure before completion. UI interactions on saved artifacts use the second command. The low-resource smoke demo uses one leaf setting and five iterations. The regular simulation uses 30 boosting iterations. The fixed real-data configuration uses 60. Expect modest floating-point variation with different numerical libraries. No network is needed for offline demos after installation.

## Original videos

Task 1 provides a separate large MP4 archive. It is outside the automatic download. If you have access to selected members, use the official [file listing](https://data.caltech.edu/records/s0vdx-0k302). Download individual files only if the official preview offers them. Otherwise select a matching video from your own verified local archive. Never derive person or animal identity from a filename alone.

Install the optional video extra with python -m pip install -e ".[video]". In the cache, create video/ next to train/ and test/. Copy the corresponding MP4 under the same stem as the recording NPZ. Supply an adjacent JSON file with recording_id, pose_sha256 (the NPZ hash), video_sha256, frame_origin (0), fps (30), reviewer, alignment_notes and sync_verified (true only after visual review). Check landmarks at the beginning, middle and end against the video. The viewer additionally checks 1024 by 570 frames, length, frame rate and seeking. It can show the video only in retrospective review. The pose-only view is always labeled. No raw video was required for this study.
