# Reading the files

The project downloads [Task 1](https://data.caltech.edu/records/s0vdx-0k302). For each sequence the native keypoints have shape T × 2 × 2 × 7. A single transpose produces T × 2 × 7 × 2 in pixel x,y order. Role 0 is resident and 1 intruder. The landmarks are nose, left and right ear, neck, left and right hip, tail base. Scores have no coordinate dimension. Raw missing values stay missing. Integer labels 0, 1, 2 and 3 denote attack, investigation, mount and Other. Internal −1 denotes an unknown annotation.

data/processed/train.json lists recordings, clock, source member and array hashes. Filenames use hashed IDs. Never interpret a filename as subject identity. The arrays contain positions, scores and labels. Times in seconds are integer frame index divided by 30. No independent timestamps were supplied.

The tables under cohort/{train,test}/{main,low,high} have the following roles.

| Table | Meaning |
| --- | --- |
| candidates | Scheduled times starting at frame 60 |
| eligibility | Current pose, risk, movement support, and rejection category. The reason column describes tracking, independently of the risk column. |
| outcomes | Future label statuses for all scheduled times, including rejected pose rows for selection diagnostics |
| features | Eligible predictor rows joined by anchor_id |
| exclusions | Failed historical conditions |
| censored | Eligible but incomplete follow-up, when present |
| quality | Confidence quantiles and raw annotation counts per recording |
| counts | Total scorable rows and class composition |

The y column is binary. Delay is in frames and is absent when no event occurs. Predictions give P, M0, M1 and M2 probabilities. Recording effects include the paired difference and the mean after removing each recording. Unsupported checks supply a reason. Human review entries belong in a copy of review_template.csv.
