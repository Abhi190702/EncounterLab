# Predictor reference

Look up a name in feature_manifest.csv for its model set, units and support in frame offsets. Negative offsets precede the forecast. All values come from coordinates and point scores. The source y coordinate increases downward. We reverse it before measuring signed angles.

r and p indicate resident and intruder. A pose coordinate such as r3_x describes the neck relative to the resident midpoint after rotation to the resident body axis. The fixed center is halfway from neck to tail base. Head angle uses neck to nose. Body angle uses tail base to neck. Cosine and sine avoid the angle seam. Empty or zero-length axes have undefined angle. Separation is the norm of the difference of midpoints.

In p8_dx the 8 refers to the ninth time bin. The oldest bin is 0. Each bin spans six displacement intervals. Adjacent bins share a position. dx and dy sum accepted steps in the resident frame at the cutoff. Only the rotation depends on the cutoff for older steps. speed and sd summarize interval norms per second. turn and abs_turn summarize wrapped body rotation per second. head_sin and head_cos use head minus body direction at the interval endpoint. The source is uniformly sampled, so an arithmetic mean of accepted intervals is duration weighted.

For movement toward the partner, project the resident mean final-bin velocity onto the current resident-to-partner unit vector. Use its negative for the intruder. Their sum is closing speed. Coincident centers have no direction. These columns support subgroup assignment.

All models except prevalence receive the same missingness flags, current confidence fields, joint interval counts as fractions, mean scores per bin, coverage and longest gap. A missing confidence contributes −1 only to score summaries and fails quality. The raw score remains missing. No identifier, annotation, timing of the next event or simulation truth enters a predictor column.
