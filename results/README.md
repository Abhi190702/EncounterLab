# CalMS21 Task 1 results

[Paper](../research/paper.md) · [All comparisons](comparisons.csv) · [Full-precision estimates](summary.json) · [Protocol](../research/protocol.md)

The outcome is investigation as the first annotated social onset in the forecast window. A positive gain favors adding the earlier 1.8 seconds of intruder movement. The primary comparison uses a one-second forecast and a 0.5 tracking-confidence threshold.

| Analysis identifiers | Interpretation |
| --- | --- |
| primary | Original held-out comparison with 1,728 forecasts |
| short, long | Refit with a 0.5 or 2 second horizon |
| low, high | Rebuild eligibility at 0.3 or 0.7 confidence. No training observations qualified at 0.7. |
| logistic | Linear comparison with fold-specific imputation and scaling |
| ordered, perm17, perm29, perm41 | Refit with complete older bins, in sequence or shuffled within each forecast |
| early, late | Shift annotations three frames earlier or later and rescore fixed forecasts |
| primary_common, early_common, late_common | Compare on the 1,678 times retained across all three annotation conditions |
| distance1, distance2, distance3 | From nearest to farthest using training-set distance tertiles |
| approach_like | Apply the prespecified geometric rule for closing motion |

The CSV contains 18 estimates and one unsupported comparison. Empty fields in the high row mean that estimation was impossible. No model was fitted under that rule. Intervals are paired recording bootstrap percentiles. Secondary analyses are descriptive.

In the JSON, `equal` weights each recording equally. `pooled` is the Brier score over all observations. The other pooled metrics are log loss, average precision (`ap`) and area under the ROC curve (`auc`).

## Reproduction

After completing the [study commands](../README.md), check the run with `python tests/verify_run.py runs/reproduction`. Then run `python research/export_results.py runs/reproduction runs/reproduction/aggregate`. The exporter selects summary fields only. The chart shows six comparisons and the table includes all 19.

The original local protocol lock had SHA-256 `119b253ffbc18e4c8ca09a57fb3781f62eb5be5c8ce7cd0957c15e7ecb3712ae`. It preceded the single recorded raw test access. A new run produces its own lock. The archive checksum is in the JSON. No raw or processed trajectories, individual annotations, row-level forecasts or fitted estimators are distributed.
