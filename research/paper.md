# Earlier partner movement and the onset of social investigation in mice

EncounterLab  /  Working paper  /  15 December 2026

## Abstract

In a resident-intruder encounter, does the intruder's earlier movement help predict when the resident will begin investigating it? We compared forecasts that shared current pose, resident movement history and the most recent 0.2 seconds of intruder motion. The extended model also received the preceding 1.8 seconds of intruder movement. In 1,728 eligible forecasts from 19 held-out CalMS21 recordings, the recording-average Brier score fell from 0.08021 to 0.07796. The paired improvement was 0.00224 (95% bootstrap interval 0.00029 to 0.00428). Lowering the tracking-confidence threshold reversed the point estimate. Shuffling older movement bins did not consistently reduce performance. The data support a modest predictive gain under the primary specification, with little evidence that the temporal ordering of the older movements accounts for it.

## Introduction

An approaching animal may slow down just before its partner begins to investigate it. A forecast based on the final instant could miss that approach. Yet an apparent benefit of movement history could also arise because longer observations reveal the animals' separation, their body orientation or the quality of the tracking. A useful comparison must give both models access to those cues at the forecast time.

CalMS21 provides paired pose estimates and framewise judgments of social behavior [1, 2]. The Mouse Action Recognition System uses spatial and temporal information to recognize behavior [3]. Studies of social contingencies and fine head movements also connect behavior to the timing of a partner's actions [4, 5]. These precedents motivate a narrower question about forecasting the first new event after a period with no annotated social action.

We expected earlier intruder movement to improve forecasts beyond recent intruder motion and two seconds of resident activity. We also asked whether the order of the earlier motion bins mattered. Those hypotheses are separable. For example, the range of speeds can be informative even when the model cannot tell which speed came first.

---

## Methods

### Recordings and eligibility

We used the official training and test partitions of CalMS21 Task 1 [1]. The 70 training and 19 test recordings comprised 769,845 frames sampled at 30 Hz. We used the supplied top-view coordinates, point scores and expert labels. All distances were measured in pixels. The analysis used no precomputed behavior embeddings or interpolation.

Forecasts began at frame 60 and recurred every 30 frames. The 31 labels from one second before the cutoff through the cutoff had to be Other. This residual category can include vigorous movement. It excludes ongoing annotated investigation, attack and mounting.

At the cutoff, nose, neck and tail base had to pass a confidence threshold of 0.5 on both animals. At least 54 of the preceding 60 displacement intervals had to be jointly valid, with no run of more than three invalid intervals. Each target required complete annotations over the next 30 frames. Investigation as the first new category counted as positive. An earlier attack or mount, or no onset, counted as negative.

### Predictors and fitting

A prevalence model predicted the mean of training-recording event rates. M0 used current poses and dyadic geometry, resident motion over two seconds, and shared quality and missingness measures. M1 added intruder motion in the final six frame intervals. M2 added nine older bins of six intervals each. Each bin summarized displacement, speed variation, turning and head direction. Features ended at the forecast cutoff.

We fit histogram gradient boosting classifiers for 60 iterations at a learning rate of 0.06. Five validation folds kept whole recordings together. Within each model, the smaller out-of-fold recording-average Brier score selected between 7 and 15 maximum leaves. All three models selected 7. Inverse recording-size weights gave contributing recordings equal total weight during fitting.

### Estimation

We fixed the protocol, model files and input identities locally before opening the test labels. For each recording we subtracted M2's mean squared probability error from M1's. We averaged these differences equally across recordings. The 95% interval uses the 2.5th and 97.5th percentiles of 2,000 paired recording resamples with seed 2027. It conditions on the trained models. Secondary intervals are descriptive and have no multiplicity adjustment.

---

## Results

### Sample and primary comparison

Of 9,054 training times that met the annotation rule, 1,649 could be scored across 50 recordings. These included 251 positives. In the test set, 4,381 times met the annotation rule, 1,730 passed the tracking filter and two lacked complete follow-up. All 19 test recordings contributed forecasts. Investigation came first 261 times, mounting once and attack never. The other 1,466 windows had no social onset. Median time to investigation was 0.50 seconds. In 31 cases it was at most 0.10 seconds.

| Model | Brier by recording | Pooled Brier | Average precision |
| --- | ---: | ---: | ---: |
| Prevalence | 0.13384 | 0.12828 | 0.15104 |
| M0  Current pose | 0.08061 | 0.09051 | 0.58474 |
| M1  Recent motion | 0.08021 | 0.08791 | 0.61353 |
| M2  Longer history | 0.07796 | 0.08602 | 0.63231 |

Table 1. Held-out forecasts. The first score gives every recording equal weight. The other columns pool all forecast times. For Brier scores, lower is better.

M2 improved on M1 in 13 of 19 recordings. The average reduction in Brier score was 2.8% relative to M1. Omitting one recording at a time left a positive mean difference ranging from 0.00157 to 0.00264. Pooling all times yielded a gain of 0.00188.

![Estimates and intervals for the primary comparison and five sensitivity analyses](../results/forecast.png)

Figure 1. The diamond marks the primary estimate. Changing the horizon or quality rule can change both the target and the set of observations. The complete-history comparison refits both models on the subset with all nine earlier bins available.

---

## Sensitivity and interpretation

The 0.3 tracking threshold admitted 3,522 test times. The estimated gain was -0.00072 (95% interval -0.00256 to 0.00144). At 0.7 no training times qualified. We could not estimate that contrast. Both tracking noise and the composition of the selected encounters may change with the threshold. The observed difference cannot distinguish those explanations.

Moving the expert annotations three frames earlier or later gave gains of 0.00222 and 0.00185, respectively. At half a second and two seconds, the intervals included zero. The strongest distance-stratum estimate was in the nearest third (0.00369). This subgroup had 189 positives, compared with just six in the farthest third. The contrast does not establish that distance modifies the effect.

### Does temporal order matter?

Requiring complete older bins left 1,175 test times in 18 recordings. After refitting on complete histories, the gain was -0.00242 (95% interval -0.01143 to 0.00407). Three permutations shuffled intact motion vectors within each forecast and yielded gains of 0.00544, 0.00129 and 0.00292. The ordered model showed no consistent advantage. This check concerns a different subset and cannot explain the original gain by itself.

### Limits and next experiment

The primary forecast largely distinguished investigation from continued Other. Competing social events were too rare to study how the resident chose among them. The procedure requires previous expert annotations and cannot be deployed on unlabeled streams without a separate eligibility detector. The resampling assumes independent recordings. Animal reuse could reduce effective sample size, and original video alignment was not independently verified.

A useful replication would hold the set of encounters fixed and compare raw coordinates with manually checked landmarks in additional recordings. This would help distinguish a benefit of movement history from a benefit of more reliable tracking. These forecasts alone cannot establish memory or causal influence.

### Research status

This secondary analysis used AI assistance for software, execution and drafting. The local lock was not a public preregistration. Independent review is pending. The paper has not undergone peer review.

### References

[1] Sun et al. (2021). Caltech Mouse Social Interactions Dataset. CaltechDATA. [10.22002/D1.1991](https://doi.org/10.22002/D1.1991)

[2] Sun et al. (2021). The Multi-Agent Behavior Dataset. [arXiv:2104.02710](https://arxiv.org/abs/2104.02710)

[3] Segalin et al. (2021). The Mouse Action Recognition System. eLife. [10.7554/eLife.63720](https://doi.org/10.7554/eLife.63720)

[4] Lee et al. (2019). Temporal microstructure of dyadic social behavior. PLOS ONE. [10.1371/journal.pone.0220596](https://doi.org/10.1371/journal.pone.0220596)

[5] Phalip et al. (2025). Fine head movement during social interactions. BMC Biology. [10.1186/s12915-025-02191-1](https://doi.org/10.1186/s12915-025-02191-1)
