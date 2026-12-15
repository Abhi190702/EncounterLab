# Design decisions
Use a separate checkout. Python 3.13 is installed alongside 3.14. Use 3.13 for compatibility with local scientific packages and record resolved dependencies. Support only the source 30 Hz clock. Reject timing inconsistencies. Use recording groups because verified animal identities are unavailable.

- The primary 0.5 confidence threshold was retained. Training inspection found 251 qualifying onsets spread over 31 recordings. The primary coverage costs and high-threshold failure remain visible.
- Compare two leaf counts at a fixed 60 iterations. This keeps the development budget identical across model families within the histogram comparison. Limit parallelism to two threads per study.
- Use the training lower distance tertile and positive median resident speed for the geometric check. These are descriptive cutoffs selected without reference to gain. The predicted label is the first new category in a complete future interval.
- Use alpha equal to the reciprocal of C on versions supporting the new logistic API. Fit imputation and scaling on training rows and weight the likelihood by recording. Weighted standardization produced a roundoff warning in a preliminary synthetic run.
- Ties select the smaller leaf budget or stronger regularization. A one-class training fold uses a constant prediction. An entirely unsupported secondary training task receives a recorded reason.
- A complete-support control uses all nine older bins. Keep chronological masks fixed while moving intact motion vectors. Independent permutation streams on test use seed plus 10000.
- A local lock is a reproducibility commitment. Source hashes cover the scientific modules. Presentation code and documentation can change independently. The dataset is public. Procedural safeguards prevent ordinary early test use but make no cryptographic secrecy claim.
- Task 1 is the sole empirical data source. Do not present public behavioral annotations as firsthand manual review. Review and any publication decision remain with the student.
