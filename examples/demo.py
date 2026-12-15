"""Generate a tiny standalone coordinate example. No recorded animals."""

from encounterlab.features import cohort
from encounterlab.synthetic import simulate

recording, truth = simulate(1, "train", 30, 2027, "history_signal")
eligibility, features, outcomes, schema = cohort(recording, 0.5)
print("Synthetic example")
print(eligibility[["frame", "risk", "coverage", "eligible"]].head())
print(schema.query("name == 'p8_speed'").T)
