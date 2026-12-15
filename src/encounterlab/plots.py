"""Static research figures, each built from a saved forecast or ledger."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from .store import read, table, temp, write

BLUE = "#175278"
TEAL = "#087468"
RUST = "#b64c27"
COLORS = ["#686b70", "#a66b14", BLUE, TEAL]


def figures(run):
    root = run / "evaluation"
    folder = run / "figures"
    base = root / "primary"
    d = table(base / "predictions.csv")
    s = read(base / "metrics.json")
    effects = table(base / "recording_effects.csv").sort_values("delta")
    checks = read(root / "sensitivities.json")
    captions = {}
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"}
    )

    def save(fig, key, title, caption, source):
        fig.suptitle(s["mode"].upper() + "   /   " + title, fontsize=12, weight="bold", color="#122f42")
        for ext in ["svg", "png"]:
            with temp(folder / f"{key}.{ext}") as path:
                fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        captions[key] = dict(title=title, caption=caption, source=source)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    for ax, split in zip(axes, ["train", "test"], strict=True):
        c = read(run / "cohort" / split / "main/counts.json")
        names = ["candidates", "risk", "eligible", "scored"]
        bars = ax.barh(names, [c[k] for k in names], color=[BLUE, BLUE, TEAL, TEAL])
        ax.bar_label(bars, padding=3)
        ax.set_xlim(0, c["candidates"] * 1.28)
        ax.invert_yaxis()
        ax.set_title(f"{split.title()}   /   {c['groups']} contributing recordings")
        ax.set_xlabel(f"{c['censored']} censored, {c['positives']} investigation first")
    save(
        fig,
        "flow",
        "Which cutoffs survived?",
        "Risk requires a full preceding second of Other. Eligibility adds tracking quality. Scoring requires complete follow-up.",
        "cohort/{train,test}/main/counts.json",
    )
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    x = effects.delta
    ax.axvline(0, color="#aaa", lw=1)
    ax.scatter(x, range(len(x)), color=np.where(x > 0, TEAL, RUST))
    ax.set_yticks(
        range(len(x)), [k.split("/")[-1].split("_task")[0] for k in effects.recording_id], fontsize=7
    )
    if s["interval"]:
        ax.plot(s["interval"], [-1.4, -1.4], color=BLUE, lw=2)
    ax.scatter(s["delta"], -1.4, marker="D", color=BLUE)
    ax.set_xlabel("Brier M1 minus Brier M2     /     positive favors older history")
    save(
        fig,
        "paired",
        "Difference for each held-out recording",
        "Diamond gives the equal-recording mean. Line shows the paired 95% bootstrap interval when available.",
        "evaluation/primary/recording_effects.csv",
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), layout="constrained")
    cal, hist, pr = axes
    cal.plot([0, 1], [0, 1], ":", color="#999")
    bins = np.linspace(0, 1, 11)
    rows = []
    for name, col in zip(["P", "M0", "M1", "M2"], COLORS, strict=True):
        hist.hist(d[name], bins=bins, histtype="step", label=name, color=col)
        for i, z in d.groupby(np.minimum(9, (d[name] * 10).astype(int))):
            cal.scatter(z[name].mean(), z.y.mean(), marker="x" if len(z) < 10 else "o", s=20, color=col)
            rows.append(
                dict(
                    mode=s["mode"],
                    model=name,
                    bin=i,
                    n=len(z),
                    forecast=z[name].mean(),
                    observed=z.y.mean(),
                )
            )
        if d.y.nunique() > 1:
            precision, recall, _ = precision_recall_curve(d.y, d[name])
            pr.step(recall, precision, where="post", color=col)
    if d.y.nunique() < 2:
        pr.text(0.1, 0.5, "One class only")
    write(folder / "calibration.csv", pd.DataFrame(rows))
    pr.axhline(d.y.mean(), ls=":", color="#666")
    cal.set(xlabel="Mean forecast", ylabel="Observed fraction")
    hist.set(xlabel="Forecast", ylabel="Cutoffs")
    hist.legend(frameon=False)
    pr.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.05))
    save(
        fig,
        "calibration",
        "Calibration, probability distributions and precision",
        "Pooled test cutoffs. Crosses mark bins with fewer than ten observations. Horizontal dotted line marks prevalence.",
        "evaluation/primary/predictions.csv",
    )
    order = [k for k, v in checks.items() if "delta" in v]
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.axvline(0, color="#999", lw=1)
    for i, key in enumerate(order):
        v = checks[key]
        if v["interval"]:
            ax.plot(v["interval"], [i, i], color="#94aab5")
        ax.scatter(v["delta"], i, color=RUST if key == "primary" else BLUE)
    ax.set_yticks(range(len(order)), [f"{k}    n={checks[k]['n']}" for k in order])
    ax.set_xlabel("Brier M1 minus Brier M2")
    save(
        fig,
        "sensitivity",
        "How the estimate changes across analyses",
        "n counts scored cutoffs. Horizons and quality rules change the population. Compare shuffles only against the ordered subset.",
        "evaluation/sensitivities.json",
    )
    cases = d.iloc[[(d.y - d.M2).abs().argmax()]]
    cases = pd.concat([cases, d.groupby("status").head(1)]).drop_duplicates("anchor_id")
    fig, axs = plt.subplots(
        len(cases), 1, figsize=(9, 1.3 * len(cases) + 1), layout="constrained", squeeze=False
    )
    for i, (_, row) in enumerate(cases.iterrows()):
        ax = axs[i, 0]
        ax.axvspan(-2, 0, color="#dcebf1")
        ax.axvspan(0, 1, color="#f7e6d9")
        ax.axvline(0, color=BLUE)
        if np.isfinite(row.delay):
            ax.axvline(row.delay / 30, color=RUST, lw=3)
        ax.set(xlim=(-2, 1), yticks=[])
        label = "Largest absolute M2 error   /   " if not i else ""
        ax.set_title(f"{label}{row.status}    M1 {row.M1:.3f}   M2 {row.M2:.3f}", fontsize=9, loc="left")
    axs[-1, 0].set_xlabel("Seconds relative to forecast")
    write(folder / "examples.csv", cases)
    save(
        fig,
        "examples",
        "Forecast cutoffs and observed onsets",
        "Blue indicates input, orange indicates follow-up. The dark orange line marks the first social category. The remaining examples are the first available per class.",
        "figures/examples.csv",
    )
    write(folder / "captions.json", captions)
