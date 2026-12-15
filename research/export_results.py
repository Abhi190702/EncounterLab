"""Export only aggregate statistics from a verified CalMS21 run."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def export(run, out):
    def read(path):
        return json.loads((run / path).read_text(encoding="utf8"))

    checks = read("evaluation/sensitivities.json")
    primary = checks["primary"]
    if primary["mode"] != "CalMS21" or not (run / "completed.json").exists():
        raise ValueError("A completed real study is required")
    out.mkdir(exist_ok=True, parents=True)
    keys = ("n", "recordings", "positives", "delta", "interval", "reason")
    fields = ("equal", "pooled", "log_loss", "ap", "auc")
    results = {
        "dataset": "CalMS21 Task 1",
        "archive_sha256": read("data_manifest.json")["sha"],
        "seed": primary["seed"],
        "metric": "Recording mean of Brier(M1) minus Brier(M2)",
        "uncertainty": primary["uncertainty"],
        "primary_models": {name: {k: v[k] for k in fields} for name, v in primary["models"].items()},
        "analyses": {task: {k: x[k] for k in keys if k in x} for task, x in checks.items()},
    }
    (out / "summary.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    with (out / "comparisons.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "analysis",
                "scored",
                "recordings",
                "positives",
                "brier_gain",
                "lower_95",
                "upper_95",
                "reason",
            ]
        )
        for task, x in sorted(results["analyses"].items()):
            writer.writerow(
                [
                    task,
                    x["n"],
                    x.get("recordings"),
                    x.get("positives"),
                    x.get("delta"),
                    *(x.get("interval") or ["", ""]),
                    x.get("reason"),
                ]
            )
    plot(checks, out / "forecast.png")


def plot(checks, path):
    rows = [
        ("primary", "1 s   /   primary"),
        ("short", "0.5 s horizon"),
        ("long", "2 s horizon"),
        ("low", "Confidence ≥ 0.3"),
        ("logistic", "Logistic model"),
        ("ordered", "Complete histories"),
    ]
    ink, green, gray = "#132c42", "#007663", "#52647a"
    fig, ax = plt.subplots(figsize=(10, 4.15))
    fig.subplots_adjust(left=0.27, right=0.85, top=0.80, bottom=0.23)
    fig.text(0.035, 0.904, "How much did earlier movement help?", size=17, weight="bold", color=ink)
    fig.text(
        0.035,
        0.83,
        "Mean reduction in Brier score   /   95% paired recording intervals",
        size=11,
        color=gray,
    )
    ax.set(
        xlim=(-0.0125, 0.0085),
        ylim=(5.5, -0.5),
        yticks=[],
        xticks=[-0.012, -0.008, -0.004, 0, 0.004, 0.008],
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=gray, pad=8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.3f}" if v else "0"))
    ax.grid(axis="x", color="#e4eaf0")
    ax.axvline(0, color=ink, lw=1.2)
    for i, (task, label) in enumerate(rows):
        x = checks[task]
        c = green if i == 0 else gray
        kw = dict(va="center", color=c, weight="bold" if not i else "normal", fontsize=11)
        ax.text(
            0.035,
            i,
            label,
            transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData),
            **kw,
        )
        if "delta" in x:
            if x.get("interval"):
                ax.plot(x["interval"], [i, i], color=c, lw=2, solid_capstyle="round")
            ax.scatter(
                x["delta"], i, s=58 if i == 0 else 34, color=c, zorder=3, marker="D" if not i else "o"
            )
        value = f"{x['delta']:+.5f}" if "delta" in x else "n/a"
        ax.text(1.06, i, value, transform=ax.get_yaxis_transform(), **kw)
    fig.text(0.27, 0.06, "← Recent movement favored", color=gray, fontsize=10)
    fig.text(0.85, 0.06, "Longer history favored →", ha="right", color=green, fontsize=10)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.run, args.output)
