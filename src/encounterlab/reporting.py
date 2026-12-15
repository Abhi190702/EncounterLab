"""Regenerate the paper and poster directly from checked run tables."""

import base64
import html
from pathlib import Path

from .store import digest, hashobj, read, require, table, write


def fmt(v):
    return "unavailable" if v is None else f"{v:.5f}"


def interval(s):
    return "unavailable" if not s.get("interval") else " to ".join(map(fmt, s["interval"]))


def report(run: Path):
    from .models import metrics
    from .plots import figures
    from .study import files

    require(
        read(run / "completed.json")["results"] == files(run / "evaluation"),
        "Result files changed or incomplete",
    )
    raw = run / "evaluation/primary"
    s = read(raw / "metrics.json")
    predictions = table(raw / "predictions.csv")
    actual, _ = metrics(predictions, s["seed"])
    require(hashobj(actual) == hashobj(s), "Primary numbers do not reproduce")
    c = read(run / "cohort/test/main/counts.json")
    train = read(run / "cohort/train/main/counts.json")
    require(
        s["n"] == c["scored"] and s["positives"] == c["positives"] and s["mode"] == c["mode"],
        "Different cohort",
    )
    out = run / "reports"
    figures(run)
    captions = read(run / "figures/captions.json")
    checks = read(run / "evaluation/sensitivities.json")
    effects = table(raw / "recording_effects.csv")
    models = s["models"]
    cfg = read(run / "effective_config.json")
    sim = s["mode"] == "synthetic"
    meta = read(run / "data_manifest.json")
    tag = ("SYNTHETIC / " + meta["scenario"]) if sim else "CalMS21 / Task 1"
    title = "Does earlier partner movement help forecast social investigation?"
    status = (
        "Simulation validation only. The movements and annotations are generated."
        if sim
        else "Secondary analysis of public mouse pose estimates and expert annotations."
    )
    text = []
    parts = []

    def section(h, t):
        text.append(f"## {h}\n\n{t}")
        parts.append("<h2>" + html.escape(h) + "</h2><p>" + html.escape(t) + "</p>")

    def fig(key):
        x = captions[key]
        src = run / "figures" / (key + ".png")
        text.append(
            f"![{x['title']}](../figures/{key}.png)\n\n{x['caption']} Source file {x['source']}."
        )
        parts.append(
            '<figure><img alt="'
            + x["title"]
            + '" src="data:image/png;base64,'
            + base64.b64encode(src.read_bytes()).decode()
            + '"><figcaption>'
            + x["caption"]
            + " Source file "
            + x["source"]
            + ".</figcaption></figure>"
        )

    def grid(headers, rows):
        text.append(
            "\n".join(
                [" | ".join(headers), " | ".join(["---"] * len(headers))]
                + [" | ".join(map(str, r)) for r in rows]
            )
        )
        parts.append(
            "<div><table>"
            + "".join(
                "<tr>" + "".join(f"<{cell}>{html.escape(str(x))}</{cell}>" for x in r) + "</tr>"
                for cell, r in [("th", headers)] + [("td", r) for r in rows]
            )
            + "</table></div>"
        )

    delta = s["delta"]
    sentence = f"Across {s['recordings']} held-out recordings, the mean difference in Brier score (M1 minus M2) was {delta:+.5f}, with a paired 95% bootstrap interval of {interval(s)}."
    if s["interval"] and s["interval"][0] <= 0 <= s["interval"][1]:
        sentence += " The interval includes zero, leaving the incremental benefit uncertain."
    elif delta > 0:
        sentence += " The point estimate favors adding earlier movement."
    else:
        sentence += " The point estimate favors the shorter history."
    section("Abstract", status + " " + sentence)
    section(
        "Question and hypothesis",
        "After one second labeled Other, can the intruder’s earlier motion improve forecasts that investigation will be the resident’s first annotated social onset in the next second? We expected a lower probability error if earlier movement carried information beyond present pose, recent motion and resident history.",
    )
    section(
        "Related work",
        "Sun et al. released CalMS21 for behavior classification. Segalin et al. used temporal and dyadic features in MARS. Lee et al. studied partner contingencies. Phalip et al. examined head motion around social interactions. MICE models individual and social context. A public anticipation repository also predicts future CalMS21 labels. Here the outcome depends on which event starts first. Priority for this comparison remains unverified.",
    )
    section(
        "Data and exclusions",
        f"{train['recordings']} training recordings supplied {train['scored']} scored cutoffs and {train['positives']} positives. In {c['recordings']} test recordings, {c['risk']} cutoffs met the annotation rule, {c['eligible']} met the additional quality rule and {c['censored']} lacked complete follow-up. The {c['scored']} scored cutoffs included {s['positives']} investigation-first events. Other is a residual annotation covering many activities.",
    )
    grid(
        ["First event", "Count"],
        [
            [k, c["events"].get(k, 0)]
            for k in ["investigation_first", "mount_first", "attack_first", "no_social_onset"]
        ],
    )
    from .diagnostics import supplementary

    retention, delays = supplementary(run, checks)
    fig("flow")
    section(
        "Selection",
        "The confidence threshold determines which encounters can enter the study. Each row below uses the same label rule. A low count limits what can be inferred, regardless of the number of source frames.",
    )
    grid(
        ["Split", "Score", "At risk", "Eligible", "Scored", "Positive"],
        retention[["split", "cutoff", "risk", "eligible", "scored", "positives"]].values.tolist(),
    )
    inv = delays[delays.status == "investigation_first"]
    if len(inv):
        section(
            "Time to onset",
            f"Among scored investigation-first cutoffs, the median delay was {inv.seconds.median():.3f} s. In {int((inv.delay <= 3).sum())} cases the onset was within three frames. The one-second horizon does not guarantee a full second of warning.",
        )
    methods = (run / "protocol.md").read_text(encoding="utf8")
    for head, para in zip(
        ["Protocol", "Comparisons", "Uncertainty", "Robustness plan"],
        methods.split("\n\n")[1:5],
        strict=True,
    ):
        section(head, para)
    section(
        "Training and timing",
        f"Use 30 Hz sequences and a score threshold of {cfg['cutoff']}. The leaf grid was {cfg['leaves']} with {cfg['iterations']} iterations. M1 includes 0.2 seconds of recent intruder motion. M2 adds 1.8 seconds. The forecast window includes onsets as early as one frame after the cutoff.",
    )
    section(
        "Results",
        sentence
        + f" The pooled difference was {s['pooled_delta']:+.5f}. The fraction of positive cutoffs was {s['pooled_prevalence']:.1%}. Brier scores average squared probability errors. Smaller is better.",
    )
    grid(
        ["Model", "Equal Brier", "Pooled Brier", "Log loss", "Average precision"],
        [
            [k] + [fmt(models[k][m]) for m in ["equal", "pooled", "log_loss", "ap"]]
            for k in ["P", "M0", "M1", "M2"]
        ],
    )
    fig("paired")
    if "without_recording" in effects:
        section(
            "Influence",
            f"Leaving out one recording at a time gave differences from {effects.without_recording.min():+.5f} to {effects.without_recording.max():+.5f}. The paired bootstrap treats the recordings as independent conditional on the trained models.",
        )
    fig("calibration")
    fig("examples")
    section(
        "Robustness results",
        "Short and long use 0.5 and 2 seconds. Low and high use 0.3 and 0.7 confidence. Early and late shift labels by three frames. Common rows survive both shifts. The order control uses complete earlier bins. Shuffling preserves values within bins. Distance 1 is nearest. Secondary estimates are descriptive.",
    )
    grid(
        ["Comparison", "Cutoffs", "Recordings", "Difference", "95% interval"],
        [
            [
                k,
                x["n"],
                x.get("recordings", "—"),
                fmt(x.get("delta")),
                interval(x) if "delta" in x else x["reason"],
            ]
            for k, x in checks.items()
        ],
    )
    fig("sensitivity")
    limits = "The forecast requires expert labels through the cutoff. Selection on pose quality may exclude close interactions. Supplied tracks may contain errors. This analysis cannot establish social intention, causal influence, memory or a neural mechanism. Recording identities cannot verify independent subjects. Bootstrap uncertainty excludes retraining and distribution shifts."
    section("Limitations", limits)
    section(
        "Reproducibility",
        f"Run {run.name}. Seed {cfg['seed']}. Data SHA-256 {meta['sha']}. Local protocol lock SHA-256 {digest(run / 'freeze/protocol_lock.json')}. See the supplied protocol, feature manifest and development folders. This is a local commitment without public preregistration.",
    )
    section(
        "Contributions and review",
        "CalMS21 was created by Sun and colleagues. The study design follows the supplied student project brief. Implementation, checks and draft text used AI assistance. Student inspection and scientific interpretation remain pending. This report has not undergone peer review.",
    )
    section(
        "Sources",
        "CalMS21, doi.org/10.22002/D1.1991. Sun et al., arxiv.org/abs/2104.02710. Segalin et al., doi.org/10.7554/eLife.63720. Lee et al., doi.org/10.1371/journal.pone.0220596. Phalip et al., doi.org/10.1186/s12915-025-02191-1. Su et al., arxiv.org/abs/2611.11644. github.com/danyba20/rat-anticipation.",
    )
    md = f"# {title}\n\n{tag}\n\n" + "\n\n".join(text)
    css = "body{max-width:840px;margin:5vh auto;padding:0 5%;font:18px/1.55 Georgia;color:#172f42;overflow-wrap:anywhere}h1{font-size:2.2em;line-height:1.1}h2{margin-top:1.6em;font-size:1.3em}b{color:#006854}img,table{width:100%}figure{margin:2em 0;break-inside:avoid}div{overflow:auto}table,figcaption,b{font:14px/1.5 system-ui}td,th{border-bottom:1px solid #bcc;padding:5px;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}"
    write(
        out / "report.html",
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style><body><b>{tag}</b><h1>{title}</h1>'
        + "".join(parts)
        + "</body></html>",
    )
    write(out / "report.md", md)
    write(out / "methods.md", tag + "\n\n" + methods)
    write(out / "limitations.md", tag + "\n\n" + limits)
    write(out / "summary.json", s)
    write(
        out / "poster.md",
        f"# {title}\n\n{tag}\n\n{status}\n\nCompare the last 0.2 seconds of partner movement with a two-second window while retaining full resident history and present pose. Score the first social onset within one second.\n\n{sentence}\n\nPlace the cohort diagram at left, paired estimates centrally and the sensitivity panel at right. Include a timeline below.\n\n{limits}\n\nSource dataset DOI 10.22002/D1.1991. AI-assisted draft awaiting student review.",
    )
    write(
        out / "artifacts.json",
        {
            "results": digest(run / "completed.json"),
            "figures": files(run / "figures"),
            "report": digest(out / "report.html"),
        },
    )
