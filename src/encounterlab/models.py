"""Nested, recording-balanced forecast development and paired evaluation."""

import numpy as np
import pandas as pd
import sklearn
import skops.io as sio
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .store import digest, read, require, temp, write


def features(schema, level):
    cols = schema.loc[schema.level <= level, "name"].tolist()
    require(cols and len(set(cols)) == len(cols), "Empty or duplicate feature specification")
    return cols


def complete(d, schema):
    return d[[f"support{i}" for i in range(9)]].eq(1).all(axis=1) & np.isfinite(
        d[schema.loc[schema.level == 2, "name"]]
    ).all(axis=1)


def shuffle(d, schema, seed):
    """Apply one independent permutation per row to intact eight-component vectors."""
    cols = schema.loc[schema.level == 2, "name"].tolist()
    require(complete(d, schema).all(), "Partial partner history")
    x = d[cols].to_numpy().reshape(len(d), 9, -1)
    order = np.random.default_rng(seed).random((len(d), 9)).argsort(axis=1)
    result = d.copy()
    result[cols] = np.take_along_axis(x, order[:, :, None], axis=1).reshape(len(d), -1)
    return result


def weights(g):
    w = 1 / g.map(g.value_counts()).to_numpy()
    return w / w.mean()


def folds(g, seed):
    ids = np.unique(g)
    require(len(ids) >= 3, "Too few recording groups")
    return {
        k: i % (5 if len(ids) >= 5 else 3)
        for i, k in enumerate(np.random.default_rng(seed).permutation(ids))
    }


def estimate(X, y, g, param, seed, iters):
    w = weights(g)
    if len(np.unique(y)) == 1 or param == 0:
        return float(np.average(y, weights=w))
    if param < 0:
        clf = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(
                max_iter=1500,
                **(
                    {"alpha": -1 / param}
                    if "alpha" in LogisticRegression().get_params()
                    else {"C": -param}
                ),
            ),
        )
        # Estimate preprocessing on the training rows, then weight the likelihood by recording.
        return clf.fit(X, y, logisticregression__sample_weight=w)
    return HistGradientBoostingClassifier(
        max_leaf_nodes=param,
        max_iter=iters,
        learning_rate=0.06,
        min_samples_leaf=20,
        max_bins=63,
        early_stopping=False,
        random_state=seed,
    ).fit(X, y, sample_weight=w)


def predict(model, X):
    v = np.full(len(X), model) if isinstance(model, float) else model.predict_proba(X)[:, 1]
    require(np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all(), "Invalid probability")
    return v


def recording_brier(y, p, g):
    return pd.Series((np.asarray(y) - np.asarray(p)) ** 2).groupby(np.asarray(g)).mean()


def fit(d, schema, out, cfg, kind):
    g = d.recording_id
    y = d.y.to_numpy()
    groups = folds(g, cfg.seed)
    fold = g.map(groups).to_numpy()
    write(
        out / "fold_assignments.csv",
        pd.DataFrame({"recording_id": list(groups), "fold": list(groups.values())}),
    )
    oof = d[["anchor_id", "recording_id", "y", "mode"]].copy()
    rows = []
    info = {}
    for name, level in [("P", 0), ("M0", 0), ("M1", 1), ("M2", 2)]:
        cols = features(schema, level)
        X = d[cols].to_numpy(dtype=float)
        grid = [0] if name == "P" else ([-0.01, -0.1] if kind == "logistic" else cfg.leaves)
        options = []
        for param in grid:
            preds = np.empty(len(y))
            failed = []
            for j in np.unique(fold):
                idx = fold != j
                if len(np.unique(y[idx])) < 2:
                    failed.append(int(j))
                m = estimate(X[idx], y[idx], g[idx], param, cfg.seed, cfg.iterations)
                preds[~idx] = predict(m, X[~idx])
            score = recording_brier(y, preds, g).mean()
            rows.append(
                dict(
                    model=name,
                    parameter=param,
                    brier=score,
                    constant_fallback_folds=str(failed),
                    mode=d["mode"].iloc[0],
                )
            )
            options.append((score, param, preds))
        score, param, oof[name] = min(options, key=lambda t: t[0])
        model = estimate(X, y, g, param, cfg.seed, cfg.iterations)
        desc = dict(
            columns=cols,
            parameter=param,
            cv=score,
            classes=[0, 1],
            recordings=sorted(groups),
            version=sklearn.__version__,
        )
        if isinstance(model, float):
            desc["constant"] = model
        else:
            p = out / (name + ".skops")
            with temp(p) as tmp:
                sio.dump(model, tmp)
            desc["digest"] = digest(p)
            desc["types"] = sio.get_untrusted_types(file=p)
            require(all(t.startswith(("sklearn.", "numpy.")) for t in desc["types"]), str(desc["types"]))
            require(
                np.allclose(predict(model, X[:20]), predict(sio.load(p, trusted=desc["types"]), X[:20])),
                "Persistence mismatch",
            )
        info[name] = desc
    write(out / "cv_scores.csv", pd.DataFrame(rows))
    write(out / "oof_predictions.csv", oof)
    write(out / "selected_models.json", info)
    print(out.name, {k: round(v["cv"], 6) for k, v in info.items()}, flush=True)


def forecast(d, schema, out):
    result = d[
        [
            "anchor_id",
            "recording_id",
            "frame",
            "time_s",
            "status",
            "y",
            "delay",
            "distance",
            "toward",
            "closing",
            "mode",
            "support9",
        ]
    ].copy()
    for name, desc in read(out / "selected_models.json").items():
        cols = features(schema, {"P": 0, "M0": 0, "M1": 1, "M2": 2}[name])
        require(
            cols == desc["columns"]
            and desc["version"] == sklearn.__version__
            and not set(d.recording_id) & set(desc["recordings"]),
            "Stale model schema, version or recording overlap",
        )
        if "constant" in desc:
            m = desc["constant"]
        else:
            p = out / (name + ".skops")
            require(
                digest(p) == desc["digest"]
                and all(t.startswith(("sklearn.", "numpy.")) for t in desc["types"]),
                "Model mismatch",
            )
            m = sio.load(p, trusted=desc["types"])
        result[name] = predict(m, d[cols].to_numpy(dtype=float))
    return result


def bootstrap(delta, seed):
    x = np.asarray(delta)
    dist = np.random.default_rng(seed).choice(x, (2000, len(x)), replace=True).mean(1)
    return np.quantile(dist, [0.025, 0.975]).tolist()


def metrics(d, seed):
    require(len(d) > 0 and d.y.isin([0, 1]).all() and d.anchor_id.is_unique, "Unsupported outcomes")
    g = d.recording_id
    y = d.y.to_numpy(dtype=int)
    stats = dict(
        n=len(d),
        positives=int(y.sum()),
        recordings=g.nunique(),
        pooled_prevalence=y.mean(),
        equal_prevalence=d.groupby("recording_id").y.mean().mean(),
        models={},
        mode=d["mode"].iloc[0],
    )
    effects = d.groupby("recording_id").y.agg(["size", "sum"])
    for name in ("P", "M0", "M1", "M2"):
        p = d[name].to_numpy()
        require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Out-of-range forecasts")
        effects[name] = recording_brier(y, p, g)
        both = len(np.unique(y)) == 2
        stats["models"][name] = dict(
            equal=effects[name].mean(),
            pooled=np.mean((y - p) ** 2),
            log_loss=log_loss(y, p, labels=[0, 1]),
            ap=average_precision_score(y, p) if both else None,
            auc=roc_auc_score(y, p) if both else None,
            reason=None if both else "single outcome class",
        )
    delta = effects.M1 - effects.M2
    effects["delta"] = delta
    if len(delta) > 1:
        effects["without_recording"] = (delta.sum() - delta) / (len(delta) - 1)
    effects["mode"] = stats["mode"]
    stats.update(
        delta=delta.mean(),
        interval=bootstrap(delta, seed) if len(delta) > 1 else None,
        uncertainty="2000 paired recording resamples"
        if len(delta) > 1
        else "only one contributing recording",
        seed=seed,
        pooled_delta=stats["models"]["M1"]["pooled"] - stats["models"]["M2"]["pooled"],
        current_gain=(effects.M0 - effects.M1).mean(),
        total_gain=(effects.M0 - effects.M2).mean(),
    )
    return stats, effects.reset_index()
