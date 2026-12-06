"""Métricas de classificação, cobertura e custo por condição experimental."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

LABEL_ORDER = ["REAL", "FAKE", "INVALID"]
GROUP = ["protocol", "model", "degradation", "intensity"]


def measure(frame):
    truth = frame["label"]
    pred = frame["prediction"].fillna("INVALID")
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, pred, labels=["FAKE"], zero_division=0)
    scores = pd.to_numeric(frame["fake_score"], errors="coerce")
    valid_scores = scores.between(0, 1)
    auc = roc_auc_score(truth.eq("FAKE"), scores) if (
        valid_scores.all() and truth.nunique() == 2) else np.nan
    inference = frame["inference_s"].dropna()
    total = frame[["inference_s", "preprocess_s"]].dropna().sum(axis=1)
    total_with_score = total.add(frame.loc[total.index, "score_s"].fillna(0))
    counts = pd.crosstab(truth, pred).reindex(index=LABEL_ORDER[:2], columns=LABEL_ORDER,
                                             fill_value=0)
    return {
        "n": len(frame),
        "valid_labels": int(pred.ne("INVALID").sum()),
        "invalid_labels": int(pred.eq("INVALID").sum()),
        "errors": int(frame["status"].eq("error").sum()),
        "score_count": int(valid_scores.sum()),
        "accuracy": accuracy_score(truth, pred),
        "precision": precision[0],
        "recall": recall[0],
        "f1": f1[0],
        "roc_auc": auc,
        "preprocess_mean_s": frame["preprocess_s"].mean(),
        "inference_mean_s": inference.mean(),
        "inference_median_s": inference.median(),
        "inference_p95_s": inference.quantile(.95) if len(inference) else np.nan,
        "score_mean_s": frame["score_s"].mean(),
        "images_per_s": len(total) / total.sum() if total.sum() > 0 else np.nan,
        "images_per_s_with_score": (len(total_with_score) / total_with_score.sum()
                                    if total_with_score.sum() > 0 else np.nan),
        "peak_vram_mib": frame["peak_vram_mib"].max(),
        "process_peak_rss_mib": frame["process_peak_rss_mib"].max(),
        **{f"cm_{label.lower()}_{result.lower()}": int(counts.loc[label, result])
           for label in LABEL_ORDER[:2] for result in LABEL_ORDER},
    }


def intervals(frame, iterations, seed, baseline=None):
    """IC estratificado e pareado por ID (mesma semente e ordem em cada condição)."""
    ordered = frame.sort_values("image_id").set_index("image_id")
    correct = ordered["prediction"].eq(ordered["label"]).to_numpy(dtype=float)
    deltas = None
    if baseline is not None and set(baseline.index) == set(ordered.index):
        original = baseline.reindex(ordered.index)
        deltas = original.to_numpy(dtype=float) - correct
    strata = [np.flatnonzero(ordered["label"].eq(label)) for label in LABEL_ORDER[:2]
              if ordered["label"].eq(label).any()]
    rng = np.random.default_rng(seed)
    accuracy, drop = [], []
    for _ in range(iterations):
        sample = np.concatenate([rng.choice(index, len(index), replace=True) for index in strata])
        accuracy.append(correct[sample].mean())
        if deltas is not None:
            drop.append(deltas[sample].mean())

    def limits(samples):
        return np.quantile(samples, [0.025, 0.975]) if samples else (np.nan, np.nan)

    return (*limits(accuracy), *limits(drop))


def summarize(predictions, iterations, seed):
    records = []
    for scope, data in [("agregado", predictions), ("gerador", predictions)]:
        keys = [*GROUP, "generator"] if scope == "gerador" else GROUP
        for key, frame in data.groupby(keys, sort=False):
            group = dict(zip(keys, key, strict=True))
            baseline = data[(data["protocol"] == group["protocol"])
                            & (data["model"] == group["model"])
                            & (data["degradation"] == "original")]
            if scope == "gerador":
                baseline = baseline[baseline["generator"] == group["generator"]]
            baseline = baseline.set_index("image_id")
            paired = baseline["prediction"].eq(baseline["label"])
            matched = set(paired.index) == set(frame["image_id"])
            original_acc = paired.mean() if matched else np.nan
            stats = measure(frame)
            drop = original_acc - stats["accuracy"]
            relative = 100 * drop / original_acc if original_acc > 0 else np.nan
            low, high, drop_low, drop_high = intervals(frame, iterations, seed, paired)
            records.append({**group, "scope": scope, **stats,
                            "accuracy_ci_low": low, "accuracy_ci_high": high,
                            "accuracy_drop_pp": 100 * drop,
                            "relative_accuracy_drop_pct": relative,
                            "drop_ci_low_pp": 100 * drop_low,
                            "drop_ci_high_pp": 100 * drop_high})
    return pd.DataFrame.from_records(records)
