"""Exporta tabelas, gráficos e exemplos qualitativos a partir das predições."""
import json
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "pdi-matplotlib"))

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .config import path, sha256
from .images import degrade, load_image
from .metrics import LABEL_ORDER, summarize

matplotlib.use("Agg")
from matplotlib import pyplot as plt

METRIC_LABELS = {"accuracy": "Acurácia", "f1": "F1-score (FAKE)",
                 "inference_mean_s": "Tempo médio de inferência (s)"}
PAIR_KEYS = ["image_id", "protocol", "generator", "degradation", "intensity", "label"]


def export_comparison(predictions, directory):
    cnn = predictions.loc[predictions["model"] == "cnn", [*PAIR_KEYS, "prediction", "status"]]
    vlm = predictions.loc[predictions["model"] == "vlm", [*PAIR_KEYS, "prediction", "status"]]
    joined = cnn.merge(vlm, on=PAIR_KEYS, how="outer", suffixes=("_cnn", "_vlm"),
                       indicator=True, validate="one_to_one")
    joined["valid_pair"] = joined["prediction_cnn"].notna() & joined["prediction_vlm"].notna()
    joined["disagree"] = joined["valid_pair"] & joined["prediction_cnn"].ne(joined["prediction_vlm"])
    joined["correct_cnn"] = joined["prediction_cnn"].eq(joined["label"])
    joined["correct_vlm"] = joined["prediction_vlm"].eq(joined["label"])
    rows = []
    keys = ["protocol", "generator", "degradation", "intensity"]
    for key, group in joined.groupby(keys):
        attempted = group["_merge"].eq("both")
        valid = group["valid_pair"].sum()
        disagreements = group["disagree"].sum()
        rows.append(dict(zip(keys, key, strict=True)) | {
            "n": len(group),
            "paired_attempts": int(attempted.sum()),
            "cnn_only": int(group["_merge"].eq("left_only").sum()),
            "vlm_only": int(group["_merge"].eq("right_only").sum()),
            "valid_pairs": int(valid),
            "label_disagreements": int(disagreements),
            "disagreement_rate": disagreements / valid if valid else np.nan,
            "accuracy_cnn_minus_vlm_pp": (100 * (group.loc[attempted, "correct_cnn"].mean()
                                                - group.loc[attempted, "correct_vlm"].mean())
                                          if attempted.any() else np.nan),
        })
    pd.DataFrame(rows).to_csv(directory / "comparison.csv", index=False)
    joined[joined["disagree"]].to_csv(directory / "paired_disagreements.csv", index=False)


def save_figure(fig, directory, name, note):
    directory.mkdir(parents=True, exist_ok=True)
    if note:
        fig.supxlabel(note, fontsize=8, color="#8c2929")
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_metrics(summary, predictions, out, note):
    aggregate = summary[summary["scope"] == "agregado"]
    original = aggregate[aggregate["degradation"] == "original"]
    figures = out / "figures"
    for metric, title in METRIC_LABELS.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        values = original.pivot(index="protocol", columns="model", values=metric)
        values.plot.bar(ax=ax, rot=0)
        ax.set(xlabel="Protocolo (B: geradores reservados)", ylabel=title, title=title)
        if metric != "inference_mean_s":
            ax.set_ylim(0, 1.05)
        save_figure(fig, figures, metric, note)

    for kind, axis in [("jpeg", "Qualidade JPEG"), ("blur", "Raio gaussiano (pixels)")]:
        subset = aggregate[aggregate["degradation"] == kind]
        if subset.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for model, group in subset.groupby("model"):
            group = group.sort_values("intensity")
            axes[0].plot(group["intensity"], group["accuracy"], "o-", label=model)
            axes[1].plot(group["intensity"], group["relative_accuracy_drop_pct"], "o-",
                         label=model)
        axes[0].set(xlabel=axis, ylabel="Acurácia", ylim=(0, 1.05))
        axes[1].set(xlabel=axis, ylabel="Queda relativa de acurácia (%)")
        for ax in axes:
            ax.legend()
        save_figure(fig, figures, kind, note)

    per_generator = summary[(summary["scope"] == "gerador")
                            & (summary["degradation"] == "original")]
    fig, ax = plt.subplots(figsize=(8, 4))
    per_generator.pivot(index="generator", columns="model", values="accuracy").plot.bar(
        ax=ax, rot=15)
    ax.set(xlabel="Subconjunto por gerador", ylabel="Acurácia", ylim=(0, 1.05))
    save_figure(fig, figures, "generators", note)

    for (protocol, model, kind, level), subset in predictions.groupby(
            ["protocol", "model", "degradation", "intensity"]):
        counts = pd.crosstab(subset["label"], subset["prediction"].fillna("INVALID"))
        matrix = counts.reindex(index=LABEL_ORDER[:2], columns=LABEL_ORDER, fill_value=0)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(matrix, cmap="Blues", vmin=0)
        for (row, col), count in np.ndenumerate(matrix.to_numpy()):
            ax.text(col, row, count, ha="center", va="center",
                    color="white" if count > matrix.to_numpy().max() / 2 else "black")
        ax.set(xticks=range(3), xticklabels=LABEL_ORDER, yticks=range(2),
               yticklabels=LABEL_ORDER[:2], xlabel="Predição", ylabel="Rótulo verdadeiro",
               title=f"{model} · {protocol} · {kind} {level:g}")
        save_figure(fig, figures, f"confusion_{protocol.replace('/', '')}_{model}_{kind}_{level:g}",
                    note)

    for protocol, subset in original.groupby("protocol"):
        available = subset.dropna(subset=["roc_auc"])
        if available.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 5))
        for row in available.itertuples():
            data = predictions[(predictions["model"] == row.model)
                               & (predictions["protocol"] == protocol)
                               & (predictions["degradation"] == "original")]
            fpr, tpr, _ = roc_curve(data["label"].eq("FAKE"), data["fake_score"])
            ax.plot(fpr, tpr, label=f"{row.model} (AUC={row.roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos",
               title=f"ROC · protocolo {protocol}")
        ax.legend()
        save_figure(fig, figures, f"roc_{protocol.replace('/', '')}", note)


def export_examples(predictions, root, out, note):
    original = predictions[(predictions["degradation"] == "original")
                           & (predictions["protocol"] == "A/C")]
    predictions = predictions.set_index(["image_id", "degradation", "intensity"]).sort_index()
    available = original[original["prediction"].notna()]
    correct = available["prediction"].eq(available["label"])
    choices = {
        "real_acerto": available[(available["label"] == "REAL") & correct],
        "real_erro": available[(available["label"] == "REAL") & ~correct],
        "fake_acerto": available[(available["label"] == "FAKE") & correct],
        "fake_erro": available[(available["label"] == "FAKE") & ~correct],
    }
    labels = original[["image_id", "model", "prediction"]].rename(
        columns={"prediction": "original_prediction"})
    variants = predictions.reset_index().query("protocol == 'A/C' and degradation != 'original'")
    paired = variants.merge(labels, on=["image_id", "model"])
    changed = paired[paired["prediction"].notna() & paired["original_prediction"].notna()
                     & paired["prediction"].ne(paired["original_prediction"])]
    choices["mudanca_jpeg"] = changed[changed["degradation"] == "jpeg"]
    choices["mudanca_blur"] = changed[changed["degradation"] == "blur"]
    examples = []
    for case, candidates in choices.items():
        if candidates.empty:
            examples.append({"case": case, "status": "sem exemplo observado"})
            continue
        row = candidates.sort_values(["image_id", "model", "intensity"]).iloc[0]
        file = root / row["path"]
        if sha256(file) != row["image_id"]:
            raise ValueError(f"Imagem de exemplo alterada após a avaliação: {file}")
        image = load_image(file)
        panels = [("original", 0)]
        if row["degradation"] != "original":
            panels.append((row["degradation"], row["intensity"]))
        fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4.7), squeeze=False)
        values = {"case": case, "status": "observado", "image_id": row["image_id"],
                  "path": row["path"], "label": row["label"], "selected_by": row["model"],
                  "condition": row["degradation"], "intensity": row["intensity"]}
        for ax, (kind, level) in zip(axes[0], panels, strict=True):
            group = predictions.loc[[(row["image_id"], kind, level)]].set_index("model")
            caption = []
            for model in ("cnn", "vlm"):
                label = (group.loc[model, "prediction"] or "INVÁLIDA/ERRO"
                         if model in group.index else "sem execução")
                caption.append(f"{model.upper()}: {label}")
                values[f"{kind}_{model}"] = label
            ax.imshow(degrade(image, kind, int(level) if kind == "jpeg" else level))
            ax.set_title(f"{kind} {level:g} · Verdade: {row['label']}\n" + " | ".join(caption),
                         fontsize=9)
            ax.axis("off")
        save_figure(fig, out / "examples", case, note)
        examples.append(values)
    pd.DataFrame(examples).to_csv(out / "csv/examples.csv", index=False)


def generate_report(config):
    out = path(config["evaluation"]["output"])
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if config != meta["config"] or sha256(path(config["data"]["manifest"])) != meta["manifest_sha256"]:
        raise ValueError("Use a configuração e o manifesto da execução registrada em run.json.")
    predictions = pd.read_csv(out / "csv/predictions.csv")
    if predictions.empty:
        raise ValueError("Nenhuma predição exportada. Execute run_experiments.py primeiro.")
    # Mantém os campos textuais vazios para relatórios sem inferência concluída.
    predictions["prediction"] = predictions["prediction"].astype(object).where(
        predictions["prediction"].notna(), None)
    expected_models = {"cnn", "vlm"}
    complete_models = {model for model, info in meta["models"].items()
                       if info["state"] == "complete"}
    note = "SMOKE · dados artificiais de desenvolvimento" if config["mode"] == "smoke" else ""
    if complete_models != expected_models:
        note += (" | " if note else "") + "Execução parcial · ver run.json"
    summary = summarize(predictions, config["evaluation"]["bootstrap"], config["seed"])
    summary["dataset"] = predictions["dataset"].iloc[0]
    csv = out / "csv"
    summary.to_csv(csv / "metrics.csv", index=False)
    summary.query("scope == 'agregado'").to_csv(csv / "summary.csv", index=False)
    summary.query("scope == 'gerador'").to_csv(csv / "by_generator.csv", index=False)
    times = ["protocol", "model", "scope", "generator", "degradation", "intensity", "n",
             "preprocess_mean_s", "inference_mean_s", "inference_median_s", "inference_p95_s",
             "score_mean_s", "images_per_s", "images_per_s_with_score", "peak_vram_mib",
             "process_peak_rss_mib"]
    summary[times].assign(load_s=summary["model"].map(
        {model: info.get("load_s") for model, info in meta["models"].items()})).to_csv(
        csv / "timings.csv", index=False)
    predictions[predictions["prediction"].ne(predictions["label"])].to_csv(
        csv / "incorrect.csv", index=False)
    export_comparison(predictions, csv)
    export_examples(predictions, path(config["data"]["root"]), out, note)
    plot_metrics(summary, predictions, out, note)
    return out
