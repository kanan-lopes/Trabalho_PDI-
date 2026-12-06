import json
from pathlib import Path

import pandas as pd
import pytest

from pdi.config import ROOT, read_config
from pdi.data import prepare
from pdi.evaluation import DETECTORS, evaluate, plan
from pdi.metrics import measure, summarize
from pdi.models import Prediction
from pdi.report import export_comparison, generate_report


def test_metrics_count_invalid_and_use_continuous_scores():
    data = pd.DataFrame(dict(
        image_id=list("abcd"), protocol="A/C", model="vlm", degradation="original",
        intensity=0, generator="g", label=["REAL", "REAL", "FAKE", "FAKE"],
        prediction=["REAL", "FAKE", "FAKE", None], fake_score=[.1, .6, .8, None],
        status=["ok", "ok", "ok", "invalid"], inference_s=.02, preprocess_s=.005,
        score_s=.01, peak_vram_mib=None, process_peak_rss_mib=100,
    ))
    report = measure(data)
    assert report["accuracy"] == .5
    assert report["precision"] == report["recall"] == report["f1"] == .5
    assert report["cm_fake_invalid"] == 1
    assert report["score_count"] == 3 and pd.isna(report["roc_auc"])
    data.loc[3, "fake_score"] = .7
    assert measure(data)["roc_auc"] == 1
    degraded = data.assign(degradation="jpeg", intensity=30, prediction="REAL")
    summary = summarize(pd.concat([data, degraded]), iterations=20, seed=42)
    assert len(summary) == 4
    assert summary["accuracy_drop_pp"].eq(0).all()


def test_evaluate_resume_and_report(tmp_path, monkeypatch):
    settings = read_config(ROOT / "configs/smoke.yaml")
    settings["mode"] = "smoke"
    settings["data"].update(root=str(tmp_path / "raw"), manifest=str(tmp_path / "manifest.csv"),
                            train_per_class=2, validation_per_class=2, test_per_class=2)
    settings["evaluation"].update(output=str(tmp_path / "results"), warmup=0, bootstrap=5,
                                  degradation={"jpeg": [30], "blur": [1.5]})
    rows = prepare(settings)
    jobs = list(plan(rows, settings))
    assert len(jobs) == 16
    assert {protocol for _, protocol, _, _ in jobs} == {"A/C", "B"}
    for row, protocol, kind, _ in jobs:
        assert row["split"] == "test"
        if protocol == "B":
            assert kind == "original" and row["generator"] == "formas_b"
    calls = []

    class TestDetector:
        revision = "test-weights"

        def __init__(self, config, device):
            pass

        def predict(self, image):
            calls.append(image.size)
            return Prediction("FAKE", "FAKE", .8, .001, .01, .003, None, 100)

    monkeypatch.setitem(DETECTORS, "vlm", TestDetector)
    assert evaluate(settings, ["vlm"]) == []
    assert len(calls) == len(jobs)
    assert evaluate(settings, ["vlm"]) == []
    assert len(calls) == len(jobs)
    out = generate_report(settings)
    assert out == Path(settings["evaluation"]["output"])
    assert pd.read_csv(out / "csv/predictions.csv").shape[0] == len(jobs)
    assert (out / "figures/jpeg.png").is_file()
    assert (out / "figures/blur.pdf").is_file()
    comparison = pd.read_csv(out / "csv/comparison.csv")
    assert comparison["valid_pairs"].eq(0).all()
    assert comparison["vlm_only"].sum() == len(jobs)
    assert json.loads((out / "run.json").read_text())["models"]["vlm"]["processed"] == len(jobs)

    settings["seed"] += 1
    with pytest.raises(ValueError, match="divergem"):
        evaluate(settings, ["vlm"])


def test_comparison_pairs_models_before_measuring_disagreement(tmp_path):
    items = pd.DataFrame(dict(image_id=["a", "b", "a"], label=["FAKE", "REAL", "FAKE"],
                              model=["cnn", "cnn", "vlm"], prediction=["FAKE", "REAL", "REAL"],
                              status="ok", protocol="A/C", generator="g", degradation="original",
                              intensity=0))
    export_comparison(items, tmp_path)
    comparison = pd.read_csv(tmp_path / "comparison.csv").iloc[0]
    assert comparison["cnn_only"] == comparison["valid_pairs"] == 1
    assert comparison["disagreement_rate"] == 1
    assert comparison["accuracy_cnn_minus_vlm_pp"] == 100
    assert pd.read_csv(tmp_path / "paired_disagreements.csv")["image_id"].tolist() == ["a"]
