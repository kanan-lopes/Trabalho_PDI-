"""Avaliação retomável. SQLite é a fonte das exportações CSV."""
import gc
import portalocker
import json
import platform
import sqlite3
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import torch
from PIL import Image, __version__ as pillow_version, features

from .config import ROOT, path, sha256, signature
from .data import load_manifest, write_csv
from .images import conditions, degrade, load_image
from .models import DETECTORS, PROMPT, configure_torch, sync
from .training import training_identity

FIELDS = ["dataset", "protocol", "model", "revision", "device", "image_id", "path", "label",
          "generator", "degradation", "intensity", "width", "height", "status", "prediction",
          "raw_response", "fake_score", "preprocess_s", "inference_s", "score_s", "score_error",
          "peak_vram_mib", "process_peak_rss_mib", "error"]


def plan(rows, config):
    seen = config["data"]["train_generator"]
    test = [row for row in rows if row["split"] == "test"]
    if not test:
        raise ValueError("Manifesto sem testes.")
    for row in test:
        protocol = "A/C" if row["generator"] == seen else "B"
        for kind, value in conditions(config["evaluation"]["degradation"], protocol):
            yield row, protocol, kind, value


def metadata(config, device):
    libraries = {}
    for name in ("torch", "torchvision", "Pillow", "transformers", "pandas", "numpy",
                 "scikit-learn", "matplotlib", "safetensors", "huggingface-hub"):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            libraries[name] = None
    return {
        "config": config,
        "pipeline_sha256": signature({
            name: sha256(ROOT / "pdi" / f"{name}.py")
            for name in ("config", "data", "evaluation", "images", "models", "training")
        }),
        "manifest_sha256": sha256(path(config["data"]["manifest"])),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "device": str(device),
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "libraries": libraries,
        "transforms": {"pillow": pillow_version, "jpeg_library": features.version_codec("jpg"),
                       "input": "decodificação com orientação EXIF e conversão RGB",
                       "output": "dimensões da imagem orientada; JPEG subsampling=2 (4:2:0), "
                                 "progressive=False, optimize=False; GaussianBlur radius=sigma"},
        "prompt": PROMPT,
    }


def init_db(db, run):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT);
        CREATE TABLE IF NOT EXISTS models (name TEXT PRIMARY KEY, payload TEXT);
        CREATE TABLE IF NOT EXISTS predictions (
            model TEXT, image_id TEXT, degradation TEXT, intensity REAL, payload TEXT,
            PRIMARY KEY (model, image_id, degradation, intensity));
    """)
    saved = db.execute("SELECT payload FROM run WHERE id=1").fetchone()
    if saved and signature(json.loads(saved[0])) != signature(run):
        raise ValueError(
            "Configuração, manifesto ou runtime divergem. Use outra pasta de resultados.")
    with db:
        db.execute("INSERT OR IGNORE INTO run VALUES (1, ?)",
                   (json.dumps(run),))


def model_status(db, model):
    saved = db.execute(
        "SELECT payload FROM models WHERE name=?", (model,)).fetchone()
    return json.loads(saved[0]) if saved else {}


def save_status(db, model, info):
    with db:
        db.execute("INSERT OR REPLACE INTO models VALUES (?, ?)",
                   (model, json.dumps(info)))


def execute_model(db, jobs, rows, config, device, model, retry_errors):
    started = perf_counter()
    detector = DETECTORS[model](config, device)
    sync(device)
    load_s = perf_counter() - started
    saved = model_status(db, model)
    if saved.get("revision") and saved["revision"] != detector.revision:
        raise ValueError(
            f"Pesos de {model} mudaram. Use outro diretório de resultados.")
    if model == "cnn" and (detector.training["generator"] != config["data"]["train_generator"]
                           or detector.training["identity"] != training_identity(rows)):
        raise ValueError(
            "O checkpoint CNN foi treinado em outra divisão. Treine novamente.")
    info = dict(revision=detector.revision, load_s=load_s, state="in_progress",
                expected=len(jobs), training=getattr(detector, "training", None),
                architecture=getattr(detector, "architecture", "resnet18"),
                dtype=str(getattr(detector, "model_dtype", torch.float32)),
                load_measurements_s=[*saved.get("load_measurements_s", []), load_s])

    root = path(config["data"]["root"])
    known = {(image_id, kind, intensity): json.loads(payload)["status"]
             for image_id, kind, intensity, payload in db.execute(
                 "SELECT image_id, degradation, intensity, payload FROM predictions WHERE model=?",
                 (model,))}
    todo = [(row, protocol, kind, level) for row, protocol, kind, level in jobs
            if (row["image_id"], kind, level) not in known
            or (retry_errors and known[row["image_id"], kind, level] == "error")]
    if todo:
        warmups = config["evaluation"]["warmup"]
        for i in range(warmups):
            row, _, kind, level = todo[i % len(todo)]
            detector.predict(
                degrade(load_image(root / row["path"]), kind, level))
    save_status(db, model, info)
    for row, protocol, kind, intensity in todo:
        result = {key: row[key] for key in ("dataset", "image_id", "path", "label", "generator",
                                            "width", "height")}
        result.update(protocol=protocol, model=model, device=str(device), revision=detector.revision,
                      degradation=kind, intensity=intensity)
        try:
            image = degrade(load_image(root / row["path"]), kind, intensity)
            prediction = detector.predict(image)
            result.update(asdict(prediction),
                          status="ok" if prediction.prediction else "invalid")
        except (OSError, RuntimeError, ValueError, MemoryError, Image.DecompressionBombError) as exc:
            result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        if result["status"] == "error" and device.type == "cuda":
            torch.cuda.empty_cache()
        with db:
            db.execute("INSERT OR REPLACE INTO predictions VALUES (?, ?, ?, ?, ?)",
                       (model, row["image_id"], kind, intensity, json.dumps(result)))
    states = [json.loads(payload)["status"] for (payload,) in db.execute(
        "SELECT payload FROM predictions WHERE model=?", (model,))]
    errors = states.count("error")
    info.update(state="complete_with_errors" if errors else "complete",
                processed=len(states), errors=errors, invalid=states.count("invalid"))
    save_status(db, model, info)
    print(f"{model}: {len(todo)} novas, {len(states)}/{len(jobs)} no banco, {errors} erros, "
          f"{info['invalid']} respostas inválidas.", flush=True)
    return errors


def export(db, out):
    predictions = (json.loads(payload) for (payload,) in db.execute(
        "SELECT payload FROM predictions ORDER BY model, image_id, degradation, intensity"))
    write_csv(out / "csv/predictions.csv", FIELDS, predictions)
    run = json.loads(db.execute(
        "SELECT payload FROM run WHERE id=1").fetchone()[0])
    run["models"] = {model: json.loads(data) for model, data in db.execute(
        "SELECT name, payload FROM models ORDER BY name")}
    (out / "run.json").write_text(json.dumps(run,
                                             indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate(config, models, retry_errors=False):
    device = configure_torch(config)
    rows = load_manifest(config)
    jobs = list(plan(rows, config))
    if config["evaluation"]["warmup"] < 0 or config["evaluation"]["bootstrap"] < 0:
        raise ValueError("warmup e bootstrap devem ser não negativos.")
    keys = {(row["image_id"], kind, level) for row, _, kind, level in jobs}
    if len(keys) != len(jobs):
        raise ValueError("Condições duplicadas no plano experimental.")
    out = path(config["evaluation"]["output"])
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    with (out / ".evaluation.lock").open("a") as lock, closing(
            sqlite3.connect(out / "run.sqlite3")) as db:
        try:
            portalocker.lock(
                lock, portalocker.LOCK_EX | portalocker.LOCK_NB
            )
        except portalocker.exceptions.LockException as exc:
            raise RuntimeError(
                f"Já há uma avaliação em andamento em {out}.") from exc
        init_db(db, metadata(config, device))
        try:
            for model in models:
                failure = None
                try:
                    if execute_model(db, jobs, rows, config, device, model, retry_errors):
                        failed.append(model)
                except Exception as exc:
                    failure = f"{type(exc).__name__}: {exc}"
                    failed.append(model)
                if failure is not None:
                    previous = model_status(db, model)
                    save_status(
                        db, model, {**previous, "state": "blocked", "error": failure})
                    print(f"{model}: {failure}", flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        finally:
            export(db, out)
    return failed
