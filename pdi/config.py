"""Configuração compartilhada, com caminhos relativos à raiz do projeto."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def merge(base, overrides):
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            value = merge(base[key], value)
        merged[key] = value
    return merged


def read_config(file, parents=()):
    file = file.resolve()
    if file in parents:
        raise ValueError(f"Herança circular de configuração: {file}")
    config = yaml.safe_load(file.read_text(encoding="utf-8"))
    if parent := config.pop("extends", None):
        config = merge(read_config(file.parent / parent, (*parents, file)), config)
    return config


def parser(description, *, mode=True):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--config", type=Path)
    if mode:
        cli.add_argument("--mode", choices=("smoke", "experiment"), default="experiment")
    return cli


def load_config(args):
    mode = getattr(args, "mode", "experiment")
    file = args.config or ROOT / "configs" / ("smoke.yaml" if mode == "smoke" else "default.yaml")
    config = read_config(file)
    config["mode"] = mode
    return config


def path(value):
    return ROOT / value


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
