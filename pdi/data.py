"""Amostragem balanceada e deduplicação global dos exemplos selecionados."""
import csv
import itertools
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import path, sha256
from .images import load_image

LABELS = {"REAL": 0, "FAKE": 1}
FOLDERS = {"REAL": "nature", "FAKE": "ai"}
FIELDS = ["image_id", "path", "label", "generator", "source_id", "category", "split",
          "official_split", "dataset", "sha256", "dhash", "width", "height"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


def write_csv(file, fields, rows):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(file):
    with file.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def dhash(image):
    gray = image.convert("L")
    horizontal = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    vertical = np.asarray(gray.resize((8, 9), Image.Resampling.LANCZOS))
    bits = np.concatenate([(horizontal[:, 1:] > horizontal[:, :-1]).ravel(),
                           (vertical[1:, :] > vertical[:-1, :]).ravel()])
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


class DuplicateIndex:
    """Indexa blocos disjuntos; qualquer hash a até d bits coincide em pelo menos um."""
    def __init__(self, distance):
        if not 0 <= distance <= 8:
            raise ValueError("near_duplicate_distance deve estar entre 0 e 8.")
        self.distance = distance
        self.block = 128 // (distance + 1)
        self.mask = (1 << self.block) - 1
        self.buckets = defaultdict(set)
        self.digests = set()
        self.sources = set()

    def keys(self, fingerprint):
        return [(i, (fingerprint >> (i * self.block)) & self.mask)
                for i in range(self.distance + 1)]

    def contains(self, row):
        source = row["source_id"]
        if row["sha256"] in self.digests or (source and source in self.sources):
            return True
        fingerprint = int(row["dhash"], 16)
        neighbors = itertools.chain.from_iterable(self.buckets.get(key, ())
                                                  for key in self.keys(fingerprint))
        return any((fingerprint ^ other).bit_count() <= self.distance for other in neighbors)

    def add(self, row):
        self.digests.add(row["sha256"])
        if row["source_id"]:
            self.sources.add(row["source_id"])
        fingerprint = int(row["dhash"], 16)
        for key in self.keys(fingerprint):
            self.buckets[key].add(fingerprint)


def make_smoke(root):
    """Cria figuras determinísticas em diretório reservado para desenvolvimento."""
    marker = root / ".pdi-smoke-v1"
    if root.exists() and not marker.is_file():
        raise ValueError(f"Use um diretório vazio/inexistente para dados smoke: {root}")
    root.mkdir(parents=True, exist_ok=True)
    marker.touch(exist_ok=True)
    rng = np.random.default_rng(120)
    for generator, split, folder in itertools.product(
            ("formas_a", "formas_b"), ("train", "val"), FOLDERS.values()):
        target = root / generator / split / folder
        target.mkdir(parents=True, exist_ok=True)
        for i in range(20):
            color = rng.integers(35, 215, (1, 1, 3))
            pixels = np.clip(color + rng.normal(0, 12, (192, 192, 3)), 0, 255)
            image = Image.fromarray(pixels.astype("uint8"))
            draw = ImageDraw.Draw(image)
            for _ in range(15):
                x, y = rng.integers(0, 165, 2)
                size = rng.integers(8, 40)
                rgb = tuple(map(int, rng.integers(0, 256, 3)))
                box = (int(x), int(y), int(x + size), int(y + size))
                shape = draw.ellipse if folder == "nature" else draw.rectangle
                shape(box, fill=rgb)
            file = target / f"{i:03}.png"
            if not file.exists():
                image.save(file)


def inspect_image(root, file, metadata, label, generator, official_split, dataset):
    relative = file.relative_to(root).as_posix()
    info = metadata.get(relative, {})
    image = load_image(file)
    digest = sha256(file)
    return dict(image_id=digest, path=relative, label=label, generator=generator,
                source_id=info.get("source_id", ""), category=info.get("category", ""),
                official_split=official_split, dataset=dataset, sha256=digest,
                dhash=f"{dhash(image):032x}", width=image.width, height=image.height)


def prepare(config):
    data = config["data"]
    root = path(data["root"])
    dataset = "smoke_artificial" if config["mode"] == "smoke" else "genimage"
    if dataset == "smoke_artificial":
        make_smoke(root)
    elif (root / ".pdi-smoke-v1").exists():
        raise ValueError("Dados artificiais exigem --mode smoke.")

    seen = data["train_generator"]
    unseen = data["test_generators"]
    if seen in unseen or len(unseen) != len(set(unseen)):
        raise ValueError("Geradores reservados devem ser únicos e diferentes do gerador de treino.")
    if any(Path(name).name != name or name in {"", ".", ".."} for name in [seen, *unseen]):
        raise ValueError("Informe o nome de cada pasta de gerador diretamente em data.root.")
    for key in ("train_per_class", "validation_per_class", "test_per_class"):
        if not isinstance(data[key], int) or data[key] < 1:
            raise ValueError(f"{key} deve ser inteiro positivo.")

    metadata = {}
    if data["metadata"]:
        for row in read_csv(path(data["metadata"])):
            if row["path"] in metadata:
                raise ValueError(f"Metadado duplicado: {row['path']}")
            metadata[row["path"]] = row

    index = DuplicateIndex(data["near_duplicate_distance"])
    rng = random.Random(config["seed"])
    manifest, rejected = [], []

    def candidates(generator, official, label):
        directory = root / generator / official / FOLDERS[label]
        if not directory.is_dir():
            raise FileNotFoundError(f"Pasta GenImage ausente: {directory}")
        files = sorted(file for file in directory.rglob("*")
                       if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS)
        rng.shuffle(files)
        return [file for file in files if file.resolve().is_relative_to(directory.resolve())]

    def sample(generator, official, quotas):
        pools = {label: candidates(generator, official, label) for label in LABELS}
        if data["category_match"]:
            categories = [{metadata.get(f.relative_to(root).as_posix(), {}).get("category")
                           for f in files} for files in pools.values()]
            common = (categories[0] & categories[1]) - {None, ""}
        else:
            common = {None}
        queues = defaultdict(list)
        for label, files in pools.items():
            for file in files:
                category = (metadata.get(file.relative_to(root).as_posix(), {}).get("category")
                            if data["category_match"] else None)
                if category in common:
                    queues[label, category].append(file)

        def take(label, category, pending=None):
            while queues[label, category]:
                file = queues[label, category].pop()
                try:
                    row = inspect_image(root, file, metadata, label, generator, official, dataset)
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    rejected.append({"path": file.relative_to(root).as_posix(), "reason": str(exc)})
                    continue
                reason = None
                if index.contains(row):
                    reason = "duplicata exata, perceptual ou source_id já selecionado"
                if pending is not None and (
                        row["sha256"] == pending["sha256"]
                        or (row["source_id"] and row["source_id"] == pending["source_id"])
                        or (int(row["dhash"], 16) ^ int(pending["dhash"], 16)).bit_count()
                        <= index.distance):
                    reason = "duplicata do outro membro do par"
                if reason:
                    rejected.append({"path": row["path"], "reason": reason})
                else:
                    return row
            return None

        active = sorted(common, key=str)
        for split, required in quotas:
            count = 0
            while count < required and active:
                category = active.pop(0)
                real = take("REAL", category)
                fake = take("FAKE", category, real) if real else None
                if fake is None:
                    continue
                for row in (real, fake):
                    row["split"] = split
                    index.add(row)
                    manifest.append(row)
                active.append(category)
                count += 1
            if count < required:
                raise ValueError(f"{generator}/{official}/{split}: apenas {count} de {required} "
                                 "pares válidos. Confira dados, categorias, duplicatas e cotas.")

    file = path(data["manifest"])
    try:
        for generator in [seen, *unseen]:
            sample(generator, "val", [("test", data["test_per_class"])])
        sample(seen, "train", [("train", data["train_per_class"]),
                              ("validation", data["validation_per_class"])])
    finally:
        write_csv(file.with_suffix(".rejected.csv"), ["path", "reason"], rejected)
    write_csv(file, FIELDS, manifest)
    return manifest


def load_manifest(config):
    data = config["data"]
    rows = read_csv(path(data["manifest"]))
    if not rows:
        raise ValueError("Manifesto vazio.")
    index = DuplicateIndex(data["near_duplicate_distance"])
    root = path(data["root"]).resolve()
    expected = "smoke_artificial" if config["mode"] == "smoke" else "genimage"
    seen = data["train_generator"]
    allowed = {seen, *data["test_generators"]}
    for row in rows:
        split = row["split"]
        if (row["label"] not in LABELS or row["dataset"] != expected
                or split not in {"train", "validation", "test"}
                or row["generator"] not in allowed
                or row["official_split"] != ("val" if split == "test" else "train")
                or (row["generator"] != seen and split != "test")):
            raise ValueError(f"Rótulo, modo, gerador ou split inválido: {row['path']}")
        relative = Path(row["path"])
        directory = (root / row["generator"] / row["official_split"] / FOLDERS[row["label"]])
        file = (root / relative).resolve()
        if not directory.is_relative_to(root) or not file.is_relative_to(directory):
            raise ValueError(f"Caminho fora do split/classe declarados: {row['path']}")
        if sha256(file) != row["sha256"] or row["image_id"] != row["sha256"]:
            raise ValueError(f"Imagem alterada: {row['path']}. Gere o manifesto novamente.")
        if index.contains(row):
            raise ValueError(f"Duplicata no manifesto: {row['path']}")
        index.add(row)
    counts = Counter((row["generator"], row["split"], row["label"]) for row in rows)
    expected_counts = {(generator, "test", label): data["test_per_class"]
                       for generator in allowed for label in LABELS}
    for label in LABELS:
        expected_counts[seen, "train", label] = data["train_per_class"]
        expected_counts[seen, "validation", label] = data["validation_per_class"]
    if counts != expected_counts:
        raise ValueError("As contagens do manifesto divergem da configuração. Prepare os dados novamente.")
    return rows
