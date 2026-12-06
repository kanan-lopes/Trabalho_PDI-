from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageChops

from pdi.config import ROOT, read_config
from pdi.data import DuplicateIndex, dhash, load_manifest, prepare
from pdi.images import degrade, load_image


@pytest.fixture
def smoke_config(tmp_path):
    settings = read_config(ROOT / "configs/smoke.yaml")
    settings["mode"] = "smoke"
    settings["data"].update(root=str(tmp_path / "raw"), manifest=str(tmp_path / "manifest.csv"))
    settings["evaluation"]["output"] = str(tmp_path / "results")
    return settings


def test_prepare_balance_and_generator_holdout(smoke_config):
    rows = prepare(smoke_config)
    assert rows == prepare(smoke_config)
    assert len(rows) == len(load_manifest(smoke_config)) == 40
    assert len({row["image_id"] for row in rows}) == len(rows)
    for split in ("train", "validation", "test"):
        selected = [row for row in rows if row["split"] == split]
        counts = Counter(row["label"] for row in selected)
        assert counts["REAL"] == counts["FAKE"] > 0
        assert all(not row["source_id"] for row in selected)
        if split != "test":
            assert {row["generator"] for row in selected} == {"formas_a"}
            assert {row["official_split"] for row in selected} == {"train"}
        else:
            assert {row["official_split"] for row in selected} == {"val"}
            assert {row["generator"] for row in selected} == {"formas_a", "formas_b"}


def test_manifest_detects_changed_file_and_bad_label(smoke_config):
    rows = prepare(smoke_config)
    manifest = Path(smoke_config["data"]["manifest"])
    original = manifest.read_text()
    manifest.write_text(original.replace(",REAL,", ",OTHER,", 1))
    with pytest.raises(ValueError, match="Rótulo"):
        load_manifest(smoke_config)
    manifest.write_text(original)
    original_image = Path(smoke_config["data"]["root"]) / rows[0]["path"]
    original_image.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Imagem alterada"):
        load_manifest(smoke_config)
    original_image.unlink()
    with pytest.raises(FileNotFoundError):
        load_manifest(smoke_config)


def test_duplicate_index_catches_reencoded_and_known_sources():
    rng = np.random.default_rng(1)
    image = Image.fromarray(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8))
    first = dict(sha256="first", source_id="source", dhash=f"{dhash(image):032x}")
    neighbor = dict(sha256="different", source_id="", dhash=f"{int(first['dhash'], 16) ^ 3:032x}")
    index = DuplicateIndex(4)
    index.add(first)
    assert index.contains(neighbor)
    assert index.contains(dict(neighbor, dhash="0", source_id="source"))
    assert not index.contains(dict(neighbor, dhash="0"))


def test_load_orientation_and_corrupt_file(tmp_path):
    file = tmp_path / "test.jpg"
    image = Image.new("L", (20, 10), color=128)
    exif = image.getexif()
    exif[274] = 6
    image.save(file, exif=exif)
    loaded = load_image(file)
    assert (loaded.size, loaded.mode) == ((10, 20), "RGB")
    file.write_bytes(b"corrupted")
    with pytest.raises(OSError):
        load_image(file)


def test_degradations_do_not_modify_pixels_or_labels():
    pixels = np.indices((96, 96)).sum(axis=0) % 2 * 255
    original = Image.fromarray(pixels.astype("uint8")).convert("RGB")
    example = {"label": "FAKE", "image": original}
    before = original.tobytes()
    for kind, level in [("jpeg", 30), ("blur", 3.0)]:
        result = degrade(example["image"], kind, level)
        assert result.size == original.size and result.mode == "RGB"
        assert ImageChops.difference(result, original).getbbox()
        assert result.tobytes() == degrade(original, kind, level).tobytes()
        assert example["label"] == "FAKE" and original.tobytes() == before
    assert np.asarray(degrade(original, "blur", 3.0)).std() < np.asarray(original).std()
    with pytest.raises(ValueError):
        degrade(original, "jpeg", 0)


def test_category_matching_uses_known_metadata(smoke_config):
    from pdi.data import make_smoke, write_csv

    root = Path(smoke_config["data"]["root"])
    make_smoke(root)
    metadata = root.parent / "metadata.csv"
    write_csv(metadata, ["path", "source_id", "category"], [
        {"path": file.relative_to(root).as_posix(), "category": str(int(file.stem) % 2)}
        for file in sorted(root.rglob("*.png"))
    ])
    smoke_config["data"].update(metadata=str(metadata), category_match=True)
    rows = prepare(smoke_config)
    counts = Counter((row["generator"], row["split"], row["category"], row["label"])
                     for row in rows)
    for generator, split, category, _ in counts:
        assert counts[generator, split, category, "REAL"] == counts[generator, split, category, "FAKE"]
        assert category in {"0", "1"}
