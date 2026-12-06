"""Decodificação RGB e transformações independentes sobre a imagem original."""
from io import BytesIO
from numbers import Integral, Real

from PIL import Image, ImageFilter, ImageOps


def load_image(source):
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def degrade(image, kind, intensity=None):
    if kind == "original":
        return image.copy()
    if kind == "jpeg" and isinstance(intensity, Integral) and 1 <= intensity <= 100:
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=intensity, subsampling=2,
                       optimize=False, progressive=False)
            buffer.seek(0)
            return load_image(buffer)
    if kind == "blur" and isinstance(intensity, Real) and 0 < intensity < float("inf"):
        return image.filter(ImageFilter.GaussianBlur(float(intensity)))
    raise ValueError(f"Degradação ou intensidade inválida: {kind}, {intensity}")


def conditions(config, protocol):
    yield "original", 0
    if protocol == "A/C":
        for kind, levels in config.items():
            yield from ((kind, level) for level in levels)
