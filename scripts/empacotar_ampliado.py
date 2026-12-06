from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_STORED
import csv

ROOT = Path(__file__).resolve().parents[1]

manifesto = ROOT / "data/manifests/ampliado.csv"
config = ROOT / "configs/ampliado.yaml"
checkpoint = ROOT / "checkpoints/resnet18_ampliado.pt"
saida = ROOT / "ampliado_colab.zip"

with manifesto.open(encoding="utf-8", newline="") as f:
    imagens = list(csv.DictReader(f))

print(f"Imagens no manifesto: {len(imagens)}")

if len(imagens) != 576:
    raise ValueError("Esperadas 576 imagens.")

arquivos = [
    ("data/manifests/ampliado.csv", manifesto),
    ("configs/ampliado.yaml", config),
    ("checkpoints/resnet18_ampliado.pt", checkpoint),
]

for imagem in imagens:
    relativo = PurePosixPath(imagem["path"])

    if relativo.is_absolute() or ".." in relativo.parts:
        raise ValueError(f"Caminho inválido: {relativo}")

    caminho_zip = PurePosixPath(
        "data/raw/genimage_ampliado"
    ) / relativo

    caminho_local = ROOT.joinpath(*caminho_zip.parts)
    arquivos.append((str(caminho_zip), caminho_local))

for nome, caminho in arquivos:
    if not caminho.is_file():
        raise FileNotFoundError(caminho)

with ZipFile(saida, "w", compression=ZIP_STORED) as zipf:
    for nome, caminho in arquivos:
        zipf.write(caminho, arcname=nome)

print(f"ZIP criado: {saida}")
print(f"Arquivos incluídos: {len(arquivos)}")
print(f"Tamanho: {saida.stat().st_size / 1024**2:.1f} MB")