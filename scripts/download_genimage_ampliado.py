"""Baixa uma amostra piloto do GenImage (HF Arrow), preservando bytes e splits.

Coloque em scripts/download_genimage_pilot.py no repositório Trabalho_PDI-.
Uso: python scripts/download_genimage_pilot.py
Requer: pip install datasets pillow
"""
from __future__ import annotations

import io
from collections import Counter
from pathlib import Path

from datasets import Image as HFImage, load_dataset
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DESTINO = ROOT / 'data' / 'raw' / 'genimage_ampliado'
REPO = 'nebula/GenImage-arrow'
# config HF, split HF, destino no projeto, total por classe (com folga)
PLAN = [
    ('sd14-train', 'train', 'Stable Diffusion V1.4', 'train', 200),
    ('sd14-test', 'test', 'Stable Diffusion V1.4', 'val', 80),
    ('midjourney-test', 'test', 'Midjourney', 'val', 80),
]
# GenImage no Hugging Face: 0 = imagem real; 1 = imagem gerada.
FOLDERS = {0: 'nature', 1: 'ai'}


def baixar(config: str, hf_split: str, generator: str, official_split: str,
           quantidade: int, seed: int) -> None:
    print(
        f'\nBaixando {config} ({hf_split}) para {generator}/{official_split}...', flush=True)
    ds = load_dataset(REPO, config, split=hf_split, streaming=True)
    ds = ds.cast_column('image', HFImage(decode=False))
    # Pequeno buffer: não requer carregar o conjunto inteiro em memória.
    ds = ds.shuffle(seed=seed, buffer_size=64)
    counts = Counter()
    for idx, row in enumerate(ds):
        if idx > 15000:
            break
        label = int(row['label'])
        if label not in FOLDERS or counts[label] >= quantidade:
            continue
        source = Path(row['image_path'])
        if len(source.parts) < 3 or source.parts[-3] != hf_split or source.parts[-2] != FOLDERS[label]:
            raise ValueError(
                f'Caminho/rótulo inesperado no dataset: {source} ({label})')
        embedded = row['image']
        raw = embedded.get('bytes') if isinstance(embedded, dict) else None
        if not raw:
            raise ValueError(
                f'Imagem sem bytes embutidos: {source}. Verifique formato do dataset.')
        # Só valida os dados; não regrava nem recomprime a imagem.
        try:
            with Image.open(io.BytesIO(raw)) as image:
                image.verify()
        except Exception as e:
            print(f'  Ignorada (corrompida): {source.name}: {e}', flush=True)
            continue
        target = DESTINO / generator / official_split / FOLDERS[label]
        target.mkdir(parents=True, exist_ok=True)
        filename = f'{counts[label]:04d}_{source.name}'
        (target / filename).write_bytes(raw)
        counts[label] += 1
        if counts[label] % 10 == 0:
            print(
                f'  {FOLDERS[label]}: {counts[label]}/{quantidade}', flush=True)
        if all(counts[k] >= quantidade for k in FOLDERS):
            break
    if not all(counts[k] >= quantidade for k in FOLDERS):
        raise RuntimeError(f'Não foram encontradas imagens suficientes em {config}: {dict(counts)}. '
                           'Verifique o acesso e a distribuição do dataset.')
    print(f'Concluído {config}: {dict(counts)}', flush=True)


if __name__ == '__main__':
    for i, args in enumerate(PLAN):
        baixar(*args, seed=42 + i)
    print('\nAmostra piloto baixada. Próximo comando:')
    print(r'python scripts/prepare_data.py --config configs/pilot.yaml')
