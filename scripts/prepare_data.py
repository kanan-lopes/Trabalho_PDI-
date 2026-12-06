import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdi.config import load_config, parser
from pdi.data import prepare


def main():
    args = parser("Preparar manifesto balanceado").parse_args()
    config = load_config(args)
    rows = prepare(config)
    print(f"{len(rows)} imagens ({rows[0]['dataset']}): {config['data']['manifest']}")


if __name__ == "__main__":
    main()
