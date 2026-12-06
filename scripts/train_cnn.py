import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdi.config import load_config, parser
from pdi.training import train


if __name__ == "__main__":
    args = parser("Treinar ResNet18").parse_args()
    print(f"Checkpoint: {train(load_config(args))}")
