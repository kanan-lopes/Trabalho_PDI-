import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdi.config import load_config, parser
from pdi.report import generate_report


if __name__ == "__main__":
    args = parser("Exportar tabelas, figuras e exemplos").parse_args()
    print(f"Relatório: {generate_report(load_config(args))}")
