import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdi.config import load_config, parser
from pdi.evaluation import evaluate


if __name__ == "__main__":
    cli = parser("Avaliar detectores nos protocolos A, B e C")
    cli.add_argument("--model", choices=("both", "cnn", "vlm"), default="both")
    cli.add_argument("--retry-errors", action="store_true")
    args = cli.parse_args()
    models = ("cnn", "vlm") if args.model == "both" else (args.model,)
    raise SystemExit(bool(evaluate(load_config(args), models, args.retry_errors)))
