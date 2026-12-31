import sys
import argparse
import json
import numpy as np

from .evaluation import compare


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in {"train", "val", "embed", "predict", "compare", "gallery", "search", "export"}:
        try:
            from .metric.cli import main as metric_main
        except ModuleNotFoundError as exc:
            raise SystemExit(f"{exc}. Install training dependencies with pip install '.[train]'") from exc
        return metric_main(argv)
    if argv and argv[0] == "benchmark":
        argv = argv[1:]
    parser = argparse.ArgumentParser(prog="featflow", description="Compare two visual embedding runs",
        epilog="Other commands (train extra): train, val, embed, predict, compare, gallery, search, export. Use featflow COMMAND --help.")
    parser.add_argument("archive", help="NPZ with reference, candidate and labels")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)
    try:
        with np.load(args.archive, allow_pickle=False) as data:
            result = compare(data["reference"], data["candidate"], data["labels"],
                             batch_size=args.batch_size)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
