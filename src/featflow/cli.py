import argparse
import json
import numpy as np

from .evaluation import compare


def main():
    parser = argparse.ArgumentParser(description="Compare two visual embedding runs")
    parser.add_argument("archive", help="NPZ with reference, candidate and labels")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    try:
        with np.load(args.archive, allow_pickle=False) as data:
            result = compare(data["reference"], data["candidate"], data["labels"],
                             batch_size=args.batch_size)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
