from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="data/vidore")
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    for subset in ["corpus", "queries", "qrels"]:
        ds = load_dataset("vidore/vidore_v3_pharmaceuticals", subset, split=args.split)
        ds.save_to_disk(str(out / subset))
        print(f"saved {subset} -> {out / subset}")


if __name__ == "__main__":
    main()
