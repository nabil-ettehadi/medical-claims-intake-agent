"""Command-line entry point.

    python -m generator build              # build all documents + split (uses config.toml)
    python -m generator split              # re-split only, using [split] in config.toml
    python -m generator split --n-dev 80 --seed 3   # --n-dev: digital documents only
    python -m generator build --config my_config.toml
"""

import argparse
import sys
from pathlib import Path

from .dataset import build_dataset, load_config
from .split import read_manifest, split_records, split_summary, write_split


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m generator", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "split"])
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--n-dev", type=int, help="override [split] n_dev (digital documents)")
    ap.add_argument("--seed", type=int, help="override [split] seed")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.n_dev is not None:
        cfg["split"]["n_dev"] = args.n_dev
    if args.seed is not None:
        cfg["split"]["seed"] = args.seed

    if args.command == "build":
        build_dataset(cfg)
        return 0

    out = Path(cfg["dataset"]["output_dir"])
    manifest = out / "manifest.csv"
    if not manifest.exists():
        print("No manifest found - run `python -m generator build` first.", file=sys.stderr)
        return 1
    records = read_manifest(manifest)
    split_records(records, cfg)
    write_split(out, records)
    n_dev = sum(r["split"] == "dev" for r in records)
    print(f"Re-split {len(records)} documents: {n_dev} dev / {len(records) - n_dev} eval")
    print(split_summary(records, cfg["split"]["stratify_on"] + ["source", "degradation"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
