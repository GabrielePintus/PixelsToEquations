import argparse
from pathlib import Path

import yaml

from pixels_to_equations.data.generation import generate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output")
    for option in ("families", "steps", "replicas", "workers"):
        parser.add_argument("--" + option, type=int)
    args = vars(parser.parse_args())
    cfg = yaml.safe_load(args.pop("config").read_text())
    generate(cfg | {k: v for k, v in args.items() if v is not None})
