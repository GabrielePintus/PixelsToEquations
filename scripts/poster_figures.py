"""Generate poster panels from a completed affine experiment."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from pixels_to_equations.discovery.figures import STYLE, render

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=int, nargs="?", default=2192847)
    args = parser.parse_args()
    with plt.rc_context(STYLE):
        render(Path("outputs/evaluation/unified/affine") / str(args.sweep))
