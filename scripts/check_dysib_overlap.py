"""Measure sensitivity to permuting only the unseen frame in a shifted target."""

import argparse
import math
from pathlib import Path

import pandas as pd
import torch
import yaml

from pixels_to_equations.data.dysib import DySIBData
from pixels_to_equations.models.dysib import DySIB


def permute_new_frame(batch, shift):
    """Keep the context and overlapping part of the target exactly as observed."""
    changed = batch.clone()
    changed[:, 1, -1] = batch[:, 1, -1].roll(shift, dims=0)
    return changed


@torch.inference_mode()
def score(run):
    folder = Path(run)
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    if cfg["data"]["disjoint"]:
        raise ValueError("This check is for windows shifted by one sampled frame")
    model = DySIB.load_from_checkpoint(
        folder / "checkpoints/last.ckpt", map_location="cpu", weights_only=True
    ).eval()
    data = DySIBData(**cfg["data"])
    data.setup("fit")
    observations = []
    for i, batch in enumerate(data.val_dataloader()):
        # A cyclic shift within a randomly ordered batch preserves the marginal.
        # Pair the encoder noise across both conditions, including the last frame.
        values = []
        for frames in (batch, permute_new_frame(batch, 1)):
            torch.default_generator.manual_seed(12400 + i)
            _, _, _, mi = model.network(*model.normalize(frames).unbind(1))
            values.append(mi.item() / math.log(2))
        observations.append(values)
    actual, shuffled = torch.tensor(observations).mean(0).tolist()
    return actual, shuffled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    folder = parser.parse_args().report
    scores = pd.read_csv(folder / "runs.csv")
    results = []
    for row in scores.itertuples():
        if (
            row.preprocessing != "Standardized"
            or row.pairing != "Shift 1"
            or row.width not in (2, 4)
        ):
            continue
        actual, shuffled = score(row.run)
        # Re-evaluate both on CPU. The original training job may have used CUDA RNG.
        results.append(
            {
                "system": row.system,
                "width": row.width,
                "context": row.context,
                "seed": row.seed,
                "observed_bits": actual,
                "shuffled_bits": shuffled,
                "drop_bits": actual - shuffled,
            }
        )
    if not results:
        raise ValueError("No matching standardized runs")
    table = pd.DataFrame(results).sort_values(["system", "width", "context", "seed"])
    table.to_csv(folder / "overlap.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
