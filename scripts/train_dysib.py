"""Train one DySIB comparison with the official network and objective."""

import json
import secrets
from pathlib import Path

import numpy as np
from lightning.pytorch.cli import LightningCLI
from safetensors.numpy import load_file
from train import RunConfig

from pixels_to_equations.data.dysib import DySIBData
from pixels_to_equations.models.dysib import DySIB


class BenchmarkCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.add_argument("--standardize", type=bool, default=False)

    def before_instantiate_classes(self):
        cfg = self.config[self.subcommand]
        data, model, trainer = cfg.data, cfg.model, cfg.trainer
        cache = Path(data.cache)
        meta = json.loads((cache / "metadata.json").read_text())
        system = meta["dataset"]["config"].get("environment", "lotka_volterra")
        model.input_dim = meta["size"] ** 2 * (3 if meta["mode"] == "RGB" else 1)
        model.context_frames = data.context_frames
        if cfg.standardize:
            # One scalar for the entire training split, no positions or labels.
            pixels = load_file(cache / "train.safetensors")["pixels"]
            model.pixel_mean = float(pixels.mean() / 255)
            model.pixel_std = float(pixels.std(dtype=np.float32) / 255)
        data.seed = cfg.seed_everything
        pairing = "disjoint" if data.disjoint else "shift1"
        name = (
            f"dysib-{system}-{meta['mode']}{meta['size']}-{pairing}-skip{data.frame_skip}"
            f"-ctx{data.context_frames}-q{model.latent_dim}-seed{cfg.seed_everything}"
        )
        if cfg.standardize:
            name += "-standardized"
        run_id = secrets.token_hex(5)
        if cfg.get("ckpt_path"):
            run_id = Path(cfg.ckpt_path).parents[1].name
        if getattr(trainer.logger, "class_path", "").endswith("WandbLogger"):
            params = trainer.logger.init_args
            params.name = params.name or name
            params.group = params.group or system
            params.id = params.id or run_id
            run_id = params.id
        root = Path(trainer.default_root_dir) / name / run_id
        for callback in trainer.callbacks or []:
            if callback.class_path.endswith("ModelCheckpoint"):
                callback.init_args.dirpath = str(root / "checkpoints")
        print(f"DySIB outputs in {root}", flush=True)


def train(args=None):
    return BenchmarkCLI(
        DySIB,
        DySIBData,
        args=args,
        auto_configure_optimizers=False,
        save_config_callback=RunConfig,
        save_config_kwargs={"save_to_log_dir": False},
    )


if __name__ == "__main__":
    train()
