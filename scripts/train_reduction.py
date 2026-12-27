"""Run one predictive autoencoder with fit, or the four combinations with compare."""

import gc
import secrets
import subprocess
import sys
from itertools import product
from pathlib import Path

from lightning.pytorch.cli import LightningCLI
from train import RunConfig

from pixels_to_equations.data.latent_pairs import LatentPairs
from pixels_to_equations.models.reduction import PredictiveAutoencoder


class ReductionCLI(LightningCLI):
    def before_instantiate_classes(self):
        config = self.config[self.subcommand]
        model, trainer, data = config.model, config.trainer, config.data
        run_id = secrets.token_hex(5)
        if config.get("ckpt_path"):
            run_id = Path(config.ckpt_path).parents[1].name
        if getattr(trainer.logger, "class_path", "").endswith("WandbLogger"):
            params = trainer.logger.init_args
            enc, pred = f"enc-{model.encoder}", f"pred-{model.predictor}"
            source = Path(data.cache).resolve().parent.parent.name
            params.name = params.name or (
                f"reduce-{source}-{enc}-{pred}-q{model.latent_dim}"
                f"-h{data.horizon}-skip{data.frame_skip}-seed{config.seed_everything}"
            )
            params.tags = list(dict.fromkeys([*(params.tags or []), enc, pred, source]))
            params.id = params.id or run_id
            run_id = params.id
        root = Path(trainer.default_root_dir) / run_id
        for callback in trainer.callbacks or []:
            if callback.class_path.endswith("ModelCheckpoint"):
                callback.init_args.dirpath = str(root / "checkpoints")
        print(f"Reduction outputs in {root}", flush=True)


def compare(args):
    # Separate processes give each variant its own Lightning and W&B lifecycle.
    for encoder, predictor in product(("linear", "mlp"), repeat=2):
        print(f"Training encoder={encoder} predictor={predictor}", flush=True)
        subprocess.run(
            [
                sys.executable,
                __file__,
                "fit",
                *args,
                "--model.encoder",
                encoder,
                "--model.predictor",
                predictor,
            ],
            check=True,
        )


def run_cli(args=None):
    ReductionCLI(
        PredictiveAutoencoder,
        LatentPairs,
        args=args,
        auto_configure_optimizers=False,
        save_config_callback=RunConfig,
        save_config_kwargs={"save_to_log_dir": False},
    )


def run_experiment(command):
    """Keep Python imports warm while closing each independent W&B run."""
    import wandb

    try:
        run_cli(command)
    except BaseException:
        wandb.finish(exit_code=1)
        raise
    wandb.finish()
    gc.collect()


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare(sys.argv[2:])
    else:
        run_cli()
