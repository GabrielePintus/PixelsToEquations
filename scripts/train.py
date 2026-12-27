import secrets
from pathlib import Path

import torch
import yaml
from lightning.pytorch.cli import LightningCLI, SaveConfigCallback
from lightning.pytorch.loggers import WandbLogger

from pixels_to_equations.data.datamodule import VideoData
from pixels_to_equations.models.jepa import JEPA


class RunConfig(SaveConfigCallback):
    def save_config(self, trainer, pl_module, stage):
        root = Path(trainer.checkpoint_callback.dirpath).parent
        root.mkdir(parents=True, exist_ok=True)
        config = self.parser.dump(self.config, skip_none=False)
        (root / "config.yaml").write_text(config)
        if isinstance(trainer.logger, WandbLogger):
            trainer.logger.log_hyperparams(yaml.safe_load(config))


def configure_run(config):
    """Derive W&B labels from the resolved CLI options, preserving explicit overrides."""
    params = config.trainer.logger.init_args
    model, data = config.model, config.data
    encoder = model.encoder.class_path.split(".")[-1].removesuffix("Encoder").lower()
    regularizer = model.regularizer.class_path.split(".")[-1].lower()
    if model.exploitation_regularizer is not None:
        regularizer += "-" + model.exploitation_regularizer.class_path.split(".")[-1].lower()
    width = f"z{model.predictor.init_args.latent_dim}"
    mode = "direct" if data.rollout_steps == 1 else "autoregressive"
    horizon = "direct" if mode == "direct" else f"ar{data.rollout_steps}"
    if data.frame_skip != 1:
        horizon += f"-skip{data.frame_skip}"
    history = model.predictor.init_args.get("history_size", 1)
    feature_difference = model.encoder.init_args.get("feature_difference", False)
    if not params.name:
        label = encoder
        if history > 1:
            label += f"-history{history}"
        if data.context_frames > 1:
            label += f"-ctx{data.context_frames}"
        if model.encoder.init_args.get("frame_difference", False):
            label += "-diff"
        if feature_difference:
            label += "-featurediff"
        params.name = f"{label}-{width}-{horizon}-{regularizer}-seed{config.seed_everything}"
    tags = [encoder, regularizer, mode, width]
    if history > 1:
        tags.append(f"history{history}")
    if feature_difference:
        tags.append("feature_difference")
    if data.context_frames > 1:
        tags.append(f"context{data.context_frames}")
    params.tags = list(dict.fromkeys([*(params.get("tags") or []), *tags]))


class TrainingCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.add_argument(
            "--init_weights",
            type=str,
            default=None,
            help="Initialize model weights only. A full --ckpt_path resume takes precedence.",
        )

    def after_instantiate_classes(self):
        config = self.config[self.subcommand]
        if config.init_weights and not config.get("ckpt_path"):
            source = torch.load(config.init_weights, map_location="cpu", weights_only=True)
            self.model.load_state_dict(source["state_dict"], strict=True)
            print(
                f"Loaded weights from {config.init_weights} at step {source['global_step']}",
                flush=True,
            )

    def before_instantiate_classes(self):
        trainer = self.config[self.subcommand].trainer
        run_id = secrets.token_hex(5)
        checkpoint = self.config[self.subcommand].get("ckpt_path")
        if checkpoint and Path(checkpoint).parent.name == "checkpoints":
            run_id = Path(checkpoint).parents[1].name
        if getattr(trainer.logger, "class_path", "").endswith("WandbLogger"):
            configure_run(self.config[self.subcommand])
            params = trainer.logger.init_args
            run_id = params.id or run_id
            params.id = run_id
        print(f"JEPA outputs in {Path(trainer.default_root_dir) / run_id}", flush=True)
        for callback in trainer.callbacks or []:
            if callback.class_path.endswith("ModelCheckpoint"):
                callback.init_args.dirpath = str(
                    Path(trainer.default_root_dir) / run_id / "checkpoints"
                )


if __name__ == "__main__":
    TrainingCLI(
        JEPA,
        VideoData,
        auto_configure_optimizers=False,
        save_config_callback=RunConfig,
        save_config_kwargs={"save_to_log_dir": False},
    )
