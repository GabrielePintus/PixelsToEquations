import math
import time

import lightning as L
import torch
from torch import nn

from pixels_to_equations.evaluation.diagnostics import spectrum_metrics


class JEPA(L.LightningModule):
    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        regularizer: nn.Module,
        weight: float = 0.0005,
        lr: float = 5e-4,
        weight_decay: float = 1e-4,
        decay_start_fraction: float = 0.5,
        final_lr: float = 1e-5,
        predictor_lr_ratio_start: float = 0.0,
        predictor_lr_ratio_end: float = 1.0,
        predictor_lr_warmup_fraction: float = 1.0,
        exploitation_regularizer: nn.Module | None = None,
        exploration_fraction: float = 0.4,
        exploitation_lr: float = 1e-4,
        exploitation_final_lr: float = 1e-5,
        exploitation_weight: float = 1.0,
    ):
        super().__init__()
        if any(
            not math.isfinite(r) or r < 0
            for r in (predictor_lr_ratio_start, predictor_lr_ratio_end)
        ):
            raise ValueError("Predictor LR ratios must be finite and nonnegative")
        if not 0 <= decay_start_fraction <= 1 or not 0 <= predictor_lr_warmup_fraction <= 1:
            raise ValueError("Learning rate schedule fractions must be between 0 and 1")
        if exploitation_regularizer is not None:
            if not 0 < exploration_fraction < 1:
                raise ValueError("exploration_fraction must be strictly between 0 and 1")
            if min(lr, final_lr, exploitation_lr, exploitation_final_lr) <= 0:
                raise ValueError("Both phases require positive learning rates")
        self.save_hyperparameters(
            ignore=["encoder", "predictor", "regularizer", "exploitation_regularizer"]
        )
        self.exploitation_regularizer = exploitation_regularizer
        self.encoder = encoder
        self.predictor = predictor
        self.predictor_context = getattr(predictor, "history_size", 1)
        self.regularizer = regularizer

    def forward(self, clips):
        b, t = clips.shape[:2]
        if hasattr(self.encoder, "encode_clip"):
            z = self.encoder.encode_clip(clips)
        else:
            z = self.encoder(clips.flatten(0, 1).float() / 255).reshape(b, t, -1)
        k = self.predictor_context
        if t <= k:
            raise ValueError("A clip must contain predictor history and at least one target")
        history = list(z[:, :k].unbind(1))
        predictions = []
        for _ in range(t - k):
            state = self.predictor(torch.cat(history, dim=-1) if k > 1 else history[0])
            predictions.append(state)
            history = history[1:] + [state]
        return z.float(), torch.stack(predictions, 1).float()

    def training_step(self, batch, batch_idx):
        z, pred = self(batch)
        mse = (pred - z[:, self.predictor_context :]).square().mean()
        exploiting = self.is_exploiting(self.global_step)
        regularizer = self.exploitation_regularizer if exploiting else self.regularizer
        weight = self.hparams.exploitation_weight if exploiting else self.hparams.weight
        reg, stats = regularizer(z)
        loss = mse + weight * reg
        if self.exploitation_regularizer is not None:
            self.log("train/exploitation", float(exploiting))
        self.log_dict(
            {
                "train/loss": loss,
                "train/prediction_mse": mse,
                "train/fereg_surrogate": reg,
                **{f"fereg/{k}": v for k, v in stats.items()},
            }
        )
        return loss

    def on_train_batch_start(self, batch, batch_idx):
        self.started = time.perf_counter()

    def on_before_optimizer_step(self, optimizer):
        if (self.global_step + 1) % self.trainer.log_every_n_steps == 0:
            norms = []
            for group in optimizer.param_groups:
                grads = [p.grad.norm() for p in group["params"] if p.grad is not None]
                norm = torch.stack(grads).norm() if grads else torch.zeros((), device=self.device)
                self.log(f"optimization/{group['name']}_gradient_norm", norm)
                norms.append(norm)
            self.log("optimization/gradient_norm", torch.stack(norms).norm())
            encoder, predictor = optimizer.param_groups
            self.log("optimization/encoder_lr", encoder["lr"])
            self.log("optimization/predictor_lr", predictor["lr"])
            self.log("optimization/predictor_lr_ratio", self.predictor_ratio(self.global_step))

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.global_step % self.trainer.log_every_n_steps == 0:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                self.log("system/gpu_memory_mb", torch.cuda.memory_allocated(self.device) / 1e6)
            self.log("system/clips_per_second", len(batch) / (time.perf_counter() - self.started))

    def on_validation_epoch_start(self):
        self.targets = []
        self.errors = []
        self.persistence = []
        self.displacements = []
        self.cosines = []

    def validation_step(self, batch, batch_idx):
        z, pred = self(batch)
        k = self.predictor_context
        target = z[:, k:]
        previous = z[:, k - 1 : -1]
        self.targets.append(target)
        self.errors.append((pred - target).square().mean(-1))
        self.persistence.append((z[:, k - 1 : k] - target).square().mean(-1))
        self.displacements.append((target - previous).norm(dim=-1))
        self.cosines.append(nn.functional.cosine_similarity(target, previous, dim=-1))

    def on_validation_epoch_end(self):
        if not self.targets:
            return
        x = torch.cat(self.targets).flatten(0, 1)
        error = torch.cat(self.errors)
        variance = x.var(0, correction=0).mean()
        if not torch.isfinite(variance) or variance <= 1e-12 or not torch.isfinite(error).all():
            raise FloatingPointError(
                "Invalid validation NMSE: collapsed latents or nonfinite predictions"
            )
        centered = x - x.mean(0)
        with torch.autocast(x.device.type, enabled=False):
            eigen = torch.linalg.eigvalsh(centered.T @ centered / len(x))
        eigen = eigen.clamp_min(0)
        persistence = torch.cat(self.persistence).mean()
        metrics = {
            "val/mse": error.mean(),
            "val/nmse": error.mean() / variance,
            "val/persistence_nmse": persistence / variance,
            "latent/mean_norm": x.norm(dim=1).mean(),
            "latent/std": variance.sqrt(),
            "latent/mean_vector_norm": x.mean(0).norm(),
            "latent/mean_displacement": torch.cat(self.displacements).mean(),
            "latent/mean_cosine_similarity": torch.cat(self.cosines).mean(),
            **spectrum_metrics(eigen),
        }
        if persistence > 0:
            metrics["val/skill_score"] = 1 - error.mean() / persistence
        metrics.update({f"val/mse_step_{i + 1}": v for i, v in enumerate(error.mean(0))})
        metrics.update({f"latent/eigenvalue_{i}": v for i, v in enumerate(eigen.flip(0))})
        self.log_dict(metrics)

    def exploration_steps(self):
        total = self.trainer.max_steps
        if total < 1:
            raise ValueError("Fractional schedules require a positive trainer.max_steps")
        if self.exploitation_regularizer is None:
            return total
        boundary = round(total * self.hparams.exploration_fraction)
        if min(boundary, total - boundary) < 2:
            raise ValueError("Each cosine phase requires at least two optimizer steps")
        return boundary

    def is_exploiting(self, step: int) -> bool:
        return self.exploitation_regularizer is not None and step >= self.exploration_steps()

    def training_progress(self, step: int) -> float:
        """Map the current phase's first and last optimizer updates to 0 and 1."""
        boundary = self.exploration_steps()
        if self.is_exploiting(step):
            return min(1.0, (step - boundary) / (self.trainer.max_steps - boundary - 1))
        return min(1.0, step / max(1, boundary - 1))

    def predictor_ratio(self, step: int) -> float:
        h = self.hparams
        if self.is_exploiting(step):
            return 1.0
        if h.predictor_lr_warmup_fraction == 0:
            return h.predictor_lr_ratio_end
        progress = min(1.0, self.training_progress(step) / h.predictor_lr_warmup_fraction)
        return (1 - progress) * h.predictor_lr_ratio_start + progress * h.predictor_lr_ratio_end

    def configure_optimizers(self):
        h = self.hparams
        optimizer = torch.optim.AdamW(
            [
                {"params": self.encoder.parameters(), "name": "encoder"},
                {"params": self.predictor.parameters(), "name": "predictor"},
            ],
            lr=h.lr,
            weight_decay=h.weight_decay,
        )

        def factor(step):
            fraction = self.training_progress(step)
            if self.is_exploiting(step):
                start, end = h.exploitation_lr, h.exploitation_final_lr
            else:
                start, end = h.lr, h.final_lr
                if fraction <= h.decay_start_fraction:
                    return 1.0
                fraction = (fraction - h.decay_start_fraction) / (1 - h.decay_start_fraction)
            return (end + (start - end) * (1 + math.cos(math.pi * fraction)) / 2) / h.lr

        def predictor_factor(step):
            return factor(step) * self.predictor_ratio(step)

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, [factor, predictor_factor])
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": schedule, "interval": "step"}}
