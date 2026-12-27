"""Read-only diagnostics on all cached train and validation pairs."""

import lightning as L
import torch

from .diagnostics import linear_probe, spectrum_metrics, twonn_dimension


class ReductionDiagnostics(L.Callback):
    def __init__(self, twonn_samples: int = 4096):
        self.twonn_samples = twonn_samples

    @staticmethod
    def probe(data, train, val):
        return linear_probe(
            train.double().numpy(),
            data.labels["train"],
            val.double().numpy(),
            data.labels["val"],
            data.names,
        )

    def on_fit_start(self, trainer, pl_module):
        data = trainer.datamodule
        train, val = data.pairs["train"], data.pairs["val"]
        if train.size(1) != pl_module.hparams.input_dim:
            raise ValueError(f"Expected model.input_dim={train.size(1)} for this cache")
        train, val = train.double(), val.double()
        center = train.mean(0)
        _, basis = torch.linalg.eigh(torch.cov(train.T))
        basis = basis[:, -pl_module.hparams.latent_dim :]
        self.baselines = {}
        for name, a, b in [
            ("raw", train, val),
            ("pca", (train - center) @ basis, (val - center) @ basis),
        ]:
            for key, value in self.probe(data, a, b).items():
                self.baselines[f"{name}_{key}"] = value

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        data = trainer.datamodule

        def encode(split):
            return torch.cat(
                [
                    pl_module(batch.to(pl_module.device)).float().cpu()
                    for batch in data.pairs[split].split(16384)
                ]
            )

        train, val = encode("train"), encode("val")
        metrics = self.probe(data, train, val)
        eigen = torch.linalg.eigvalsh(torch.atleast_2d(torch.cov(val.T))).clamp_min(0)
        metrics.update(spectrum_metrics(eigen))
        metrics["latent/min_variance"] = eigen[0]
        if self.twonn_samples:
            ids = torch.randperm(len(val), generator=torch.Generator().manual_seed(0))[
                : self.twonn_samples
            ]
            dim = twonn_dimension(val[ids].numpy(), data.families["val"][ids.numpy()])
            if dim is not None:
                metrics["latent/twonn_dimension"] = dim
        pl_module.log_dict(metrics | self.baselines)


def affine_rollout(train, increments, initial, horizon):
    """Fit the predictor's increments on training states and iterate without feedback."""
    x = torch.cat((train, torch.ones_like(train[:, :1])), dim=1)
    weights = torch.linalg.lstsq(x.double(), increments.double(), driver="gelsd").solution
    state = initial.double()
    path = []
    for _ in range(horizon):
        state = state + state @ weights[:-1] + weights[-1]
        path.append(state)
    return torch.stack(path, dim=1)


@torch.inference_mode()
def predictor_rollouts(data, pl_module):
    """Return matched autonomous forecasts, observed states and new-frame targets."""
    windows = data.windows["val"]
    train = data.pairs["train"]
    # The same training observations are used for every model and validation pass.
    ids = torch.linspace(0, len(train) - 1, min(16384, len(train))).long()
    states = pl_module(train[ids].to(pl_module.device))
    increments = pl_module.predictor(states)
    batch = torch.stack([windows[i] for i in range(len(windows))])
    q = pl_module(batch.to(pl_module.device))
    forecast = pl_module.rollout(q[:, 0], windows.horizon).double().cpu()
    affine = affine_rollout(states.cpu(), increments.cpu(), q[:, 0].cpu(), windows.horizon)
    observed = q[:, 1:].double().cpu()
    return forecast, affine, observed, batch[:, 1:, -data.frame_dim :]


def predictor_metrics(forecast, affine, observed):
    def r2(pred, target):
        variance = target.var(dim=0, correction=0).clamp_min(1e-12)
        return (1 - (pred - target).square().mean(dim=0) / variance).mean(dim=1)

    metrics = {}
    for label, pred, target in [
        ("predictor", forecast, observed),
        ("affine", affine, observed),
        ("affine_vs_predictor", affine, forecast),
    ]:
        scores = r2(pred, target)
        metrics[f"val/{label}_mean_r2"] = scores.mean()
        metrics[f"val/{label}_endpoint_r2"] = scores[-1]
    return metrics


class PredictorDiagnostics(L.Callback):
    """Compare the learned transition with its affine approximation on validation videos."""

    @torch.inference_mode()
    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        data = trainer.datamodule
        forecast, affine, observed, _ = predictor_rollouts(data, pl_module)
        pl_module.log_dict(predictor_metrics(forecast, affine, observed))
