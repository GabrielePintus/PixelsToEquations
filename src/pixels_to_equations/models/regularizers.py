import torch
from torch import nn


class FEReg(nn.Module):
    """Quadratic energy and a detached Stein score for the negative entropy gradient."""

    def __init__(self, temperature: float = 1.0, ridge: float = 0.1, min_bandwidth: float = 1e-6):
        super().__init__()
        if min(temperature, ridge, min_bandwidth) <= 0:
            raise ValueError("FEReg parameters must be positive")
        self.temperature = temperature
        self.ridge = ridge
        self.min_bandwidth = min_bandwidth

    def estimate_score(self, x):
        return _stein(x, self.ridge, self.min_bandwidth)

    def forward(self, z):
        with torch.autocast(z.device.type, enabled=False):
            x = z.flatten(0, 1).float()
            score, h = self.estimate_score(x)
            energy = x.square().sum(-1).mean() / 2
            surrogate = energy + self.temperature * (score * x).sum(-1).mean()
            return surrogate, {
                "potential": energy,
                # Exact norm of d(surrogate)/dz before the external loss weight.
                "gradient_norm": (x.detach() + self.temperature * score).norm() / len(x),
                "bandwidth": h,
                "stein_norm": score.norm(dim=-1).mean(),
            }


@torch.no_grad()
def _stein(x, ridge, min_bandwidth):
    """Independent median-bandwidth RBF score solves on [..., samples, dimensions]."""
    x = x - x.mean(-2, keepdim=True)
    distances = torch.cdist(x, x).square()
    distances.diagonal(dim1=-2, dim2=-1).zero_()
    i, j = torch.triu_indices(x.shape[-2], x.shape[-2], offset=1, device=x.device)
    h2 = distances[..., i, j].median(dim=-1).values.clamp_min(min_bandwidth**2)
    scale = h2[..., None, None]
    kernel = torch.exp(-distances / (2 * scale))
    divergence = (kernel.sum(-1, keepdim=True) * x - kernel @ x) / scale
    kernel.diagonal(dim1=-2, dim2=-1).add_(ridge)
    return torch.linalg.solve(kernel, -divergence), h2.sqrt()


class SteinSoftBudget(nn.Module):
    """Per-time Stein scores with a shared soft constraint on centered total variance."""

    def __init__(
        self, entropy_weight: float = 0.008, budget_weight: float = 0.01, ridge: float = 0.1
    ):
        super().__init__()
        if min(entropy_weight, budget_weight) < 0 or ridge <= 0:
            raise ValueError("Weights must be nonnegative and ridge positive")
        self.entropy_weight = entropy_weight
        self.budget_weight = budget_weight
        self.ridge = ridge

    def forward(self, z):
        with torch.autocast(z.device.type, enabled=False):
            x = z.float().transpose(0, 1)
            if x.shape[1] < 2:
                raise ValueError("SteinSoftBudget requires at least two clips")
            score, h = _stein(x, self.ridge, 1e-6)
            trace = x.var(dim=1, correction=0).sum(-1).mean()
            log_ratio = ((trace + 1e-8) / x.shape[-1]).log()
            penalty = self.budget_weight * log_ratio.square()
            entropy = self.entropy_weight * (score * x).mean()
            with torch.no_grad():
                centered = x - x.mean(1, keepdim=True)
                gradient = self.entropy_weight * score / x.numel()
                gradient += (
                    4
                    * self.budget_weight
                    * log_ratio
                    * centered
                    / ((trace + 1e-8) * x.shape[0] * x.shape[1])
                )
            return entropy + penalty, {
                "trace": trace.detach(),
                "budget_penalty": penalty.detach(),
                "weighted_entropy_surrogate": entropy.detach(),
                "gradient_norm": gradient.norm(),
                "bandwidth": h.mean(),
                "stein_norm": score.norm(dim=-1).mean(),
            }
