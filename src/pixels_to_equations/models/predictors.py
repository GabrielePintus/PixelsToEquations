from torch import nn


class MLPPredictor(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        hidden_dims: list[int],
        residual: bool = True,
        output_std: float = 0.001,
        history_size: int = 1,
    ):
        super().__init__()
        if history_size < 1:
            raise ValueError("history_size must be positive")
        self.history_size = history_size
        self.latent_dim = latent_dim
        self.residual = residual
        layers = []
        inputs = latent_dim * history_size
        for width in hidden_dims:
            layers.extend([nn.Linear(inputs, width), nn.GELU()])
            inputs = width
        output = nn.Linear(inputs, latent_dim)
        nn.init.normal_(output.weight, std=output_std)
        nn.init.zeros_(output.bias)
        self.network = nn.Sequential(*layers, output)

    def forward(self, x):
        delta = self.network(x)
        return x[..., -self.latent_dim :] + delta if self.residual else delta
