import torch
from torch import nn


class CNNEncoder(nn.Module):
    def __init__(
        self,
        channels: list[int],
        image_size: int = 112,
        context_frames: int = 1,
        bottleneck_channels: int = 16,
        latent_dim: int = 16,
        groups: int = 8,
        frame_difference: bool = False,
        difference_scale: float = 1.0,
    ):
        super().__init__()
        if frame_difference and context_frames != 2:
            raise ValueError("frame_difference requires exactly two context frames")
        self.frame_difference = frame_difference
        self.difference_scale = difference_scale
        stages = []
        inputs = 9 if frame_difference else 3 * context_frames
        for i, width in enumerate(channels):
            kernel = 5 if i == 0 else 3
            stages.extend(
                [
                    nn.Conv2d(inputs, width, kernel, 2, kernel // 2, bias=False),
                    nn.GroupNorm(groups, width),
                    nn.GELU(),
                ]
            )
            inputs = width
            image_size = (image_size + 1) // 2
        self.network = nn.Sequential(
            *stages,
            nn.Conv2d(inputs, bottleneck_channels, 1),
            nn.Flatten(),
            nn.Linear(bottleneck_channels * image_size**2, latent_dim),
        )

    def forward(self, x):
        if self.frame_difference:
            # Training, diagnostics and extraction all supply normalized RGB on device.
            previous, current = x.split(3, dim=1)
            delta = (current - previous) * self.difference_scale
            x = torch.cat((x, delta), dim=1)
        return self.network(x)


class LateFusionEncoder(nn.Module):
    """Share one frame CNN across time and fuse each complete context into one state."""

    def __init__(
        self,
        channels: list[int],
        fusion_hidden_dims: list[int],
        image_size: int = 112,
        context_frames: int = 2,
        bottleneck_channels: int = 16,
        feature_dim: int = 64,
        latent_dim: int = 16,
        groups: int = 8,
        feature_difference: bool = False,
    ):
        super().__init__()
        if context_frames < 2:
            raise ValueError("Late fusion requires at least two context frames")
        self.context_frames = context_frames
        self.feature_difference = feature_difference
        self.frame_encoder = CNNEncoder(
            channels=channels,
            image_size=image_size,
            bottleneck_channels=bottleneck_channels,
            latent_dim=feature_dim,
            groups=groups,
        )
        layers = []
        width = feature_dim * context_frames
        for hidden in fusion_hidden_dims:
            layers.extend([nn.Linear(width, hidden), nn.GELU()])
            width = hidden
        self.fusion = nn.Sequential(*layers, nn.Linear(width, latent_dim))

    def fuse(self, features):
        if self.feature_difference:
            # Latest appearance followed by newest-to-oldest signed changes.
            changes = features.diff(dim=-2).flip(-2)
            features = torch.cat((features[..., -1:, :], changes), dim=-2)
        return self.fusion(features.flatten(-2))

    def forward(self, x):
        """Encode independent, normalized, channel-stacked windows for probes and export."""
        frames = x.unflatten(1, (self.context_frames, 3))
        features = self.frame_encoder(frames.flatten(0, 1))
        return self.fuse(features.unflatten(0, (len(x), self.context_frames)))

    def encode_clip(self, clips):
        """Encode overlapping uint8 windows with one CNN evaluation per unique frame."""
        windows = clips.unflatten(2, (self.context_frames, 3))
        frames = torch.cat((windows[:, 0], windows[:, 1:, -1]), dim=1)
        features = self.frame_encoder(frames.flatten(0, 1).float() / 255)
        features = features.unflatten(0, frames.shape[:2])
        contexts = features.unfold(1, self.context_frames, 1).transpose(-1, -2)
        return self.fuse(contexts)
