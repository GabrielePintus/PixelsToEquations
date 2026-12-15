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
