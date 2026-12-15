from dataclasses import dataclass
from functools import cached_property

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class DotRenderer:
    width: int
    height: int
    supersampling: int
    dot_radius: float
    margin: float
    cell_spacing: float
    jitter: float
    background: list[int]
    prey_color: list[int]
    predator_color: list[int]

    @cached_property
    def grid(self):
        if self.cell_spacing < 2 * (self.dot_radius + self.jitter):
            raise ValueError("Dot spacing allows overlap")
        edge = self.margin + self.dot_radius + self.jitter
        axes = [
            np.arange(edge, n - edge + 1e-9, self.cell_spacing) for n in (self.width, self.height)
        ]
        return np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)

    def render(self, state, rng):
        prey, predators = np.rint(state).astype(int)
        count = prey + predators
        if count > len(self.grid):
            raise ValueError(f"{count} dots exceed grid capacity")
        points = self.grid[rng.permutation(len(self.grid))[:count]]
        points += rng.uniform(-self.jitter, self.jitter, points.shape)
        scale = self.supersampling
        radius = self.dot_radius * scale
        image = Image.new("RGB", (self.width * scale, self.height * scale), tuple(self.background))
        draw = ImageDraw.Draw(image)
        colors = tuple(self.prey_color), tuple(self.predator_color)
        for i, (x, y) in enumerate((points * scale).tolist()):
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius), fill=colors[int(i >= prey)]
            )
        return image.resize((self.width, self.height), Image.Resampling.LANCZOS)
