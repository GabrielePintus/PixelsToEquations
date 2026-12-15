from dataclasses import dataclass

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class BallRenderer:
    width: int
    height: int
    supersampling: int
    radius: float
    background: list[int]
    color: list[int]

    def __post_init__(self):
        if min(self.width, self.height, self.supersampling) < 1 or self.radius <= 0:
            raise ValueError("Invalid ball renderer dimensions")

    def render(self, state, rng):
        # Only position is visible. A single image contains no velocity cue.
        scale = self.supersampling
        size = self.width * scale, self.height * scale
        x, y = state[0] * size[0], (1 - state[1]) * size[1]
        radius = self.radius * scale
        image = Image.new("RGB", size, tuple(self.background))
        ImageDraw.Draw(image).ellipse(
            (x - radius, y - radius, x + radius, y + radius), fill=tuple(self.color)
        )
        return image.resize((self.width, self.height), Image.Resampling.LANCZOS)
