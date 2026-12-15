from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProjectileMotion:
    """Ideal ball motion in normalized image coordinates, with time in seconds."""

    gravity: float
    x: list[float]
    y: list[float]
    vx: list[float]
    vy: list[float]
    margin: float

    def __post_init__(self):
        if not 0 <= self.margin < 0.5 or not np.isfinite(self.gravity) or self.gravity <= 0:
            raise ValueError("Expected positive gravity and a margin in [0, 0.5)")
        for bounds in (self.x, self.y, self.vx, self.vy):
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
                raise ValueError("Initial state ranges must be finite [min, max] pairs")

    def simulate(self, seed, family, steps, fps):
        rng = np.random.default_rng([seed, family])
        time = np.arange(steps) / fps
        low, high = np.array([self.x, self.y, self.vx, self.vy]).T
        # Reject entire flights, without modifying the dynamics at the image boundary.
        for _ in range(1000):
            x0, y0, vx, vy = rng.uniform(low, high)
            x = x0 + vx * time
            y = y0 + vy * time - 0.5 * self.gravity * time**2
            peak = np.clip(vy / self.gravity, 0, time[-1])
            top = y0 + vy * peak - 0.5 * self.gravity * peak**2
            if (
                min(x[0], x[-1], y[0], y[-1]) >= self.margin
                and max(x[0], x[-1], top) <= 1 - self.margin
            ):
                return np.column_stack((x, y, np.full_like(time, vx), vy - self.gravity * time))
        raise ValueError("No visible flight sampled. Check duration, gravity and initial ranges.")
