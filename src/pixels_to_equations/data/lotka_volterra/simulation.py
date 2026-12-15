from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class LotkaVolterra:
    alpha: float
    beta: float
    gamma: float
    delta: float
    system_size: float
    initial_log_spread: float
    max_step: float
    rtol: float
    atol: float

    def field(self, t, state):
        x, y = state
        interaction = x * y / self.system_size
        return self.alpha * x - self.beta * interaction, self.delta * interaction - self.gamma * y

    def simulate(self, seed, family, steps, fps):
        rng = np.random.default_rng([seed, family])
        equilibrium = self.system_size * np.array([self.gamma / self.delta, self.alpha / self.beta])
        initial = equilibrium * np.exp(
            rng.uniform(-self.initial_log_spread, self.initial_log_spread, 2)
        )
        times = np.arange(steps) / fps
        result = solve_ivp(
            self.field,
            (0, times[-1]),
            initial,
            t_eval=times,
            method="DOP853",
            max_step=self.max_step,
            rtol=self.rtol,
            atol=self.atol,
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result.y.T
