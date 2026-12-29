"""Three causal rotation filters, all driven by capture times, not replay speed."""
from dataclasses import dataclass
import math
import numpy as np

NAMES = ('raw', 'ema', 'one_euro', 'kalman')


@dataclass(frozen=True)
class Tuning:
    """One Euro parameters; gate scales both axes of the flight motion threshold."""
    min_cutoff: float = .55
    beta: float = .10
    gate: float = 1.


# v0.2.0 flight preset. Never populate these defaults from a settings file.
DEFAULT_TUNING = Tuning()


class Filters:
    def __init__(self, tuning=DEFAULT_TUNING):
        self.tuning = tuning
        self.last = None

    def step(self, t, x):
        x = np.asarray(x, float)
        if self.last is None or not 0 < t - self.last <= .15:
            self.last = t
            self.raw = self.ema = self.euro = self.position = x.copy()
            self.older = self.history_mean = x.copy()
            self.period = 0.
            self.speed = self.velocity = np.zeros(3)
            self.p, self.c, self.v = 1., 0., 400.
            return np.stack([x] * 4)
        dt = t - self.last
        self.last = t
        self.ema = self.ema + (1 - math.exp(-dt / .065)) * (x - self.ema)

        # At 60 Hz a three-sample mean rejects the observed ~20 Hz ripple.
        # Bypass this stage for fast turns, irregular cadence and missing frames.
        regular = .013 <= dt <= .021 and .013 <= self.period <= .021
        mean = (x + self.raw + self.older) / 3 if regular else x
        a = 2 * math.pi * 1.8 * dt
        self.speed = (self.speed + a * (mean - self.history_mean) / dt) / (1 + a)
        self.older, self.raw, self.history_mean, self.period = self.raw, x.copy(), mean, dt
        speed = abs(self.speed)
        motion = np.minimum(speed / 45., 1.)
        target = mean + motion * (x - mean)
        # Soft speed knee plus a bounded boost for deliberate turns and nods.
        # No positional dead zone: even slow sub-degree turns still converge.
        cutoff = self.tuning.min_cutoff + self.tuning.beta * speed**2 / (speed + 20.) + 5. * motion**2
        b = 2 * math.pi * cutoff * dt
        self.euro = (self.euro + b * target) / (1 + b)

        # Independent constant-velocity Kalman models with shared covariance.
        q, noise = 280.**2, .8**2
        p = self.p + 2 * dt * self.c + dt**2 * self.v + q * dt**4 / 4
        c = self.c + dt * self.v + q * dt**3 / 2
        v = self.v + q * dt**2
        self.position = self.position + self.velocity * dt
        residual = x - self.position
        self.position = self.position + (p / (p + noise)) * residual
        self.velocity = self.velocity + (c / (p + noise)) * residual
        self.p, self.c, self.v = p * noise / (p + noise), c * noise / (p + noise), v - c**2 / (p + noise)
        return np.stack([x, self.ema, self.euro, self.position])
