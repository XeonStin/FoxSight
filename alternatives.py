"""Lightweight, strictly causal filters for the three head-angle axes.

UI / replay API:
    EXTRA_NAMES           stable English names (tuple of str)
    make_filter(name)     return a fresh independent filter instance
    instance.step(t, x)   feed seconds and a 3-axis sample, return shape (3,)

Rules shared with smoothing.Filters:
    * only the current and past samples are used (no future frames);
    * the first sample is returned unchanged;
    * a gap longer than 0.15 s or a non-increasing timestamp resets the
      filter state to the current sample and returns it unchanged.

These filters are deliberately different from fixed EMA, adaptive
One Euro and constant-velocity Kalman:
    dual_lp     slow/fast first-order low-pass pair blended by motion
    adapt_ab    velocity-adaptive alpha-beta predictor-corrector
    band_innov  band-limited innovation with a slow motion reference
"""
from __future__ import annotations

import math

import numpy as np

EXTRA_NAMES = ('dual_lp', 'adapt_ab', 'band_innov', 'flight_lp')
MAX_GAP_S = 0.15

__all__ = ['EXTRA_NAMES', 'make_filter', 'MAX_GAP_S']


def _restart(last, t):
    return last is None or not (0.0 < t - last <= MAX_GAP_S)


def _vector(x):
    return np.asarray(x, dtype=float).reshape(3)


def _smooth_gate(value, lo, hi):
    """Smoothstep ramp from 0 at lo to 1 at hi, vectorised and clamped."""
    u = np.clip((value - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class _DualLowPass:
    """Adaptive dual low-pass built from two first-order paths.

    A slow 0.45 Hz path fixes the quiet-state smoothness; a fast 9 Hz path
    carries deliberate motion.  The two paths separate while the head moves,
    so a lightly smoothed distance between them opens the blend toward the
    fast path.  No derivative of the raw signal and no velocity model are
    used.  Static ripple is suppressed by the slow path; motion is passed
    with roughly the fast-path group delay.
    """

    SLOW_HZ = 0.45
    FAST_HZ = 9.0
    MOTION_TAU = 0.05
    GATE_LO = 1.1
    GATE_HI = 3.2

    def __init__(self):
        self.last = None
        self.slow = None
        self.fast = None
        self.motion = None

    def step(self, t, x):
        t = float(t)
        x = _vector(x)
        if _restart(self.last, t):
            self.last = t
            self.slow = x.copy()
            self.fast = x.copy()
            self.motion = np.zeros(3)
            return x.copy()
        mix = self._blend(t, x)
        return self.slow + mix * (self.fast - self.slow)

    def _blend(self, t, x):
        dt = t - self.last
        self.last = t
        a_slow = 1.0 - math.exp(-2.0 * math.pi * self.SLOW_HZ * dt)
        a_fast = 1.0 - math.exp(-2.0 * math.pi * self.FAST_HZ * dt)
        self.slow += a_slow * (x - self.slow)
        self.fast += a_fast * (x - self.fast)
        change = np.abs(self.fast - self.slow)
        self.motion += (1.0 - math.exp(-dt / self.MOTION_TAU)) * (change - self.motion)
        return _smooth_gate(self.motion, self.GATE_LO, self.GATE_HI)


class _AdaptiveAlphaBeta:
    """Velocity-adaptive alpha-beta filter.

    A constant-velocity prediction is corrected by the residual.  Smoothed
    residual magnitude or smoothed estimated speed raises alpha from 0.06
    (rest) to 0.60 (motion); beta follows 0.8x critical damping so there is
    little momentum overshoot.  The velocity leak is short at rest (0.06 s)
    to bleed noise and momentum, and long while moving (2 s) to preserve
    velocity feed-forward.  The velocity state is what keeps motion gain
    open once tracking has caught up.
    """

    ALPHA_REST = 0.06
    ALPHA_FAST = 0.60
    RESID_LO = 1.3
    RESID_HI = 3.2
    SPEED_LO = 1.5
    SPEED_HI = 10.0
    RESID_TAU = 0.06
    SPEED_TAU = 0.05
    DAMPING = 0.8
    LEAK_REST = 0.06
    LEAK_FAST = 2.0

    def __init__(self):
        self.last = None
        self.pos = None
        self.vel = None
        self.residual = None
        self.speed = None

    def step(self, t, x):
        t = float(t)
        x = _vector(x)
        if _restart(self.last, t):
            self.last = t
            self.pos = x.copy()
            self.vel = np.zeros(3)
            self.residual = np.zeros(3)
            self.speed = np.zeros(3)
            return x.copy()
        dt = t - self.last
        self.last = t
        pred = self.pos + self.vel * dt
        error = x - pred
        self.residual += (1.0 - math.exp(-dt / self.RESID_TAU)) * (np.abs(error) - self.residual)
        self.speed += (1.0 - math.exp(-dt / self.SPEED_TAU)) * (np.abs(self.vel) - self.speed)
        gate_r = _smooth_gate(self.residual, self.RESID_LO, self.RESID_HI)
        gate_v = _smooth_gate(self.speed, self.SPEED_LO, self.SPEED_HI)
        gate = np.maximum(gate_r, gate_v)
        alpha = self.ALPHA_REST + (self.ALPHA_FAST - self.ALPHA_REST) * gate
        beta = self.DAMPING * (1.0 - np.sqrt(1.0 - alpha)) ** 2
        leak = self.LEAK_REST + (self.LEAK_FAST - self.LEAK_REST) * gate
        self.pos = pred + alpha * error
        self.vel = (self.vel + (beta / dt) * error) * np.exp(-dt / leak)
        return self.pos.copy()


class _BandInnovation:
    """Band-limited innovation filter with a slow motion reference.

    At the regular ~60 FPS cadence the innovation is the mean of the last
    three innovation samples, giving a null at 20 Hz (the observed ripple).
    Irregular cadence bypasses that average.  A slow 0.2 Hz reference tracks
    the pose; the smoothed distance between raw and that reference opens
    the innovation time constant from 0.4 s at rest to 15 ms during motion.
    The innovation is clipped to +/-15 deg only as a single-frame outlier
    guard; no position dead zone or zeroing is applied.
    """

    REF_HZ = 0.2
    MOTION_TAU = 0.08
    MOTION_LO = 1.5
    MOTION_HI = 4.0
    REST_TAU = 0.4
    FAST_TAU = 0.015
    MAX_INNOV = 15.0
    REGULAR_LO = 0.013
    REGULAR_HI = 0.021

    def __init__(self):
        self.last = None
        self.pos = None
        self.ref = None
        self.motion = None
        self.prev_innov = []
        self.prev_dt = None

    def step(self, t, x):
        t = float(t)
        x = _vector(x)
        if _restart(self.last, t):
            self.last = t
            self.pos = x.copy()
            self.ref = x.copy()
            self.motion = np.zeros(3)
            self.prev_innov = []
            self.prev_dt = None
            return x.copy()
        dt = t - self.last
        self.last = t
        innov = x - self.pos
        regular = (
            self.REGULAR_LO <= dt <= self.REGULAR_HI
            and self.prev_dt is not None
            and self.REGULAR_LO <= self.prev_dt <= self.REGULAR_HI
        )
        if regular and len(self.prev_innov) >= 2:
            band = (self.prev_innov[-2] + self.prev_innov[-1] + innov) / 3.0
        else:
            band = innov
        self.prev_innov = (self.prev_innov + [innov.copy()])[-2:]
        a_ref = 1.0 - math.exp(-2.0 * math.pi * self.REF_HZ * dt)
        self.ref += a_ref * (x - self.ref)
        self.motion += (1.0 - math.exp(-dt / self.MOTION_TAU)) * (np.abs(x - self.ref) - self.motion)
        gate = _smooth_gate(self.motion, self.MOTION_LO, self.MOTION_HI)
        tau = self.REST_TAU + (self.FAST_TAU - self.REST_TAU) * gate
        alpha = 1.0 - np.exp(-dt / tau)
        self.pos = self.pos + alpha * np.clip(band, -self.MAX_INNOV, self.MAX_INNOV)
        self.prev_dt = dt
        return self.pos.copy()


class _FlightLowPass:
    """Two cascaded poles, with bandwidth driven by sustained signed motion."""
    def __init__(self):
        self.last = None

    def step(self, t, x):
        x = _vector(x)
        if _restart(self.last, t):
            self.stage = self.output = x.copy()
            self.velocity = np.zeros(3)
        else:
            dt = t - self.last
            # A landmark correction must not turn up its own gain on the
            # same frame. Use the recent signed speed, not position error.
            speed = np.abs(self.velocity)
            speed[:2] = math.hypot(*self.velocity[:2])
            drive = _smooth_gate(speed, 38., 145.)
            gain = 1. - np.exp(-dt * (50. + 60. * drive))
            self.stage = self.stage + gain * (x - self.stage)
            self.output = self.output + gain * (self.stage - self.output)
            rate = np.clip((x - self.previous) / dt, -360., 360.)
            self.velocity += (1. - math.exp(-dt / .055)) * (rate - self.velocity)
        self.previous = x.copy()
        self.last = t
        return self.output.copy()


_FACTORIES = {
    'flight_lp': _FlightLowPass,
    'dual_lp': _DualLowPass,
    'adapt_ab': _AdaptiveAlphaBeta,
    'band_innov': _BandInnovation,
}


def make_filter(name):
    """Return a new independent instance for one of EXTRA_NAMES."""
    try:
        factory = _FACTORIES[name]
    except KeyError as exc:
        raise ValueError(f'unknown filter {name!r}; expected one of {EXTRA_NAMES}') from exc
    return factory()
