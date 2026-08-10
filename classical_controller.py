"""
Your Bessel-pole state-feedback + Kalman-observer + integrator controller
(same math as AxisController in ball_tracking_pid.py, and same gains.json
from compute_gains.py), ported to run inside the SAME simulation used for
RL training - so it can be scored with the exact same metrics as the RL
policy, for a genuinely fair comparison.

Unlike the RL policy (a stateless feedforward network - same input always
gives the same output), this controller has MEMORY (Kalman estimates,
integrator) that must be reset at the start of every episode. That's why
this needs its own small evaluation script rather than reusing
batch_evaluate.py directly (which assumes a stateless model it can load
once and reuse across many episodes).
"""

import json

import numpy as np

INTEGRAL_LIMIT = 0.5


class AxisController:
    """Identical logic to AxisController in ball_tracking_pid.py, minus the
    real-hardware bits (no motor linkage conversion, no serial output) -
    this version just outputs a plate tilt angle, for use in simulation."""

    def __init__(self, gains, b, sign, alpha_limit):
        self.k1, self.k2, self.k3 = gains["k1"], gains["k2"], gains["k3"]
        self.Lk1, self.Lk2 = gains["Lk1"], gains["Lk2"]
        self.Nff = 1.0 / b
        self.b = b
        self.sign = sign
        self.alpha_limit = alpha_limit
        self.reset()

    def reset(self, x_measured=0.0):
        self.x_hat = x_measured
        self.xdot_hat = 0.0
        self.xi = 0.0
        self.last_alpha = 0.0

    def step(self, x_mes, x_ref, dt, xref_ddot=0.0):
        innov = x_mes - self.x_hat

        x_hat_new = self.x_hat + dt * self.xdot_hat + dt * self.Lk1 * innov
        xdot_hat_new = self.xdot_hat + dt * self.b * self.last_alpha + dt * self.Lk2 * innov
        self.x_hat, self.xdot_hat = x_hat_new, xdot_hat_new

        self.xi -= dt * (x_mes - x_ref)
        self.xi = float(np.clip(self.xi, -INTEGRAL_LIMIT, INTEGRAL_LIMIT))

        feedback = self.k1 * self.x_hat + self.k2 * self.xdot_hat + self.k3 * self.xi
        alpha = self.sign * (-feedback) + self.Nff * xref_ddot
        alpha = float(np.clip(alpha, -self.alpha_limit, self.alpha_limit))

        self.last_alpha = alpha
        return alpha


class ClassicalControllerPolicy:
    """Wraps the two AxisControllers (x and y) behind a `.predict(obs)`
    interface, matching stable-baselines3's model.predict() signature, so it
    can be dropped into evaluation code written for RL models with minimal
    change. IMPORTANT: call .reset() at the start of every episode - unlike
    an RL policy, this one has memory that must not leak between episodes."""

    def __init__(self, gains_path="gains.json"):
        with open(gains_path) as f:
            self.gains = json.load(f)
        alpha_limit = self.gains.get("alpha_limit", 0.26)
        self.ctrl_x = AxisController(self.gains, b=-self.gains["mu"], sign=+1.0, alpha_limit=alpha_limit)
        self.ctrl_y = AxisController(self.gains, b=+self.gains["mu"], sign=-1.0, alpha_limit=alpha_limit)

    def reset(self):
        self.ctrl_x.reset()
        self.ctrl_y.reset()

    def predict(self, obs, deterministic=True, dt=0.02, x_ref=0.0, y_ref=0.0):
        x, x_dot, y, y_dot = obs
        alpha_y = self.ctrl_x.step(x, x_ref, dt)
        alpha_x = self.ctrl_y.step(y, y_ref, dt)
        action = np.array([alpha_x, alpha_y], dtype=np.float32)
        return action, None  # (action, state) - matches SB3's return signature
