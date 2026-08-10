"""
Ball-and-plate simulation environment, in the standard Gymnasium interface
that stable-baselines3 (and every other RL library) expects.

Physics: exact nonlinear equations from the project's model.
    x'' = -mu * sin(alpha_y) * cos(alpha_x)
    y'' = +mu * sin(alpha_x) * cos(alpha_y)
    mu = (5/7) * 9.81 = 7.007 m/s^2/rad   (mass-independent, homogeneous ball)

Observation (what the network sees):   [x, x_dot, y, y_dot]   (meters, m/s)
Action (what the network outputs):     [alpha_x, alpha_y]     (radians, +-0.26)
Reward:                                -(x^2 + y^2) each step, minus a big
                                        penalty if the ball falls off the plate.
Episode ends when:                     the ball falls off, or after max_steps.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class BallPlateEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dt=0.02, max_steps=500, plate_half_size=0.10, ball_inertia_ratio=2 / 5):
        super().__init__()

        # I/(m*r^2): 2/5 for a solid sphere (babyfoot ball), 2/3 for a hollow
        # shell (ping-pong ball). Mass and radius themselves don't matter -
        # only this ratio does. See compute_gains.py for the same formula.
        self.mu = 9.81 / (1 + ball_inertia_ratio)
        self.dt = dt
        self.max_steps = max_steps
        self.plate_half_size = plate_half_size       # 0.10 m = half of a 20cm plate
        self.alpha_limit = 0.26                       # rad, matches the real controller's saturation

        # Actions: the two plate tilt angles the agent commands
        self.action_space = spaces.Box(
            low=-self.alpha_limit, high=self.alpha_limit, shape=(2,), dtype=np.float32
        )

        # Observations: position (m) and velocity (m/s) on both axes.
        # Bounds are a bit generous so the network never sees a "clipped" edge value.
        obs_high = np.array([0.15, 2.0, 0.15, 2.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)

        self.state = np.zeros(4, dtype=np.float32)
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Random start position anywhere reasonably on the plate, zero velocity.
        # This forces the network to learn to recover from many starting points,
        # not just balance around a position it happened to start near.
        x0 = self.np_random.uniform(-0.08, 0.08)
        y0 = self.np_random.uniform(-0.08, 0.08)
        self.state = np.array([x0, 0.0, y0, 0.0], dtype=np.float32)
        self.steps = 0
        return self.state.copy(), {}

    def step(self, action):
        alpha_x, alpha_y = np.clip(action, -self.alpha_limit, self.alpha_limit)
        x, x_dot, y, y_dot = self.state

        x_ddot = -self.mu * np.sin(alpha_y) * np.cos(alpha_x)
        y_ddot = self.mu * np.sin(alpha_x) * np.cos(alpha_y)

        # Semi-implicit Euler integration (update velocity first, then use the
        # NEW velocity to update position) - more numerically stable than
        # plain Euler for this kind of oscillatory system.
        x_dot = x_dot + x_ddot * self.dt
        y_dot = y_dot + y_ddot * self.dt
        x = x + x_dot * self.dt
        y = y + y_dot * self.dt

        self.state = np.array([x, x_dot, y, y_dot], dtype=np.float32)
        self.steps += 1

        fell_off = abs(x) > self.plate_half_size or abs(y) > self.plate_half_size

        reward = -(x ** 2 + y ** 2) - 0.01 * (alpha_x ** 2 + alpha_y ** 2)
        if fell_off:
            reward -= 10.0

        terminated = bool(fell_off)
        truncated = bool(self.steps >= self.max_steps)

        return self.state.copy(), float(reward), terminated, truncated, {}
