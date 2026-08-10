"""
A harder, more realistic version of BallPlateEnv, meant to close some of the
sim-to-real gap before you ever put a policy on the actual hardware.

What's different from the plain BallPlateEnv, and why each one matters:

1. Random initial velocity (not just position) - on the real system, the
   camera won't always lock onto a perfectly still ball; training only from
   rest teaches the policy an unrealistically easy version of the problem.

2. FILTERED position/velocity ESTIMATES, not raw noisy readings. On the real
   system, only POSITION is ever measured (via the camera) - velocity is
   never measured directly, it's ESTIMATED by a Kalman filter that combines
   noisy position readings over time (exactly like classical_controller.py's
   AxisController). An earlier version of this file added independent noise
   directly onto the true velocity every step, as if velocity were measured
   raw - that's not realistic, and it caused a real problem: raw noisy
   velocity genuinely looks like real motion from one step to the next, so
   ANY controller reacting to it directly gets tricked into constantly
   "correcting" for noise that isn't real - producing exactly the sustained
   near-center oscillation this was rewritten to fix. Now the environment
   runs the SAME Kalman filter design used by your classical controller
   (same Lk1/Lk2 gains from gains.json) internally, and the RL policy only
   ever sees the filtered ESTIMATE - consistent with how it would actually
   be deployed on the Pi, and with much better noise rejection than a raw
   single-sample reading.

3. Action delay - your measured camera pipeline latency (ISP + your
   processing + serial send) means a commanded angle doesn't affect the
   ball instantly. Training with zero delay teaches a policy that may react
   too aggressively once real delay is added back in.

4. Randomized mu per episode - mu depends on how well "solid uniform
   sphere" describes your actual ball and how well "rolling without
   slipping" holds in practice. The internal Kalman filter (item 2) uses the
   NOMINAL design mu (not the randomized true value) for its prediction step -
   exactly like reality, where your filter doesn't secretly know the true mu
   either. This creates a small, realistic estimation mismatch instead of an
   information leak.

Once you measure your ACTUAL latency (measure_latency.py) and noise levels
on the real system, come back and replace the placeholder numbers below
with your measured ones for an even more faithful match.
"""

from collections import deque

import numpy as np

from ball_plate_env import BallPlateEnv


class BallPlateEnvRobust(BallPlateEnv):
    def __init__(
        self,
        dt=0.02,
        max_steps=500,
        plate_half_size=0.10,
        ball_inertia_ratio=2 / 5,
        vel_range=0.01,           # m/s, random initial velocity range - REDUCED from 0.03. The Kalman
                                    # filter (below) always starts believing velocity is exactly 0
                                    # regardless of the true random start, taking ~15-20 steps to
                                    # converge - a bigger vel_range makes that startup mismatch worse.
                                    # A smaller range keeps this manageable; also just more realistic
                                    # (a real trial usually starts with the ball roughly at rest).
        pos_noise_std=0.001,      # m, ~1mm position measurement noise - reduced from 2mm, matching
                                    # confidence in the Pi Cam 3 + CV pipeline being solid.
        Lk1=5.4772,               # Kalman gains - MATCH gains.json (from compute_gains.py). Velocity is no
        Lk2=10.0,                 # longer directly noised - it's estimated by this filter from noisy position,
                                    # exactly like your real Kalman-based controller.
        mu_randomization_frac=0.0,   # FIXED at 7.007 for now - no randomization (was +-15%)
        action_delay_steps=3,     # fixed at ~60ms (safe end of the earlier latency estimate, not optimistic end)
        max_angle_rate_range_deg=(250, 250),  # your real motor: 333 deg/s rated, 250 deg/s safe working value
        friction_coeff_range=(0.0, 0.3),  # 1/s, PLACEHOLDER - rolling resistance/bearing friction was
                                            # previously completely absent (ball kept any velocity forever
                                            # unless actively corrected). This is a rough guess at realistic
                                            # light damping - measure the real value later by rolling the
                                            # ball on the flat plate and timing how fast it naturally slows.
        action_rate_penalty=0.001,         # RE-ENABLED - debug plot showed clear bang-bang switching
                                            # (full +max/-max, never in between). This targets exactly
                                            # that. Value already verified safe (0.05 broke training earlier).
        settle_radius=0.05,                # widened from 0.02 - a much easier/wider target to find
        settle_vel_scale=0.15,
        near_center_angle_penalty=0.0,      # DISABLED again for this retry - isolating the Kalman filter
                                            # fix as the ONLY change from the last known-working baseline.
                                            # Re-enable (try 0.3) only AFTER confirming this alone works.
    ):
        super().__init__(dt=dt, max_steps=max_steps, plate_half_size=plate_half_size,
                          ball_inertia_ratio=ball_inertia_ratio)
        self.base_mu = self.mu  # the "true" reference value, before per-episode randomization - ALSO
                                  # used as the Kalman filter's nominal/design mu (see class docstring point 4)
        self.vel_range = vel_range
        self.pos_noise_std = pos_noise_std
        self.Lk1 = Lk1
        self.Lk2 = Lk2
        self.mu_randomization_frac = mu_randomization_frac
        self.action_delay_steps = action_delay_steps
        self.max_angle_rate_range = (np.deg2rad(max_angle_rate_range_deg[0]), np.deg2rad(max_angle_rate_range_deg[1]))
        self.friction_coeff_range = friction_coeff_range
        self.action_rate_penalty = action_rate_penalty
        self.settle_radius = settle_radius
        self.settle_vel_scale = settle_vel_scale
        self.near_center_angle_penalty = near_center_angle_penalty
        self._action_queue = deque()
        self.true_alpha_x = 0.0  # the plate's ACTUAL current angle - separate from the commanded one,
        self.true_alpha_y = 0.0  # since a rate-limited servo can't reach the target instantly
        self._prev_action = np.zeros(2)
        # Kalman filter state (per axis) - the policy only ever sees these estimates, never the true state.
        self.x_hat, self.xdot_hat = 0.0, 0.0
        self.y_hat, self.ydot_hat = 0.0, 0.0

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)

        # Random initial velocity, on top of the random position super() already set.
        vx0 = self.np_random.uniform(-self.vel_range, self.vel_range)
        vy0 = self.np_random.uniform(-self.vel_range, self.vel_range)
        self.state[1] = vx0
        self.state[3] = vy0

        # Randomize mu for this episode (uncertain ball/friction properties)
        scale = 1.0 + self.np_random.uniform(-self.mu_randomization_frac, self.mu_randomization_frac)
        self.mu = self.base_mu * scale

        # Reset the action delay buffer
        self._action_queue = deque()

        # Randomize this episode's actuator speed limit and friction, and
        # reset the plate's actual angle to 0.
        self.max_angle_rate = self.np_random.uniform(*self.max_angle_rate_range)
        self.friction_coeff = self.np_random.uniform(*self.friction_coeff_range)
        self.true_alpha_x = 0.0
        self.true_alpha_y = 0.0
        self._prev_action = np.zeros(2)

        # Initialize the filter to the ball's true starting position (an initial
        # fix, like AxisController.reset(x_measured=...)), zero velocity guess.
        self.x_hat, self.y_hat = float(self.state[0]), float(self.state[2])
        self.xdot_hat, self.ydot_hat = 0.0, 0.0

        return self._filtered_obs(), info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        alpha_x, alpha_y = np.clip(action, -self.alpha_limit, self.alpha_limit)

        # Apply the ACTION DELAY: what actually reaches the plate this step is
        # an action commanded action_delay_steps ago, not the current one.
        self._action_queue.append((alpha_x, alpha_y))
        if len(self._action_queue) > self.action_delay_steps:
            target_alpha_x, target_alpha_y = self._action_queue.popleft()
        else:
            target_alpha_x, target_alpha_y = 0.0, 0.0  # delay buffer still filling at episode start

        # Apply RATE LIMITING: the servo can't jump straight to the target
        # angle, it slews toward it at a bounded angular speed. This is
        # separate from the delay above (delay = late start, rate limit =
        # slow to actually get there once it starts moving).
        max_delta = self.max_angle_rate * self.dt
        self.true_alpha_x += np.clip(target_alpha_x - self.true_alpha_x, -max_delta, max_delta)
        self.true_alpha_y += np.clip(target_alpha_y - self.true_alpha_y, -max_delta, max_delta)
        applied_alpha_x, applied_alpha_y = self.true_alpha_x, self.true_alpha_y

        x, x_dot, y, y_dot = self.state

        x_ddot = -self.mu * np.sin(applied_alpha_y) * np.cos(applied_alpha_x) - self.friction_coeff * x_dot
        y_ddot = self.mu * np.sin(applied_alpha_x) * np.cos(applied_alpha_y) - self.friction_coeff * y_dot

        x_dot = x_dot + x_ddot * self.dt
        y_dot = y_dot + y_ddot * self.dt
        x = x + x_dot * self.dt
        y = y + y_dot * self.dt

        self.state = np.array([x, x_dot, y, y_dot], dtype=np.float32)
        self.steps += 1

        fell_off = abs(x) > self.plate_half_size or abs(y) > self.plate_half_size

        # Reward and termination use the TRUE state (physically what happens
        # doesn't care about sensor noise) - only the returned OBSERVATION is noisy.
        action_change = action - self._prev_action
        rate_penalty = self.action_rate_penalty * float(np.sum(action_change ** 2))
        self._prev_action = action.copy()

        # "Settled-ness" combines position error AND velocity into one distance-like
        # measure, using settle_vel_scale to convert velocity into an equivalent
        # position offset (e.g. "where will it be in 150ms"). This avoids
        # penalizing large angles when the ball is near center but still moving
        # fast (which genuinely needs active correction) - only a ball that is
        # BOTH close AND slow counts as settled.
        settled_metric = (
            x ** 2 + y ** 2
            + (self.settle_vel_scale * x_dot) ** 2
            + (self.settle_vel_scale * y_dot) ** 2
        )
        settled_weight = np.exp(-settled_metric / (2 * self.settle_radius ** 2))  # ~1 when settled, ~0 otherwise
        near_center_penalty = self.near_center_angle_penalty * settled_weight * (alpha_x ** 2 + alpha_y ** 2)

        reward = -(x ** 2 + y ** 2) - 0.01 * (alpha_x ** 2 + alpha_y ** 2) - rate_penalty - near_center_penalty
        if fell_off:
            reward -= 10.0

        terminated = bool(fell_off)
        truncated = bool(self.steps >= self.max_steps)

        return self._filtered_obs(applied_alpha_x, applied_alpha_y), float(reward), terminated, truncated, {}

    def _filtered_obs(self, applied_alpha_x=0.0, applied_alpha_y=0.0):
        """Kalman predictor-corrector, per axis - SAME math as AxisController
        in classical_controller.py. Only a noisy POSITION measurement is
        'sensed' here; velocity is estimated from it, exactly like reality.
        Uses self.base_mu (the nominal/design value) for the prediction step,
        NOT the per-episode randomized self.mu - the filter doesn't secretly
        know the true mu any more than your real Kalman filter would.
        """
        x, _, y, _ = self.state
        measured_x = x + self.np_random.normal(0, self.pos_noise_std)
        measured_y = y + self.np_random.normal(0, self.pos_noise_std)

        innov_x = measured_x - self.x_hat
        innov_y = measured_y - self.y_hat

        # x-axis: alpha_y drives x (b = -base_mu), y-axis: alpha_x drives y (b = +base_mu)
        x_hat_new = self.x_hat + self.dt * self.xdot_hat + self.dt * self.Lk1 * innov_x
        xdot_hat_new = self.xdot_hat + self.dt * (-self.base_mu) * applied_alpha_y + self.dt * self.Lk2 * innov_x
        y_hat_new = self.y_hat + self.dt * self.ydot_hat + self.dt * self.Lk1 * innov_y
        ydot_hat_new = self.ydot_hat + self.dt * self.base_mu * applied_alpha_x + self.dt * self.Lk2 * innov_y

        self.x_hat, self.xdot_hat = x_hat_new, xdot_hat_new
        self.y_hat, self.ydot_hat = y_hat_new, ydot_hat_new

        obs = np.array([self.x_hat, self.xdot_hat, self.y_hat, self.ydot_hat], dtype=np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)
