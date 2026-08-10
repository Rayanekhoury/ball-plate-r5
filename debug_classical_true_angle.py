"""
Runs your CLASSICAL (Bessel/Kalman, non-RL) controller through the exact
same rate-limited/delayed environment as the RL policy, and plots the same
3 panels (position, raw command, true rate-limited angle).

No training involved - this is pure math, gives an instant answer. If this
ALSO oscillates and never settles, the problem is physical (250 deg/s +
delay is genuinely not enough authority for this system) - not something
RL training could ever fix either. If this settles fine, the problem is
specific to RL training, not the physics.

Run: python debug_classical_true_angle.py --seed 0
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt

from ball_plate_env_robust import BallPlateEnvRobust
from classical_controller import ClassicalControllerPolicy

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gains", default="gains.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    env = BallPlateEnvRobust()
    policy = ClassicalControllerPolicy(args.gains)
    output_path = args.output or f"debug_classical_true_angle_seed{args.seed}.png"

    obs, info = env.reset(seed=args.seed)
    policy.reset()

    t_list, x_list, y_list = [], [], []
    cmd_ax, cmd_ay, true_ax, true_ay = [], [], [], []
    t = 0.0
    fell_off = False

    while True:
        action, _ = policy.predict(obs, dt=env.dt)
        obs, reward, terminated, truncated, info = env.step(action)
        t_list.append(t)
        x_list.append(obs[0])
        y_list.append(obs[2])
        cmd_ax.append(action[0])
        cmd_ay.append(action[1])
        true_ax.append(env.true_alpha_x)
        true_ay.append(env.true_alpha_y)
        t += env.dt
        if terminated or truncated:
            fell_off = terminated
            break

    t_arr = np.array(t_list)
    x_cm = np.array(x_list) * 100
    y_cm = np.array(y_list) * 100

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(t_arr, x_cm, label="x (cm)")
    axes[0].plot(t_arr, y_cm, label="y (cm)")
    axes[0].axhline(0, color="gray", linewidth=0.8)
    axes[0].set_ylabel("position (cm)")
    axes[0].set_title("Classical (Bessel/Kalman) controller — position" + (" (FELL OFF)" if fell_off else ""))
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_arr, cmd_ax, label="alpha_x (rad)", alpha=0.8)
    axes[1].plot(t_arr, cmd_ay, label="alpha_y (rad)", alpha=0.8)
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].set_ylabel("RAW command (rad)")
    axes[1].set_title("Raw commanded angle (before rate limiting)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_arr, true_ax, label="true alpha_x (rad)")
    axes[2].plot(t_arr, true_ay, label="true alpha_y (rad)")
    axes[2].axhline(0, color="gray", linewidth=0.8)
    axes[2].set_ylabel("TRUE plate angle (rad)")
    axes[2].set_xlabel("time (s)")
    axes[2].set_title("Actual plate angle (after rate limiting)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved {output_path}")
    print(f"Fell off: {fell_off}, episode length: {len(t_arr)} steps")
