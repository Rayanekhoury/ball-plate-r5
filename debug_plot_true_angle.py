"""
Like debug_plot.py, but also plots the TRUE (rate-limited) plate angle
alongside the raw commanded angle - shows whether the plate's actual
physical motion settles, even if the raw command looks like bang-bang.

Run: python debug_plot_true_angle.py --model ppo_robust --seed 0
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from ball_plate_env_robust import BallPlateEnvRobust

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    env = BallPlateEnvRobust()
    model = PPO.load(args.model)
    output_path = args.output or f"debug_true_angle_{args.model.replace('/', '_')}_seed{args.seed}.png"

    obs, info = env.reset(seed=args.seed)
    t_list, x_list, y_list = [], [], []
    cmd_ax, cmd_ay, true_ax, true_ay = [], [], [], []
    t = 0.0
    fell_off = False

    while True:
        action, _ = model.predict(obs, deterministic=True)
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
    axes[0].set_title(f"{args.model} — position" + (" (FELL OFF)" if fell_off else ""))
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
    axes[2].set_title("Actual plate angle (after rate limiting - what the ball really feels)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved {output_path}")
    print(f"Fell off: {fell_off}, episode length: {len(t_arr)} steps")
