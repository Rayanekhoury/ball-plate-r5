"""
Runs one episode and saves a STATIC plot (not a gif) of x, y, alpha_x, alpha_y
over time - this shows oscillation patterns clearly in one readable image,
useful for sharing/debugging since it doesn't require watching an animation.

Run: python debug_plot.py --model ppo_robust --seed 0
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from ball_plate_env_robust import BallPlateEnvRobust
from evaluate import run_episode

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None, help="filename to save to. Defaults to debug_plot_<model>_seed<seed>.png")
    args = parser.parse_args()

    env = BallPlateEnvRobust()
    model = PPO.load(args.model)

    history, fell_off = run_episode(model, env, seed=args.seed)
    output_path = args.output or f"debug_plot_{args.model.replace('/', '_')}_seed{args.seed}.png"
    t = np.array(history["t"])
    x = np.array(history["x"]) * 100
    y = np.array(history["y"]) * 100
    ax_cmd = np.array(history["alpha_x"])
    ay_cmd = np.array(history["alpha_y"])

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(t, x, label="x (cm)")
    axes[0].plot(t, y, label="y (cm)")
    axes[0].axhline(0, color="gray", linewidth=0.8)
    axes[0].set_ylabel("position (cm)")
    axes[0].set_title(f"{args.model} — position over time" + (" (FELL OFF)" if fell_off else ""))
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, ax_cmd, label="alpha_x (rad)")
    axes[1].plot(t, ay_cmd, label="alpha_y (rad)")
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].set_ylabel("commanded angle (rad)")
    axes[1].set_xlabel("time (s)")
    axes[1].set_title("Commanded plate tilt over time")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved {output_path}")
    print(f"Fell off: {fell_off}, episode length: {len(t)} steps")
