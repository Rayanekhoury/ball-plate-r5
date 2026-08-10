"""
Load the trained network and watch it balance the (simulated) ball.
Plots the ball's x,y position over time so you can see it settle to center.

Run this AFTER train.py has finished (or after a checkpoint has been saved):
    python evaluate.py
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from ball_plate_env import BallPlateEnv
from animate_utils import animate_episode

MODEL_PATH = "ppo_ball_plate"  # change to e.g. "checkpoints/ppo_ball_plate_100000_steps" to check progress mid-training


def run_episode(model, env, deterministic=True, seed=None):
    obs, info = env.reset(seed=seed)  # seed=None -> a different random start every run
    history = {"t": [], "x": [], "y": [], "alpha_x": [], "alpha_y": []}
    t = 0.0
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        x, x_dot, y, y_dot = obs
        history["t"].append(t)
        history["x"].append(x)
        history["y"].append(y)
        history["alpha_x"].append(action[0])
        history["alpha_y"].append(action[1])
        t += env.dt
        if terminated or truncated:
            break
    return history, terminated  # terminated=True means it fell off the plate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--animate", action="store_true", help="show an animated view instead of static plots")
    parser.add_argument("--save-gif", default=None, help="path to save the animation as a .gif")
    parser.add_argument("--seed", type=int, default=None, help="fix the random start position (omit for a different one each run)")
    args = parser.parse_args()

    env = BallPlateEnv()
    model = PPO.load(MODEL_PATH)

    history, fell_off = run_episode(model, env, seed=args.seed)
    print(f"Episode length: {len(history['t'])} steps ({history['t'][-1]:.1f} s)")
    print("Ball fell off the plate!" if fell_off else "Ball stayed on the plate for the whole episode.")

    if args.animate or args.save_gif:
        animate_episode(
            history,
            plate_half_size=env.plate_half_size,
            alpha_limit=env.alpha_limit,
            title="Trained policy (simulation)",
            save_path=args.save_gif,
        )
        raise SystemExit  # skip the static plots below when animating

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # Left: position vs time
    axes[0].plot(history["t"], np.array(history["x"]) * 100, label="x (cm)")
    axes[0].plot(history["t"], np.array(history["y"]) * 100, label="y (cm)")
    axes[0].axhline(0, color="gray", linewidth=0.8)
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel("position (cm)")
    axes[0].set_title("Ball position vs time")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right: top-down path on the plate
    half = env.plate_half_size * 100
    axes[1].plot(np.array(history["x"]) * 100, np.array(history["y"]) * 100, color="tab:blue")
    axes[1].scatter([history["x"][0] * 100], [history["y"][0] * 100], color="green", label="start", zorder=5)
    axes[1].scatter([history["x"][-1] * 100], [history["y"][-1] * 100], color="red", label="end", zorder=5)
    axes[1].add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, fill=False, edgecolor="black"))
    axes[1].set_xlim(-half * 1.2, half * 1.2)
    axes[1].set_ylim(-half * 1.2, half * 1.2)
    axes[1].set_aspect("equal")
    axes[1].set_title("Ball path on the plate (top-down)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("evaluation_result.png", dpi=150)
    print("Saved plot to evaluation_result.png")
    plt.show()
