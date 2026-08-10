"""
Same idea as sweep_checkpoints.py, adapted to evaluate against the ROBUST
environment (noise, delay, uncertain mu, rate-limited actuator) instead of
the clean one - since that's what this model was actually trained for.

Run: python sweep_robust_checkpoints.py
"""

import argparse
import glob
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from ball_plate_env_robust import BallPlateEnvRobust
from evaluate import run_episode
from batch_evaluate import episode_metrics


def find_all_models(checkpoints_dir, extra_models):
    paths = sorted(glob.glob(os.path.join(checkpoints_dir, "*.zip")))
    for m in extra_models:
        p = m if m.endswith(".zip") else m + ".zip"
        if os.path.exists(p):
            paths.append(p)
    return paths


def evaluate_model(path, env, n_episodes, base_seed):
    model = PPO.load(path)
    metrics = []
    for i in range(n_episodes):
        history, fell_off = run_episode(model, env, seed=base_seed + i)
        metrics.append(episode_metrics(history, fell_off))

    n = len(metrics)
    n_fell = sum(m["fell_off"] for m in metrics)
    return {
        "path": path,
        "total_timesteps": int(model.num_timesteps),
        "success_rate": (n - n_fell) / n,
        "mean_dist_cm": float(np.mean([m["mean_dist_from_center_cm"] for m in metrics])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--extra-models", nargs="*", default=["ppo_robust"])
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--output", default="sweep_robust_results.json")
    args = parser.parse_args()

    model_paths = find_all_models(args.checkpoints_dir, args.extra_models)
    if not model_paths:
        raise RuntimeError(f"No models found in '{args.checkpoints_dir}/' or among {args.extra_models}.")

    print(f"Found {len(model_paths)} model files. Evaluating each on {args.n} episodes "
          f"(under noise/delay/rate-limit)...\n")

    env = BallPlateEnvRobust()
    results = []
    for path in model_paths:
        r = evaluate_model(path, env, args.n, args.base_seed)
        results.append(r)
        print(f"{path:<50} steps={r['total_timesteps']:>8}  "
              f"success={r['success_rate']*100:5.0f}%  mean_dist={r['mean_dist_cm']:.2f}cm")

    results.sort(key=lambda r: r["total_timesteps"])

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.output}")

    steps = [r["total_timesteps"] for r in results]
    success = [r["success_rate"] * 100 for r in results]
    dist = [r["mean_dist_cm"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(steps, success, "o-", color="tab:blue")
    axes[0].set_xlabel("total training timesteps")
    axes[0].set_ylabel("success rate (%)")
    axes[0].set_title("Success rate vs. training progress (under stress)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, dist, "o-", color="tab:orange")
    axes[1].set_xlabel("total training timesteps")
    axes[1].set_ylabel("mean distance from center (cm)")
    axes[1].set_title("Settling quality vs. training progress (under stress)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_progress_robust.png", dpi=150)
    print("Saved training_progress_robust.png")
    plt.show()


if __name__ == "__main__":
    main()
