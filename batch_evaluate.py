"""
Run several episodes of a saved model, save an animated gif for EACH one,
and record numeric performance stats to a .json file so two runs (e.g.
"before" and "after" continued training) can be compared later.

Run:
    python batch_evaluate.py --model ppo_ball_plate --n 5 --tag before
    ... continue training ...
    python batch_evaluate.py --model ppo_ball_plate --n 5 --tag after

This creates:
    before_ep1.gif, before_ep2.gif, ..., results_before.json
    after_ep1.gif,  after_ep2.gif,  ..., results_after.json

Using the SAME --base-seed for both runs (default 0) means episode 1 in
"before" and episode 1 in "after" start from the identical ball position -
a fair, apples-to-apples comparison rather than different random luck.
"""

import argparse
import json

import numpy as np
from stable_baselines3 import PPO

from ball_plate_env import BallPlateEnv
from animate_utils import animate_episode
from evaluate import run_episode


def episode_metrics(history, fell_off):
    x = np.array(history["x"])
    y = np.array(history["y"])
    dist_cm = np.sqrt(x ** 2 + y ** 2) * 100
    return {
        "episode_length_steps": len(history["t"]),
        "episode_length_s": history["t"][-1],
        "fell_off": bool(fell_off),
        "mean_dist_from_center_cm": float(np.mean(dist_cm)),
        "final_dist_from_center_cm": float(dist_cm[-1]),
        "max_dist_from_center_cm": float(np.max(dist_cm)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ppo_ball_plate", help="path to the saved model (no .zip needed)")
    parser.add_argument("--n", type=int, default=5, help="number of episodes to run")
    parser.add_argument("--tag", default="run", help="label used in filenames, e.g. 'before' / 'after'")
    parser.add_argument("--base-seed", type=int, default=0, help="first episode's seed; episode i uses base_seed+i")
    args = parser.parse_args()

    env = BallPlateEnv()
    model = PPO.load(args.model)

    all_metrics = []
    for i in range(args.n):
        seed = args.base_seed + i
        history, fell_off = run_episode(model, env, seed=seed)
        metrics = episode_metrics(history, fell_off)
        metrics["seed"] = seed
        all_metrics.append(metrics)

        gif_path = f"{args.tag}_ep{i + 1}.gif"
        animate_episode(
            history,
            plate_half_size=env.plate_half_size,
            alpha_limit=env.alpha_limit,
            title=f"{args.tag} — episode {i + 1} (seed={seed})",
            save_path=gif_path,
        )

        print(f"episode {i + 1} (seed={seed}): "
              f"{'FELL OFF' if fell_off else 'stayed on'}, "
              f"mean dist={metrics['mean_dist_from_center_cm']:.2f}cm, "
              f"length={metrics['episode_length_s']:.1f}s")

    results_path = f"results_{args.tag}.json"
    with open(results_path, "w") as f:
        json.dump({"tag": args.tag, "model": args.model, "episodes": all_metrics}, f, indent=2)

    n_fell = sum(m["fell_off"] for m in all_metrics)
    mean_dist = np.mean([m["mean_dist_from_center_cm"] for m in all_metrics])
    print(f"\n--- Summary ({args.tag}) ---")
    print(f"{args.n - n_fell}/{args.n} episodes stayed on the plate")
    print(f"average mean-distance-from-center: {mean_dist:.2f} cm")
    print(f"Saved stats to {results_path}")


if __name__ == "__main__":
    main()
