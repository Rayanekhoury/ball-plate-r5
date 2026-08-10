"""
Same idea as batch_evaluate.py, but evaluates against the HARDER,
domain-randomized environment (noise, delay, uncertain mu) instead of the
clean idealized one. This is the fair way to check whether train_robust.py
actually helped: comparing your ORIGINAL policy and your ROBUST-trained
policy, BOTH tested under these harder conditions.

Run:
    python batch_evaluate_robust.py --model ppo_ball_plate_slowbest --n 5 --tag slowbest_under_stress
    python batch_evaluate_robust.py --model ppo_ball_plate_robust --n 5 --tag robust_under_stress
    python compare_results.py --a results_slowbest_under_stress.json --b results_robust_under_stress.json
"""

import argparse
import json

import numpy as np
from stable_baselines3 import PPO

from ball_plate_env_robust import BallPlateEnvRobust
from animate_utils import animate_episode
from evaluate import run_episode
from batch_evaluate import episode_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ppo_ball_plate_robust")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--base-seed", type=int, default=0)
    args = parser.parse_args()

    env = BallPlateEnvRobust()  # the HARDER environment - noise, delay, uncertain mu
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
            title=f"{args.tag} (under noise/delay/uncertainty) — episode {i + 1}",
            save_path=gif_path,
        )

        print(f"episode {i + 1} (seed={seed}): "
              f"{'FELL OFF' if fell_off else 'stayed on'}, "
              f"mean dist={metrics['mean_dist_from_center_cm']:.2f}cm")

    results_path = f"results_{args.tag}.json"
    with open(results_path, "w") as f:
        json.dump({"tag": args.tag, "model": args.model, "episodes": all_metrics}, f, indent=2)

    n_fell = sum(m["fell_off"] for m in all_metrics)
    mean_dist = np.mean([m["mean_dist_from_center_cm"] for m in all_metrics])
    print(f"\n--- Summary ({args.tag}, under realistic noise/delay/uncertainty) ---")
    print(f"{args.n - n_fell}/{args.n} episodes stayed on the plate")
    print(f"average mean-distance-from-center: {mean_dist:.2f} cm")
    print(f"Saved stats to {results_path}")


if __name__ == "__main__":
    main()
