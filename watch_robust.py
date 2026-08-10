"""
Quick look at a trained model, live - no files saved, just a pop-up window.

Run (adjust --model to whatever file you want to look at):
    python watch_robust.py --model ppo_robust
    python watch_robust.py --model best_model/best_model
    python watch_robust.py --model ppo_robust_opt_final
    python watch_robust.py --model ppo_robust_opt_final --seed 5
"""

import argparse

from stable_baselines3 import PPO

from ball_plate_env_robust import BallPlateEnvRobust
from evaluate import run_episode
from animate_utils import animate_episode

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="path to the model, no .zip needed (e.g. ppo_robust or best_model/best_model)")
    parser.add_argument("--seed", type=int, default=None, help="omit for a different random start each run")
    args = parser.parse_args()

    env = BallPlateEnvRobust()
    model = PPO.load(args.model)

    history, fell_off = run_episode(model, env, seed=args.seed)
    print(f"Episode length: {len(history['t'])} steps ({history['t'][-1]:.1f}s)")
    print("Fell off!" if fell_off else "Stayed on the plate.")

    animate_episode(history, env.plate_half_size, env.alpha_limit, title=args.model)
    # no save_path given -> opens a live window instead of writing a file
