"""
Train a policy FROM SCRATCH directly against the full robust environment:
sensor noise, action delay, uncertain mu, AND the randomized actuator rate
limit (150-400 deg/s) - all four sources of sim-to-real gap at once, no
dependency on any previously-trained model.

Run: python train_robust_scratch.py
"""

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from ball_plate_env_robust import BallPlateEnvRobust

TOTAL_TIMESTEPS = 500_000  # harder than plain balancing (4 stacked sources of difficulty) - start bigger

if __name__ == "__main__":
    env = Monitor(BallPlateEnvRobust())

    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./tb_logs")

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000, save_path="./checkpoints", name_prefix="ppo_robust"
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=checkpoint_callback)
    model.save("ppo_robust")

    print("\nDone. Saved trained model to ppo_robust.zip")
    print("Now run: python sweep_robust_checkpoints.py")
    print("to find the actual best checkpoint (may not be the final one - check before trusting it).")
