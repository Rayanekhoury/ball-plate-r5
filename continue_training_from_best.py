"""
Continue training from best_model/best_model.zip - your current verified-good
policy - trying to refine it further. Saves everything under NEW names/folders
so the original best_model.zip is never touched or overwritten, no matter
what this run produces.

Run: python continue_training_from_best.py
"""

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import LinearSchedule

from ball_plate_env_robust import BallPlateEnvRobust

MODEL_PATH = "best_model/best_model"   # your current verified-good policy - NEVER written to
SAVE_AS = "ppo_robust_v2_final"        # new name
ADDITIONAL_TIMESTEPS = 200_000
N_ENVS = 8

# Small and further-decaying, since this policy is ALREADY good - same
# reasoning as continue_training_low_lr.py earlier: big steps risk knocking
# an already-good policy off course rather than refining it.
LR_START = 5e-5
LR_END = 1e-6

if __name__ == "__main__":
    train_env = make_vec_env(BallPlateEnvRobust, n_envs=N_ENVS)
    eval_env = Monitor(BallPlateEnvRobust())

    lr_schedule = LinearSchedule(start=LR_START, end=LR_END, end_fraction=1.0)

    model = PPO.load(
        MODEL_PATH, env=train_env,
        custom_objects={"learning_rate": lr_schedule, "tensorboard_log": None},
    )

    # NEW folder - "best_model_v2", never touches the original "best_model"
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./best_model_v2",
        log_path="./eval_logs_v2",
        eval_freq=max(1, 20_000 // N_ENVS),
        n_eval_episodes=10,
        deterministic=True,
    )
    # NEW prefix - "ppo_robust_v2" - won't collide with existing checkpoints/*.zip files
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, 50_000 // N_ENVS), save_path="./checkpoints", name_prefix="ppo_robust_v2"
    )

    model.learn(total_timesteps=ADDITIONAL_TIMESTEPS, callback=[eval_callback, checkpoint_callback],
                reset_num_timesteps=False)
    model.save(SAVE_AS)

    print(f"\nDone. Saved to {SAVE_AS}.zip")
    print("New best (if any improvement found) saved to best_model_v2/best_model.zip")
    print(f"Your original {MODEL_PATH}.zip was NOT touched.")
    print("Compare with: python sweep_robust_checkpoints.py --extra-models best_model/best_model best_model_v2/best_model")
