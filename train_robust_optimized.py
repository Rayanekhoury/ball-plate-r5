"""
A more optimized, more convergent version of train_robust_scratch.py, with
three concrete improvements over the plain version:

1. PARALLEL ENVIRONMENTS (n_envs below): instead of one environment
   collecting experience sequentially, N copies run simultaneously (each
   with its own random noise/mu/rate-limit draw), so every policy update
   sees more diverse data at once. Since this environment is just numpy
   math (no rendering), this is essentially free.

2. LEARNING RATE SCHEDULE instead of a constant rate: starts at LR_START
   and linearly decays to LR_END by the end of training. This directly
   targets the exact problem found earlier (a fixed learning rate
   overshooting an already-good policy late in training) - it happens
   automatically within one run, instead of needing a careful separate
   low-lr continuation step afterward.

3. AUTOMATIC BEST-MODEL TRACKING: periodically runs a real deterministic
   evaluation DURING training (on a separate, non-training environment) and
   saves whichever checkpoint scores best so far to best_model/best_model.zip -
   solving the "the final checkpoint isn't the best one" problem at the
   source, rather than needing a sweep script to find it after the fact
   (sweep_robust_checkpoints.py is still worth running afterward to double
   check, but this should already hand you a strong candidate).

Run: python train_robust_optimized.py
"""

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import LinearSchedule

from ball_plate_env_robust import BallPlateEnvRobust

TOTAL_TIMESTEPS = 500_000
N_ENVS = 8                 # parallel copies collecting experience together
LR_START = 3e-4            # PPO's usual default at the start of training
LR_END = 1e-5              # decayed to this by the end - prevents late-training overshoot
EVAL_FREQ_REAL_STEPS = 20_000    # how often (in REAL total timesteps) to run an evaluation
CHECKPOINT_FREQ_REAL_STEPS = 50_000

if __name__ == "__main__":
    # N_ENVS copies running together, each auto-wrapped with Monitor by make_vec_env.
    train_env = make_vec_env(BallPlateEnvRobust, n_envs=N_ENVS)

    # A SEPARATE single environment purely for evaluation - never used for
    # training itself, so its scores are an honest measure of real performance.
    eval_env = Monitor(BallPlateEnvRobust())

    lr_schedule = LinearSchedule(start=LR_START, end=LR_END, end_fraction=1.0)

    model = PPO("MlpPolicy", train_env, verbose=1, tensorboard_log="./tb_logs", learning_rate=lr_schedule)

    # NOTE on frequencies with parallel envs: SB3 counts callback calls, not
    # raw timesteps, and one "call" advances all N_ENVS environments by one
    # step each (i.e. N_ENVS real timesteps per call). Dividing by N_ENVS
    # here converts your intended REAL-timestep frequency into the correct
    # call-count frequency - without this, "every 20,000 steps" would
    # actually mean "every 20,000*N_ENVS steps", 8x less often than intended.
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./best_model",
        log_path="./eval_logs",
        eval_freq=max(1, EVAL_FREQ_REAL_STEPS // N_ENVS),
        n_eval_episodes=10,
        deterministic=True,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, CHECKPOINT_FREQ_REAL_STEPS // N_ENVS),
        save_path="./checkpoints",
        name_prefix="ppo_robust_opt",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[eval_callback, checkpoint_callback])
    model.save("ppo_robust_opt_final")

    print("\nDone.")
    print("Final model saved to ppo_robust_opt_final.zip")
    print("BEST model (by periodic evaluation during training) saved to best_model/best_model.zip")
    print("Start with best_model/best_model.zip - it's chosen by actual measured performance, not just 'last'.")
