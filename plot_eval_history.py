"""
Plots the REAL evaluation history recorded during training by EvalCallback -
this is the exact data used to pick best_model/best_model.zip, so it shows
precisely where in training the best result occurred and how performance
evolved around it.

Run: python plot_eval_history.py
"""

import numpy as np
import matplotlib.pyplot as plt

data = np.load("eval_logs/evaluations.npz")
timesteps = data["timesteps"]
results = data["results"]       # shape (n_evals, n_eval_episodes) - reward per episode at each eval point
ep_lengths = data["ep_lengths"]

mean_reward = results.mean(axis=1)
std_reward = results.std(axis=1)
mean_len = ep_lengths.mean(axis=1)

best_idx = np.argmax(mean_reward)
best_step = timesteps[best_idx]
best_reward = mean_reward[best_idx]

print(f"Best evaluation: step {best_step}, mean reward {best_reward:.3f} (this is what's saved as best_model.zip)")
print(f"Evaluated {len(timesteps)} times during training, every eval used {results.shape[1]} episodes")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(timesteps, mean_reward, "o-", color="tab:blue")
axes[0].fill_between(timesteps, mean_reward - std_reward, mean_reward + std_reward, alpha=0.2, color="tab:blue")
axes[0].axvline(best_step, color="red", linestyle="--", label=f"best @ step {best_step}")
axes[0].set_xlabel("total training timesteps")
axes[0].set_ylabel("mean eval reward (+-1 std)")
axes[0].set_title("Evaluation reward during training")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(timesteps, mean_len, "o-", color="tab:green")
axes[1].axvline(best_step, color="red", linestyle="--", label=f"best @ step {best_step}")
axes[1].set_xlabel("total training timesteps")
axes[1].set_ylabel("mean episode length (steps)")
axes[1].set_title("Episode length during training (500 = never fell off)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("eval_history.png", dpi=150)
print("Saved eval_history.png")
plt.show()
