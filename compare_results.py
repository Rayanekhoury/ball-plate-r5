"""
Compare two results_*.json files produced by batch_evaluate.py side by side,
as both a printed table and a bar chart.

Run:
    python compare_results.py --a results_before.json --b results_after.json
"""

import argparse
import json

import numpy as np
import matplotlib.pyplot as plt


def load(path):
    with open(path) as f:
        return json.load(f)


def summarize(data):
    episodes = data["episodes"]
    n = len(episodes)
    n_fell = sum(e["fell_off"] for e in episodes)
    mean_dist = np.mean([e["mean_dist_from_center_cm"] for e in episodes])
    final_dist = np.mean([e["final_dist_from_center_cm"] for e in episodes])
    length = np.mean([e["episode_length_s"] for e in episodes])
    return {
        "tag": data["tag"],
        "n": n,
        "success_rate": (n - n_fell) / n,
        "mean_dist_cm": mean_dist,
        "final_dist_cm": final_dist,
        "mean_length_s": length,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="results_before.json")
    parser.add_argument("--b", default="results_after.json")
    parser.add_argument("--output", default=None,
                         help="filename for the saved chart. Defaults to comparison_<a_tag>_vs_<b_tag>.png "
                              "so repeated runs don't overwrite each other.")
    args = parser.parse_args()

    a = summarize(load(args.a))
    b = summarize(load(args.b))

    output_path = args.output or f"comparison_{a['tag']}_vs_{b['tag']}.png"

    print(f"{'metric':<28}{a['tag']:>15}{b['tag']:>15}")
    print("-" * 58)
    print(f"{'success rate (stayed on)':<28}{a['success_rate']*100:>14.0f}%{b['success_rate']*100:>14.0f}%")
    print(f"{'mean dist from center (cm)':<28}{a['mean_dist_cm']:>15.2f}{b['mean_dist_cm']:>15.2f}")
    print(f"{'final dist from center (cm)':<28}{a['final_dist_cm']:>15.2f}{b['final_dist_cm']:>15.2f}")
    print(f"{'mean episode length (s)':<28}{a['mean_length_s']:>15.2f}{b['mean_length_s']:>15.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    labels = [a["tag"], b["tag"]]

    axes[0].bar(labels, [a["success_rate"] * 100, b["success_rate"] * 100], color=["tab:gray", "tab:blue"])
    axes[0].set_title("Success rate (%)")
    axes[0].set_ylim(0, 100)

    axes[1].bar(labels, [a["mean_dist_cm"], b["mean_dist_cm"]], color=["tab:gray", "tab:blue"])
    axes[1].set_title("Mean distance\nfrom center (cm)")

    axes[2].bar(labels, [a["mean_length_s"], b["mean_length_s"]], color=["tab:gray", "tab:blue"])
    axes[2].set_title("Mean episode\nlength (s)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
