#!/usr/bin/env python3
"""Compare every trained agent and the baselines on identical episodes.

Run the three training scripts first, then:

    python3 compare.py

Writes results/comparison.md, results/comparison.png and
results/learning_curves.png.
"""
import csv
import os

import numpy as np

from config import EVAL_EPISODES, RESULTS_DIR
from evaluate import evaluate_policy, never_order, order_max, random_policy, base_stock


def load_qlearning():
    path = os.path.join(RESULTS_DIR, "q_table.npy")
    if not os.path.exists(path):
        return None
    from train_qlearning import make_policy

    return make_policy(np.load(path))


def load_dqn():
    path = os.path.join(RESULTS_DIR, "dqn_weights.npz")
    if not os.path.exists(path):
        return None
    from train_dqn import MLP, make_policy

    data = np.load(path)
    net = MLP()
    net.w1, net.b1 = data["w1"], data["b1"]
    net.w2, net.b2 = data["w2"], data["b2"]
    return make_policy(net)


def load_ppo():
    path = os.path.join(RESULTS_DIR, "ppo_weights.npz")
    if not os.path.exists(path):
        return None
    from train_ppo import make_policy

    return make_policy(np.load(path)["w_policy"])


def read_curve(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    eps, rew = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            eps.append(int(row["episode"]))
            rew.append(float(row["episode_reward"]))
    return eps, rew


def moving_average(x, window=50):
    if len(x) < window:
        return np.arange(len(x)), np.array(x)
    kernel = np.ones(window) / window
    return np.arange(len(x) - window + 1), np.convolve(x, kernel, mode="valid")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = []

    # 1. Static baselines.
    results.append(evaluate_policy(never_order, "Never order"))
    results.append(evaluate_policy(order_max, "Always order max"))
    results.append(evaluate_policy(random_policy, "Random order"))

    # 2. Sweep the hand-written base-stock heuristic to find its best level.
    sweep = []
    for level in range(5, 31, 5):
        s = evaluate_policy(base_stock(level), f"Base stock {level}", verbose=False)
        sweep.append((level, s["mean_reward"], s["mean_stockout_rate"]))
        print(f"  base-stock sweep: level {level:2d} -> mean reward {s['mean_reward']:8.1f}")
    best_level, best_reward, best_stockout = max(sweep, key=lambda x: x[1])
    results.append({
        "algorithm": f"Base stock {best_level} (best heuristic)",
        "episodes": EVAL_EPISODES,
        "mean_reward": best_reward,
        "std_reward": 0.0,
        "mean_stockout_rate": best_stockout,
        "mean_avg_inventory": float("nan"),
        "eval_time_sec": 0.0,
    })
    # Re-run it once more to capture the inventory figure for the table.
    results[-1] = evaluate_policy(base_stock(best_level), f"Base stock {best_level} (best heuristic)")

    # 3. Learned agents.
    for name, loader in (("Q-learning", load_qlearning), ("DQN", load_dqn), ("PPO", load_ppo)):
        policy = loader()
        if policy is None:
            print(f"  {name}: no trained artifact in {RESULTS_DIR}/, skipped")
            continue
        results.append(evaluate_policy(policy, name))

    # 4. Markdown table.
    lines = ["# Comparison", "",
             f"{EVAL_EPISODES} evaluation episodes per agent, identical seeds "
             f"(SEED..SEED+{EVAL_EPISODES - 1}) for every row.", "",
             "| Agent | Mean reward | Std | Stockout rate | Avg inventory |",
             "|---|---:|---:|---:|---:|"]
    for r in sorted(results, key=lambda x: -x["mean_reward"]):
        lines.append(
            f"| {r['algorithm']} | {r['mean_reward']:.1f} | {r['std_reward']:.1f} | "
            f"{r['mean_stockout_rate'] * 100:.1f}% | {r['mean_avg_inventory']:.1f} |"
        )
    lines += ["", "## Base-stock sweep", "", "| Target stock level | Mean reward | Stockout rate |",
              "|---:|---:|---:|"]
    for level, reward, stockout in sweep:
        lines.append(f"| {level} | {reward:.1f} | {stockout * 100:.1f}% |")
    with open(os.path.join(RESULTS_DIR, "comparison.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # 5. Charts.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    names = [r["algorithm"] for r in results]
    rewards = [r["mean_reward"] for r in results]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    ax1.barh(names, rewards, color="#4C72B0")
    ax1.set_xlabel("mean episode reward")
    ax1.set_title(f"Reward over {EVAL_EPISODES} evaluation episodes")
    ax1.grid(axis="x", alpha=0.3)
    ax2.barh(names, [r["mean_stockout_rate"] * 100 for r in results], color="#C44E52")
    ax2.set_xlabel("stockout rate (%)")
    ax2.set_title("Unmet demand")
    ax2.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "comparison.png"), dpi=140)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name, csv_name, color in (("Q-learning", "qlearning_curve.csv", "#4C72B0"),
                                  ("DQN", "dqn_curve.csv", "#DD8452"),
                                  ("PPO", "ppo_curve.csv", "#55A868")):
        curve = read_curve(csv_name)
        if curve is None:
            continue
        x, y = moving_average(curve[1], 50)
        ax.plot(x, y, label=name, color=color)
    ax.set_xlabel("episode")
    ax.set_ylabel("episode reward (50-episode moving average)")
    ax.set_title("Learning curves")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "learning_curves.png"), dpi=140)


if __name__ == "__main__":
    main()
