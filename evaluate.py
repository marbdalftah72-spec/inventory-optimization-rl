"""Policy evaluation shared by every training script and the comparison harness.

A *policy* is a callable ``policy(env, observation) -> action index``. This
module runs it for a fixed number of episodes and reports the metrics the
README quotes, so no number in the documentation is hand-written.
"""
import json
import os
import time
from statistics import mean, pstdev

import numpy as np

from config import EPISODE_LENGTH, EVAL_EPISODES, RESULTS_DIR, SEED
from inventory_env import InventoryEnv


def run_episode(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    done = False
    total = 0.0
    while not done:
        action = policy(env, obs)
        obs, reward, done, _, _ = env.step(action)
        total += reward
    return total


def evaluate_policy(policy, name, episodes=EVAL_EPISODES, results_dir=RESULTS_DIR,
                    save=True, verbose=True):
    """Evaluate ``policy`` over ``episodes`` seeded episodes and summarise it."""
    env = InventoryEnv()
    rewards, stockouts, inventories = [], [], []
    start = time.perf_counter()
    for ep in range(episodes):
        seed = SEED + ep
        rewards.append(run_episode(env, policy, seed))
        stockouts.append(float(np.mean(env.stockout_rates)))
        inventories.append(float(np.mean(env.inventory_levels)))
    elapsed = time.perf_counter() - start

    summary = {
        "algorithm": name,
        "episodes": episodes,
        "mean_reward": float(mean(rewards)),
        "std_reward": float(pstdev(rewards)),
        "mean_stockout_rate": float(mean(stockouts)),
        "mean_avg_inventory": float(mean(inventories)),
        "eval_time_sec": round(elapsed, 4),
    }
    if save:
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, f"{slug(name)}_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        with open(os.path.join(results_dir, f"{slug(name)}_episodes.csv"), "w") as f:
            f.write("episode,reward,stockout_rate,avg_inventory\n")
            for i, (r, s, inv) in enumerate(zip(rewards, stockouts, inventories)):
                f.write(f"{i},{r:.3f},{s:.4f},{inv:.3f}\n")
    if verbose:
        print(
            f"{name:<22} mean_reward={summary['mean_reward']:8.1f} "
            f"(+-{summary['std_reward']:.1f})  stockout_rate={summary['mean_stockout_rate']:.3f} "
            f" avg_inventory={summary['mean_avg_inventory']:5.1f}"
        )
    return summary


def slug(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


# --- Baseline policies -----------------------------------------------------
def never_order(env, obs):
    return 0


def order_max(env, obs):
    """Always place the largest order (25 units)."""
    from config import ORDER_ACTIONS

    return ORDER_ACTIONS.index(max(ORDER_ACTIONS))


def random_policy(env, obs):
    return int(env.action_space.sample())


def base_stock(level: int):
    """Order the smallest action that lifts stock to at least ``level``."""

    def policy(env, obs):
        stock = int(obs[0])
        from config import ORDER_ACTIONS

        best = len(ORDER_ACTIONS) - 1
        for i, qty in enumerate(ORDER_ACTIONS):
            if stock + qty >= level:
                best = i
                break
        return best

    return policy
