#!/usr/bin/env python3
"""Tabular Q-learning on the inventory environment.

The state is the stock level on hand (0..MAX_INVENTORY), so the Q-table is a
dense (MAX_INVENTORY + 1) x len(ORDER_ACTIONS) array. Training is
epsilon-greedy with a linear epsilon decay; the learned table is saved to
results/q_table.npy and the learning curve to results/qlearning_curve.csv.

    python3 train_qlearning.py --episodes 3000
"""
import argparse
import csv
import os

import numpy as np

from config import (EPISODE_LENGTH, MAX_INVENTORY, ORDER_ACTIONS, RESULTS_DIR,
                    SEED, TRAIN_EPISODES)
from evaluate import evaluate_policy
from inventory_env import InventoryEnv


def train(episodes=TRAIN_EPISODES, alpha=0.15, gamma=0.95,
          eps_start=1.0, eps_end=0.02, decay_fraction=0.6, seed=SEED, verbose=True):
    env = InventoryEnv()
    rng = np.random.default_rng(seed)
    n_states = MAX_INVENTORY + 1
    n_actions = len(ORDER_ACTIONS)
    q = np.zeros((n_states, n_actions), dtype=np.float64)
    curve = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        eps = eps_start + (eps_end - eps_start) * min(1.0, ep / (decay_fraction * episodes))
        done = False
        total = 0.0
        while not done:
            s = int(obs[0])
            if rng.random() < eps:
                a = int(rng.integers(n_actions))
            else:
                a = int(np.argmax(q[s]))
            obs, reward, done, _, _ = env.step(a)
            s2 = int(obs[0])
            target = reward + (0.0 if done else gamma * float(np.max(q[s2])))
            q[s, a] += alpha * (target - q[s, a])
            total += reward
        curve.append(total)
        if verbose and (ep + 1) % 500 == 0:
            recent = np.mean(curve[-200:])
            print(f"  episode {ep + 1:5d}  epsilon {eps:.3f}  mean reward (last 200) {recent:8.1f}")
    return q, curve


def make_policy(q):
    """Greedy policy over a learned Q-table."""
    return lambda env, obs: int(np.argmax(q[int(obs[0])]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=TRAIN_EPISODES)
    ap.add_argument("--alpha", type=float, default=0.15)
    ap.add_argument("--gamma", type=float, default=0.95)
    args = ap.parse_args()

    print(f"Training tabular Q-learning for {args.episodes} episodes ...")
    q, curve = train(args.episodes, alpha=args.alpha, gamma=args.gamma)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.save(os.path.join(RESULTS_DIR, "q_table.npy"), q)
    with open(os.path.join(RESULTS_DIR, "qlearning_curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "episode_reward"])
        for i, r in enumerate(curve):
            w.writerow([i, f"{r:.3f}"])

    # The learned policy as a readable base-stock table: best order per stock level.
    greedy_orders = [ORDER_ACTIONS[int(np.argmax(row))] for row in q]
    with open(os.path.join(RESULTS_DIR, "qlearning_policy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stock_level", "order_units"])
        for stock, order in enumerate(greedy_orders):
            w.writerow([stock, order])

    print("\nLearned policy (stock level -> units ordered):")
    for stock in range(0, MAX_INVENTORY + 1, 5):
        print(f"  stock {stock:2d} -> order {greedy_orders[stock]:2d}")

    print("\nEvaluation:")
    evaluate_policy(make_policy(q), "Q-learning")


if __name__ == "__main__":
    main()
