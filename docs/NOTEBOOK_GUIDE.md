# Inventory RL Notebook Guide

`notebooks/Inventory_RL.ipynb` is the shared experimentation notebook behind this repository, preserved as authored.

## What it contains

- Shared project configuration (seeds, discount factor, budget, scaling) kept identical across algorithms for a fair comparison.
- A Gymnasium inventory-management environment: observation is the current inventory level, actions select an order quantity.
- A training-only scaling wrapper for observations and rewards.
- Environment validation and one shared evaluation function (mean reward, lost-demand rate, stockout frequency, average inventory).
- Reference policies: random, reorder-point baseline, and an exact dynamic-programming optimum computed by value iteration over the 101-state space.
- Sections for tabular Q-Learning, DQN, and PPO, plus a grouped multi-seed comparison.

## Recorded reference results in the notebook

Evaluated over 500 episodes in the notebook's own runs: reorder baseline mean reward 10193.363, exact DP reference 10411.377, and tabular Q-Learning averaged 10295.1083 across training seeds. These are the notebook's recorded outputs, not new claims.

## Relationship to this repository

The modular scripts in the repository root (`inventory_env.py`, `train_qlearning.py`, `train_dqn.py`, `train_ppo.py`, `evaluate.py`, `compare.py`) are the maintained implementation; the notebook documents the shared experimental setup and reference results.
