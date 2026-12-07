# Status

All three training scripts are implemented and were run on 2026-12-07; the numbers in the
README come from those runs.

- [x] Shared environment, config and evaluation harness
- [x] Tabular Q-learning (`train_qlearning.py`) — 631.4 mean reward over 100 episodes
- [x] DQN in NumPy (`train_dqn.py`) — 619.4
- [x] PPO in NumPy (`train_ppo.py`) — 587.1
- [x] Baselines and base-stock sweep (`compare.py`)
- [x] Tests (`test_env.py`, 10 passing)
- [x] Results, curves and figures in `results/`

## Open items

- The environment assumes zero order lead time. A lead time of 1-2 days would make the
  problem harder and is the natural next extension (the state would need the pipeline).
- Only one demand regime is tested (Poisson, λ = 5). A seasonality experiment would show
  whether the learned base-stock rule adapts or collapses.
- PPO uses a linear policy. A small MLP policy would likely close the gap to Q-learning,
  at the cost of the hand-written gradients this project deliberately avoids.
