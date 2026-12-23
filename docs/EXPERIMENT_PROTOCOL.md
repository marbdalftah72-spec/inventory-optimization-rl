# Experiment Protocol — Inventory Reinforcement Learning

A reproducible protocol for comparing tabular Q-Learning, DQN, and PPO on the
same warehouse inventory environment. The goal is a fair comparison: every
algorithm sees the identical environment dynamics, reward function, demand
process, and evaluation episodes; only the learning method changes.

## Fixed across algorithms

- Environment: same state variables (on-hand inventory, pipeline orders,
  demand history features), same action space (order quantity), same episode
  length and initial inventory.
- Reward: revenue from fulfilled demand minus holding cost, ordering cost,
  and lost-demand penalty. Reward scaling, if used for neural methods, is
  applied in a wrapper and reported separately from raw return.
- Discount factor, training timesteps, and evaluation horizon are declared in
  one configuration module and imported everywhere — never re-typed per script.
- Demand process parameters (mean, variance, seasonality) are recorded with
  every run so results stay comparable after parameter changes.

## Seeds and variance

- Train each algorithm with at least three independent seeds.
- Evaluate every trained policy on the same held-out evaluation seeds.
- Report mean and standard deviation across seeds, not the single best run.
- Keep the random, reorder-point, and dynamic-programming reference policies
  in every results table; a learned policy is only meaningful against them.

## Metrics

| Metric | Why it matters |
| --- | --- |
| Mean episode reward | Overall economic performance |
| Lost-demand rate | Service level seen by customers |
| Mean on-hand inventory | Capital tied up in stock |
| Order frequency / variance | Operational smoothness (bullwhip risk) |
| Fill rate | Fraction of demand satisfied from stock |

## Results table template

| Algorithm | Seeds | Mean reward | Std | Lost-demand rate | Fill rate |
| --- | --- | --- | --- | --- | --- |
| Random baseline |  |  |  |  |  |
| Reorder-point baseline |  |  |  |  |  |
| DP reference |  |  |  |  |  |
| Q-Learning |  |  |  |  |  |
| DQN |  |  |  |  |  |
| PPO |  |  |  |  |  |

## Reproducibility checklist

- [ ] Configuration values printed at the start of every training run
- [ ] Seed set for Python, NumPy, and the deep-learning framework
- [ ] Raw per-episode rewards saved (`.npy`/CSV) with the run name
- [ ] Learning curves plotted from saved data, not from console logs
- [ ] Environment unit tests pass before training (`test_env.py`)
- [ ] No virtual-environment, cache, or checkpoint files committed

## Interpretation notes

- Tabular Q-Learning is a strong reference when the state is a single
  inventory level; neural methods earn their complexity only when the state
  grows (lead times, multiple products, demand features).
- A higher reward with a much higher lost-demand rate is usually a worse
  operating policy, even if the scalar return looks better.
- Compare sample efficiency (timesteps to reach the reorder-point baseline)
  alongside final performance.
