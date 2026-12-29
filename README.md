# 📦 Warehouse Inventory Management with Reinforcement Learning

[![CI](https://github.com/marbdalftah72-spec/inventory-optimization-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/marbdalftah72-spec/inventory-optimization-rl/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/API-Gymnasium-teal.svg)](https://gymnasium.farama.org/)
[![No DL framework](https://img.shields.io/badge/DQN%20%26%20PPO-hand--written%20NumPy-orange.svg)](#algorithms)
[![Tests](https://img.shields.io/badge/tests-10%20passing-brightgreen.svg)](#tests)

A single-echelon inventory control problem solved three ways: **tabular Q-learning**,
**DQN** and **PPO**, all trained from scratch in NumPy on the same environment, plus a
hand-written base-stock policy as the baseline every learned agent has to beat.

Everything in this README — the reward numbers, the stockout rates, the learning curves —
comes from a run of the scripts in this repository. `results/comparison.md` is regenerated
by `python3 compare.py`.

---

## Contents

- [The problem](#the-problem) · [Algorithms](#algorithms) · [Results](#results) · [Quickstart](#quickstart) · [Using the environment](#using-the-environment) · [Tests](#tests) · [Repository layout](#repository-layout)

> **Headline result:** tabular **Q-learning (631.4 mean reward)** beats the best hand-tuned base-stock heuristic (623.9) over 100 seeded evaluation episodes — with DQN within 2% and PPO within 7% of it, all written from scratch in NumPy. See [Results](#results) for the full table and why the tabular agent winning is the honest outcome here.

## The problem

Every day the warehouse decides how many units to order. Demand is Poisson with mean 5
units/day and unmet demand is lost (no backlogging). Orders arrive immediately and cannot
exceed the storage capacity.

| Element | Definition |
|---|---|
| State | stock on hand, `0..50` units |
| Actions | order `{0, 5, 10, 15, 20, 25}` units |
| Episode | 30 days |
| Demand | `Poisson(λ = 5)` per day, independent |
| Reward | `10·sales − 5·ordered − 0.5·stock − 8·unmet` |

The trade-off is the interesting part: holding stock costs 0.5 per unit per day, running
out costs 8 per unit, and every unit bought costs 5 while it sells for 10. A policy that
orders nothing loses most of the demand; a policy that keeps the warehouse full bleeds
holding cost. The optimum sits near a 10–15 unit base-stock level, and the agents have to
find that from experience.

## Algorithms

| Agent | File | What it actually is |
|---|---|---|
| Tabular Q-learning | `train_qlearning.py` | dense Q-table over the 51 stock levels, ε-greedy with linear decay, α = 0.15, γ = 0.95 |
| DQN | `train_dqn.py` | 1→64→6 MLP written in NumPy with hand-derived backprop, Adam, replay buffer of 20k, frozen target network synced every 500 updates |
| PPO | `train_ppo.py` | softmax policy linear in `[1, x, x²]` of the stock level, clipped surrogate objective (ε = 0.2), GAE(γ = 0.95, λ = 0.95), entropy bonus 0.01, 10 epochs per 4096-step rollout |
| Base stock | `evaluate.py` | order the smallest action that lifts stock to a target level — the hand-tuned baseline |

No PyTorch, no Stable-Baselines: `requirements.txt` is `gymnasium`, `numpy`, `matplotlib`.
The DQN and PPO implementations are the point of the exercise, so they are written out.

## Results

100 evaluation episodes per agent, identical seeds for every row (`python3 compare.py`):

| Agent | Mean reward | Std | Stockout rate | Avg inventory |
|---|---:|---:|---:|---:|
| **Q-learning** | **631.4** | 62.1 | 0.5% | 6.3 |
| Base stock 10 (best heuristic) | 623.9 | 62.1 | 0.1% | 7.4 |
| DQN | 619.4 | 58.5 | 1.0% | 6.1 |
| PPO | 587.1 | 65.7 | 1.3% | 7.6 |
| Never order | −862.2 | 93.8 | 85.5% | 1.1 |
| Random order | −1066.8 | 291.8 | 0.0% | 41.9 |
| Always order max | −3002.0 | 119.5 | 0.0% | 44.8 |

The base-stock sweep shows where the hand-tuned optimum lives:

| Target stock level | Mean reward | Stockout rate |
|---:|---:|---:|
| 5 | 547.8 | 5.7% |
| 10 | **623.9** | 0.1% |
| 15 | 530.8 | 0.0% |
| 20 | 433.4 | 0.0% |
| 25 | 333.4 | 0.0% |
| 30 | 233.4 | 0.0% |

![comparison](results/comparison.png)

![learning curves](results/learning_curves.png)

### What the numbers say

- **The tabular agent wins here, and that is the honest result.** The state space is 51
  values, so a table can represent the optimal policy exactly; the neural agents are
  approximating something they could memorise. Q-learning learns a clean base-stock rule:
  order 10 at stock 0, 5 at stock 5 and 10, and nothing from 15 upwards.
- **The learned policy beats the best hand-tuned heuristic**, 631.4 against 623.9, and it
  does it with lower average stock (6.3 vs 7.4 units), i.e. it spends less on holding while
  taking a slightly higher stockout rate (0.5% vs 0.1%). That trade is exactly the one the
  reward function prices.
- **DQN lands within 2% of the tabular optimum** after 60k environment steps, and **PPO
  within 7%** after 200k steps. Both needed reward scaling (×0.1) to train stably — the raw
  per-step reward is around ±20, which is a large regression target for a small MLP.
- **Random ordering is catastrophic** (−1066.8) not because it runs out of stock but because
  it over-orders: average inventory 41.9 units means paying holding cost on almost the whole
  warehouse every single day.

## Quickstart

```bash
git clone https://github.com/marbdalftah72-spec/inventory-optimization-rl.git
cd inventory-optimization-rl
pip install -r requirements.txt

python3 test_env.py                     # 10 environment tests
python3 train_qlearning.py --episodes 3000   # ~2 s
python3 train_dqn.py --steps 60000           # ~20 s
python3 train_ppo.py --steps 200000          # ~10 s
python3 compare.py                      # evaluation tables + figures
```

Each training script saves its weights (`results/q_table.npy`, `results/dqn_weights.npz`,
`results/ppo_weights.npz`) and its learning curve, so `compare.py` can evaluate everything
without retraining.

## Using the environment

```python
from inventory_env import InventoryEnv
from config import ORDER_ACTIONS

env = InventoryEnv()
obs, info = env.reset(seed=0)
total = 0.0
done = False
while not done:
    action = ORDER_ACTIONS.index(10)     # your policy here
    obs, reward, done, truncated, info = env.step(action)
    total += reward
print("episode reward:", total)
```

The environment is a standard `gymnasium.Env`, seeded through `reset(seed=...)`, and its
`info` dict carries the daily demand, sales, unmet units and an end-of-episode summary.

## Tests

```bash
python3 test_env.py
```

10 tests covering the reward accounting against the documented formula, capacity capping,
non-negative stock, episode termination, reproducible seeding, and the shape of the trained
Q-table.

## Repository layout

```
inventory-optimization-rl/
├── config.py              # the shared MDP definition (one source of truth)
├── inventory_env.py       # gymnasium environment
├── evaluate.py            # policy evaluation + baselines (base stock, never, max, random)
├── train_qlearning.py     # tabular Q-learning
├── train_dqn.py           # NumPy DQN (MLP, replay, target network, Adam)
├── train_ppo.py           # NumPy PPO (softmax policy, GAE, clipped surrogate)
├── compare.py             # comparison tables, sweep and figures
├── test_env.py            # 10 unittest tests
├── results/               # trained weights, curves, comparison.md, PNG figures
└── PROGRESS.md            # short handoff note
```

## Limitations & extensions

- Single-echelon, single-product, zero lead time and lost sales: a deliberately small MDP (51 states) chosen so the tabular optimum is computable and the function-approximation agents can be judged against it.
- Demand is stationary Poisson; non-stationary/seasonal demand, lead times, perishability or multi-product substitution would need a larger state space — exactly where DQN/PPO would be expected to overtake the table.
- Numbers above are from the seeded runs in this repository (`python3 compare.py` regenerates them); they are not claimed for other cost parameters.

## Related work

- [Advanced-Machine-Learning-Suite](https://github.com/marbdalftah72-spec/Advanced-Machine-Learning-Suite) — Q-learning and DQN on FrozenLake plus a churn benchmark
- [Neural-Network](https://github.com/marbdalftah72-spec/Neural-Network) — crack-classification architecture benchmark
- [portfolio](https://github.com/marbdalftah72-spec/portfolio) — full project showcase

## References

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.) — Q-learning, TD targets.
- Mnih et al. (2015), *Human-level control through deep reinforcement learning* — DQN.
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms* — the clipped objective.

## License

MIT.


---

## 📸 Project Snapshot

<p align="center">
  <a href="https://marbdalftah72-spec.github.io/portfolio/">
    <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:1e3a8a,100:2563eb&height=180&section=header&text=Inventory%20Optimization%20RL&fontSize=38&fontColor=ffffff&fontAlignY=38&desc=Python%20%7C%20Q-Learning%20%7C%20DQN%20%7C%20PPO&descAlignY=58&descSize=16" alt="Inventory Optimization RL project cover" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/marbdalftah72-spec/inventory-optimization-rl">
    <img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=inventory-optimization-rl&theme=tokyonight&hide_border=true" alt="Inventory Optimization RL repository card" />
  </a>
</p>

<p align="center">
  <a href="https://marbdalftah72-spec.github.io/portfolio/">🌐 Portfolio</a> ·
  <a href="https://github.com/marbdalftah72-spec">🐙 GitHub Profile</a>
</p>

## More projects

- [ele261-workbench](https://github.com/marbdalftah72-spec/ele261-workbench) — industrial defect-detection workbench: image processing, dataset protocol, preprocessing and unified evaluation ([live site](https://marbdalftah72-spec.github.io/ele261-workbench/)).
