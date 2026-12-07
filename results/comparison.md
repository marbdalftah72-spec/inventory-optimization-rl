# Comparison

100 evaluation episodes per agent, identical seeds (SEED..SEED+99) for every row.

| Agent | Mean reward | Std | Stockout rate | Avg inventory |
|---|---:|---:|---:|---:|
| Q-learning | 631.4 | 62.1 | 0.5% | 6.3 |
| Base stock 10 (best heuristic) | 623.9 | 62.1 | 0.1% | 7.4 |
| DQN | 619.4 | 58.5 | 1.0% | 6.1 |
| PPO | 587.1 | 65.7 | 1.3% | 7.6 |
| Never order | -862.2 | 93.8 | 85.5% | 1.1 |
| Random order | -1066.8 | 291.8 | 0.0% | 41.9 |
| Always order max | -3002.0 | 119.5 | 0.0% | 44.8 |

## Base-stock sweep

| Target stock level | Mean reward | Stockout rate |
|---:|---:|---:|
| 5 | 547.8 | 5.7% |
| 10 | 623.9 | 0.1% |
| 15 | 530.8 | 0.0% |
| 20 | 433.4 | 0.0% |
| 25 | 333.4 | 0.0% |
| 30 | 233.4 | 0.0% |
