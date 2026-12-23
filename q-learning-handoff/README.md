# Q-Learning Inventory Control — Results and Supplementary Implementation

This package preserves the original evaluation artifacts: per-episode
rewards and summary metrics for a random baseline, a reorder-point
baseline, a dynamic-programming reference, and tabular Q-learning with
three seeds (500 evaluation episodes each, see `results/*_summary.json`).

Mean evaluation rewards recorded in the summaries:

| Policy | Mean reward |
|---|---:|
| Random baseline | 3979.649 |
| Reorder baseline | 10193.363 |
| Q-learning seed 0 | 10346.174 |
| Q-learning seed 1 | 10294.800 |
| Q-learning seed 2 | 10244.351 |
| DP reference | 10411.377 |

The learned Q-tables (101 inventory states x 5 actions) are provided as
CSV under `models_csv/` for text-based version control; the original
`.npy` files are unchanged in the source package.

`src/q_learning_inventory.py` is a supplementary, configurable tabular
Q-learning implementation for inventory control added for reproducibility.
It is not claimed to be the exact code that produced the archived
results, whose generating code was not part of the source package.

Run the checks: `python -m pytest tests/ -q`
