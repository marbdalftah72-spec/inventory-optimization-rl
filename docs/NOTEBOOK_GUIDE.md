# Notebook Guide — Inventory Management with Reinforcement Learning

`notebooks/Inventory_RL.ipynb` is the shared experimentation notebook behind this repository.
It complements the runnable modules at the repository root (`inventory_env.py`, `config.py`,
`train_qlearning.py`, `train_dqn.py`, `train_ppo.py`, `evaluate.py`, `compare.py`).

## What the notebook contains
- Shared configuration: seeds, budget, discount factor, observation/reward scaling.
- The inventory-management environment plus a training-only scaling wrapper.
- Evaluation utilities, baseline policies, and an exact dynamic-programming reference.
- Environment validation and multi-seed comparison utilities.
- Sections for tabular Q-Learning, DQN, and PPO, followed by a comparison section.

## Evaluation protocol
- Evaluation uses 500 episodes with identical evaluation seeds for every algorithm.
- Training uses a separate seed range, so training never sees the evaluation demand sequences.

## Run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/Inventory_RL.ipynb
```
Run sections 1-8 first (setup, baselines, DP reference), then the algorithm sections,
then the comparison section.

## Verify
```bash
python -m pytest tests/ -q
```
