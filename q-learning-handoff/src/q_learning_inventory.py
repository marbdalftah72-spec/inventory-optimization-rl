"""Supplementary tabular Q-learning for a single-item inventory problem.

State: current inventory level (0..capacity).
Action: order quantity chosen from a fixed set.
Demand each period is Poisson; unmet demand is lost. Reward is sales
revenue minus ordering, holding, and lost-sales costs.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class InventoryConfig:
    capacity: int = 100
    order_quantities: tuple = (0, 5, 10, 15, 20)
    demand_rate: float = 10.0
    price: float = 50.0
    order_cost: float = 20.0
    holding_cost: float = 1.0
    lost_sale_cost: float = 10.0
    horizon: int = 100

class InventoryEnv:
    def __init__(self, config: InventoryConfig | None = None, seed: int = 0):
        self.config = config or InventoryConfig()
        self.rng = np.random.default_rng(seed)
        self.state = 0
        self.t = 0

    def reset(self, state: int = 0) -> int:
        self.state = int(np.clip(state, 0, self.config.capacity))
        self.t = 0
        return self.state

    def step(self, action_index: int):
        cfg = self.config
        order = cfg.order_quantities[action_index]
        available = min(cfg.capacity, self.state + order)
        demand = int(self.rng.poisson(cfg.demand_rate))
        sold = min(available, demand)
        lost = demand - sold
        next_state = available - sold
        reward = (cfg.price * sold - cfg.order_cost * order
                  - cfg.holding_cost * next_state - cfg.lost_sale_cost * lost)
        self.state, self.t = next_state, self.t + 1
        return next_state, float(reward), self.t >= cfg.horizon

def train_q_learning(episodes: int = 2000, alpha: float = 0.1,
                     gamma: float = 0.99, epsilon: float = 0.1,
                     seed: int = 0, config: InventoryConfig | None = None):
    cfg = config or InventoryConfig()
    env = InventoryEnv(cfg, seed=seed)
    rng = np.random.default_rng(seed)
    q = np.zeros((cfg.capacity + 1, len(cfg.order_quantities)))
    for _ in range(episodes):
        state = env.reset(int(rng.integers(0, cfg.capacity + 1)))
        done = False
        while not done:
            if rng.random() < epsilon:
                action = int(rng.integers(len(cfg.order_quantities)))
            else:
                action = int(np.argmax(q[state]))
            next_state, reward, done = env.step(action)
            target = reward if done else reward + gamma * float(np.max(q[next_state]))
            q[state, action] += alpha * (target - q[state, action])
            state = next_state
    return q

if __name__ == "__main__":
    table = train_q_learning(episodes=200)
    print("Q-table shape:", table.shape)
    print("Best action at inventory 0:", int(np.argmax(table[0])))
