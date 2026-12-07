"""Gymnasium environment for the warehouse inventory-management problem.

The agent decides, every day, how many units to order. Demand is Poisson
distributed. Orders arrive immediately (zero lead time) and are capped by the
warehouse capacity, so the state is the stock level on hand.

Reward per day:
    sales * SALE_PRICE - ordered * PURCHASE_COST
    - stock_on_hand * HOLDING_COST - unmet * STOCKOUT_PENALTY
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import (
    DEMAND_LAMBDA,
    EPISODE_LENGTH,
    HOLDING_COST,
    INITIAL_INVENTORY,
    MAX_INVENTORY,
    ORDER_ACTIONS,
    PURCHASE_COST,
    SALE_PRICE,
    SEED,
    STOCKOUT_PENALTY,
)


class InventoryEnv(gym.Env):
    """Single-echelon inventory control with capacity and lost sales.

    Observation: ``Box(1,)`` holding the stock level on hand.
    Action: ``Discrete(len(ORDER_ACTIONS))``, an index into ``ORDER_ACTIONS``.
    """

    metadata = {"render_modes": []}

    def __init__(self, demand_lambda: float = DEMAND_LAMBDA,
                 episode_length: int = EPISODE_LENGTH):
        super().__init__()
        self.demand_lambda = demand_lambda
        self.episode_length = episode_length
        self.observation_space = spaces.Box(
            low=0, high=MAX_INVENTORY, shape=(1,), dtype=np.int32
        )
        self.action_space = spaces.Discrete(len(ORDER_ACTIONS))
        self.current_inventory = INITIAL_INVENTORY
        self.current_step = 0
        self.stockout_rates = []
        self.inventory_levels = []

    # -- gym API ------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_inventory = INITIAL_INVENTORY
        self.current_step = 0
        self.stockout_rates = []
        self.inventory_levels = []
        return np.array([self.current_inventory], dtype=np.int32), {}

    def step(self, action):
        order_qty = ORDER_ACTIONS[int(action)]

        # Orders arrive immediately and are capped by warehouse capacity.
        self.current_inventory = min(self.current_inventory + order_qty, MAX_INVENTORY)

        demand = int(self.np_random.poisson(self.demand_lambda))
        sales = min(self.current_inventory, demand)
        unmet = demand - sales

        reward = (
            sales * SALE_PRICE
            - order_qty * PURCHASE_COST
            - self.current_inventory * HOLDING_COST
            - unmet * STOCKOUT_PENALTY
        )

        self.current_inventory -= sales
        self.current_step += 1

        stockout_rate = unmet / demand if demand > 0 else 0.0
        self.stockout_rates.append(stockout_rate)
        self.inventory_levels.append(self.current_inventory)

        terminated = self.current_step >= self.episode_length
        info = {
            "demand": demand,
            "sales": sales,
            "unmet": unmet,
            "ordered": order_qty,
            "stockout": unmet > 0,
        }
        if terminated:
            info["episode"] = {
                "stockout_rate": float(np.mean(self.stockout_rates)),
                "avg_inventory": float(np.mean(self.inventory_levels)),
            }
        return (
            np.array([self.current_inventory], dtype=np.int32),
            float(reward),
            terminated,
            False,
            info,
        )

    def render(self):
        return f"day {self.current_step:2d}  stock {self.current_inventory:3d}"

    def close(self):
        pass


def make_env(seed: int = SEED) -> InventoryEnv:
    """Fresh environment seeded deterministically."""
    env = InventoryEnv()
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env
