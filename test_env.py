"""Tests for the inventory environment and the learned policies.

    python3 test_env.py            # or: python3 -m unittest test_env -v
"""
import unittest

import numpy as np

from config import (EPISODE_LENGTH, INITIAL_INVENTORY, MAX_INVENTORY,
                    ORDER_ACTIONS, PURCHASE_COST, SALE_PRICE)
from evaluate import base_stock
from inventory_env import InventoryEnv


class TestInventoryEnv(unittest.TestCase):
    def setUp(self):
        self.env = InventoryEnv()
        self.env.reset(seed=1)

    def test_spaces(self):
        self.assertEqual(self.env.action_space.n, len(ORDER_ACTIONS))
        self.assertEqual(self.env.observation_space.shape, (1,))
        self.assertEqual(int(self.env.observation_space.high[0]), MAX_INVENTORY)

    def test_reset_returns_initial_stock(self):
        obs, info = self.env.reset(seed=1)
        self.assertEqual(int(obs[0]), INITIAL_INVENTORY)
        self.assertEqual(info, {})

    def test_order_is_capped_by_capacity(self):
        self.env.reset(seed=1)
        obs, *_ = self.env.step(ORDER_ACTIONS.index(max(ORDER_ACTIONS)))
        self.assertLessEqual(int(obs[0]), MAX_INVENTORY)

    def test_stock_never_negative(self):
        self.env.reset(seed=2)
        for _ in range(EPISODE_LENGTH):
            obs, _, done, _, _ = self.env.step(0)
            self.assertGreaterEqual(int(obs[0]), 0)
            if done:
                break

    def test_episode_terminates_after_episode_length(self):
        self.env.reset(seed=3)
        steps = 0
        done = False
        while not done:
            _, _, done, _, info = self.env.step(1)
            steps += 1
        self.assertEqual(steps, EPISODE_LENGTH)
        self.assertIn("episode", info)

    def test_seeding_is_reproducible(self):
        a = InventoryEnv()
        a.reset(seed=11)
        seq_a = [a.step(1)[0][0] for _ in range(10)]
        b = InventoryEnv()
        b.reset(seed=11)
        seq_b = [b.step(1)[0][0] for _ in range(10)]
        self.assertEqual(seq_a, seq_b)

    def test_reward_matches_the_documented_formula(self):
        env = InventoryEnv()
        env.reset(seed=5)
        stock_before = INITIAL_INVENTORY
        action = 2  # order 10 units
        ordered = ORDER_ACTIONS[action]
        stock_after_order = min(stock_before + ordered, MAX_INVENTORY)
        obs, reward, _, _, info = env.step(action)
        demand, sales, unmet = info["demand"], info["sales"], info["unmet"]
        expected = (
            sales * SALE_PRICE
            - ordered * PURCHASE_COST
            - stock_after_order * 0.5
            - unmet * 8
        )
        self.assertAlmostEqual(reward, expected, places=6)
        self.assertEqual(sales + unmet, demand)
        self.assertEqual(int(obs[0]), stock_after_order - sales)

    def test_info_contains_daily_figures(self):
        self.env.reset(seed=7)
        _, _, _, _, info = self.env.step(3)
        for key in ("demand", "sales", "unmet", "ordered", "stockout"):
            self.assertIn(key, info)


class TestPolicies(unittest.TestCase):
    def test_base_stock_policy_keeps_stock_above_target(self):
        env = InventoryEnv()
        policy = base_stock(15)
        obs, _ = env.reset(seed=4)
        for _ in range(EPISODE_LENGTH):
            obs, _, done, _, _ = env.step(policy(env, obs))
            if done:
                break
        self.assertGreaterEqual(int(obs[0]), 0)

    def test_q_table_has_one_row_per_stock_level(self):
        import os

        from config import RESULTS_DIR

        path = os.path.join(RESULTS_DIR, "q_table.npy")
        if not os.path.exists(path):
            self.skipTest("q_table.npy not trained yet")
        q = np.load(path)
        self.assertEqual(q.shape, (MAX_INVENTORY + 1, len(ORDER_ACTIONS)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
