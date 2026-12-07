#!/usr/bin/env python3
"""Deep Q-Network on the inventory environment, written in plain NumPy.

No deep-learning framework is required: the network is a one-hidden-layer MLP
(1 -> 64 -> 6) trained with hand-written backpropagation, an Adam optimiser,
experience replay and a frozen target network.

    python3 train_dqn.py --steps 40000
"""
import argparse
import csv
import os
from collections import deque

import numpy as np

from config import MAX_INVENTORY, ORDER_ACTIONS, RESULTS_DIR, SEED
from evaluate import evaluate_policy
from inventory_env import InventoryEnv

HIDDEN = 64
BATCH = 64
GAMMA = 0.95
LR = 5e-4
REWARD_SCALE = 0.1   # keeps TD targets in a sane range for MSE
BUFFER = 20_000
TARGET_SYNC = 500
EPS_START, EPS_END, EPS_DECAY_STEPS = 1.0, 0.05, 30_000


class MLP:
    """One hidden layer, ReLU, linear output. Adam updates, MSE on one action."""

    def __init__(self, n_in=1, n_hidden=HIDDEN, n_out=len(ORDER_ACTIONS), rng=None):
        rng = rng or np.random.default_rng(0)
        self.w1 = rng.normal(0, np.sqrt(2.0 / n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.w2 = rng.normal(0, np.sqrt(2.0 / n_hidden), size=(n_hidden, n_out))
        self.b2 = np.zeros(n_out)
        self.params = ["w1", "b1", "w2", "b2"]
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    def forward(self, x):
        z1 = x @ self.w1 + self.b1
        h = np.maximum(z1, 0.0)
        q = h @ self.w2 + self.b2
        return q, (x, z1, h)

    def predict(self, x):
        return self.forward(x)[0]

    def backward(self, cache, action, target):
        x, z1, h = cache
        q, _ = self.forward(x)
        batch = x.shape[0]
        dq = np.zeros_like(q)
        idx = np.arange(batch)
        dq[idx, action] = (q[idx, action] - target) / batch
        grads = {
            "w2": h.T @ dq,
            "b2": dq.sum(axis=0),
        }
        dh = dq @ self.w2.T
        dz1 = dh * (z1 > 0)
        grads["w1"] = x.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        return grads

    def adam_step(self, grads, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for p in self.params:
            g = grads[p]
            self.m[p] = beta1 * self.m[p] + (1 - beta1) * g
            self.v[p] = beta2 * self.v[p] + (1 - beta2) * (g * g)
            m_hat = self.m[p] / (1 - beta1 ** self.t)
            v_hat = self.v[p] / (1 - beta2 ** self.t)
            setattr(self, p, getattr(self, p) - lr * m_hat / (np.sqrt(v_hat) + eps))

    def copy_from(self, other):
        for p in self.params:
            setattr(self, p, getattr(other, p).copy())


def encode(stock: int) -> np.ndarray:
    """Scale the stock level into [0, 1] for the network input."""
    return np.array([[stock / MAX_INVENTORY]], dtype=np.float64)


def train(steps=40_000, seed=SEED, verbose=True):
    env = InventoryEnv()
    rng = np.random.default_rng(seed)
    online = MLP(rng=rng)
    target = MLP(rng=np.random.default_rng(seed + 1))
    target.copy_from(online)

    buffer = deque(maxlen=BUFFER)
    obs, _ = env.reset(seed=seed)
    curve = []
    episode_reward = 0.0
    updates = 0
    losses = []

    for step in range(steps):
        eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * step / EPS_DECAY_STEPS)
        stock = int(obs[0])
        if rng.random() < eps:
            action = int(rng.integers(len(ORDER_ACTIONS)))
        else:
            action = int(np.argmax(online.predict(encode(stock))[0]))

        obs, reward, done, _, _ = env.step(action)
        next_stock = int(obs[0])
        buffer.append((stock, action, reward * REWARD_SCALE, next_stock, float(done)))
        episode_reward += reward

        if done:
            curve.append(episode_reward)
            episode_reward = 0.0
            obs, _ = env.reset(seed=seed + len(curve))

        if len(buffer) >= BATCH:
            batch = rng.choice(len(buffer), size=BATCH, replace=False)
            samples = [buffer[i] for i in batch]
            s = np.array([[b[0] / MAX_INVENTORY] for b in samples])
            s2 = np.array([[b[3] / MAX_INVENTORY] for b in samples])
            a = np.array([b[1] for b in samples])
            r = np.array([b[2] for b in samples])
            d = np.array([b[4] for b in samples])

            next_q = target.predict(s2).max(axis=1)
            y = r + GAMMA * (1.0 - d) * next_q

            q, cache = online.forward(s)
            losses.append(float(np.mean((q[np.arange(BATCH), a] - y) ** 2)))
            grads = online.backward(cache, a, y)
            online.adam_step(grads)
            updates += 1
            if updates % TARGET_SYNC == 0:
                target.copy_from(online)

        if verbose and (step + 1) % 10_000 == 0:
            recent = np.mean(curve[-50:]) if curve else float("nan")
            print(f"  step {step + 1:6d}  episodes {len(curve):4d}  epsilon {eps:.2f}  "
                  f"mean reward (last 50) {recent:8.1f}  loss {np.mean(losses[-500:]):8.3f}")

    return online, curve, losses


def make_policy(net):
    return lambda env, obs: int(np.argmax(net.predict(encode(int(obs[0])))[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40_000)
    args = ap.parse_args()

    print(f"Training DQN (NumPy MLP) for {args.steps} environment steps ...")
    net, curve, losses = train(args.steps)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(os.path.join(RESULTS_DIR, "dqn_weights.npz"),
             w1=net.w1, b1=net.b1, w2=net.w2, b2=net.b2)
    with open(os.path.join(RESULTS_DIR, "dqn_curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "episode_reward"])
        for i, r in enumerate(curve):
            w.writerow([i, f"{r:.3f}"])

    print("\nEvaluation:")
    evaluate_policy(make_policy(net), "DQN")


if __name__ == "__main__":
    main()
