#!/usr/bin/env python3
"""Proximal Policy Optimisation on the inventory environment, in plain NumPy.

The policy is a softmax over the six order sizes, linear in three features of
the stock level (1, x, x^2); the critic is linear in the same features. The
implementation follows the clipped-surrogate objective from Schulman et al.
(2017) with generalised advantage estimation.

    python3 train_ppo.py --steps 200000
"""
import argparse
import csv
import os

import numpy as np

from config import MAX_INVENTORY, ORDER_ACTIONS, RESULTS_DIR, SEED
from evaluate import evaluate_policy
from inventory_env import InventoryEnv

GAMMA = 0.95
LAMBDA = 0.95
CLIP = 0.2
ENTROPY_COEF = 0.01
POLICY_LR = 3e-3
VALUE_LR = 1e-2
ROLLOUT = 4096
EPOCHS = 10
MINIBATCH = 256
REWARD_SCALE = 0.1


def features(stock: int) -> np.ndarray:
    x = stock / MAX_INVENTORY
    return np.array([1.0, x, x * x])


def softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Adam:
    def __init__(self, shape, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.t = 0

    def step(self, param, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad * grad
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        return param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train(steps=200_000, seed=SEED, verbose=True):
    env = InventoryEnv()
    rng = np.random.default_rng(seed)
    n_actions = len(ORDER_ACTIONS)
    n_feat = 3
    w_policy = np.zeros((n_feat, n_actions))
    w_value = np.zeros(n_feat)
    opt_p = Adam(w_policy.shape, POLICY_LR)
    opt_v = Adam(w_value.shape, VALUE_LR)

    obs, _ = env.reset(seed=seed)
    curve = []
    episode_reward = 0.0
    total_steps = 0
    iteration = 0

    while total_steps < steps:
        iteration += 1
        phi = np.zeros((ROLLOUT, n_feat))
        actions = np.zeros(ROLLOUT, dtype=int)
        logps = np.zeros(ROLLOUT)
        rewards = np.zeros(ROLLOUT)
        values = np.zeros(ROLLOUT)
        dones = np.zeros(ROLLOUT)

        for t in range(ROLLOUT):
            f = features(int(obs[0]))
            probs = softmax(f @ w_policy)
            a = int(rng.choice(n_actions, p=probs))
            logp = float(np.log(probs[a] + 1e-12))
            obs, reward, done, _, _ = env.step(a)
            phi[t] = f
            actions[t] = a
            logps[t] = logp
            rewards[t] = reward * REWARD_SCALE
            values[t] = float(f @ w_value)
            dones[t] = float(done)
            episode_reward += reward
            if done:
                curve.append(episode_reward)
                episode_reward = 0.0
                obs, _ = env.reset(seed=seed + len(curve))

        total_steps += ROLLOUT

        # Generalised advantage estimation, bootstrapped with the current critic.
        next_value = float(features(int(obs[0])) @ w_value)
        adv = np.zeros(ROLLOUT)
        last = 0.0
        for t in reversed(range(ROLLOUT)):
            nonterminal = 1.0 - dones[t]
            next_v = next_value if t == ROLLOUT - 1 else values[t + 1]
            delta = rewards[t] + GAMMA * nonterminal * next_v - values[t]
            last = delta + GAMMA * LAMBDA * nonterminal * last
            adv[t] = last
        returns = adv + values
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        # PPO epochs over shuffled minibatches.
        for _ in range(EPOCHS):
            order = rng.permutation(ROLLOUT)
            for start in range(0, ROLLOUT, MINIBATCH):
                idx = order[start:start + MINIBATCH]
                f = phi[idx]
                a = actions[idx]
                old_logp = logps[idx]
                A = adv_norm[idx]

                logits = f @ w_policy
                probs = softmax(logits)
                logp_all = np.log(probs + 1e-12)
                new_logp = logp_all[np.arange(len(idx)), a]
                ratio = np.exp(new_logp - old_logp)

                surr1 = ratio * A
                surr2 = np.clip(ratio, 1 - CLIP, 1 + CLIP) * A
                active = (surr1 <= surr2).astype(float)   # which branch the min picked

                onehot = np.zeros_like(probs)
                onehot[np.arange(len(idx)), a] = 1.0
                grad_logits = -active[:, None] * (A * ratio)[:, None] * (onehot - probs)

                entropy = -(probs * logp_all).sum(axis=1)
                grad_logits += ENTROPY_COEF * probs * (logp_all + entropy[:, None])

                grad_policy = f.T @ grad_logits / len(idx)
                w_policy = opt_p.step(w_policy, grad_policy)

                v_pred = f @ w_value
                grad_value = f.T @ (v_pred - returns[idx]) / len(idx)
                w_value = opt_v.step(w_value, grad_value)

        if verbose and iteration % 5 == 0:
            recent = np.mean(curve[-50:]) if curve else float("nan")
            print(f"  iteration {iteration:3d}  steps {total_steps:7d}  episodes {len(curve):4d}  "
                  f"mean reward (last 50) {recent:8.1f}")

    return w_policy, w_value, curve


def make_policy(w_policy):
    def policy(env, obs):
        probs = softmax(features(int(obs[0])) @ w_policy)
        return int(np.argmax(probs))   # deterministic at evaluation time

    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200_000)
    args = ap.parse_args()

    print(f"Training PPO for {args.steps} environment steps ...")
    w_policy, w_value, curve = train(args.steps)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(os.path.join(RESULTS_DIR, "ppo_weights.npz"),
             w_policy=w_policy, w_value=w_value)
    with open(os.path.join(RESULTS_DIR, "ppo_curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "episode_reward"])
        for i, r in enumerate(curve):
            w.writerow([i, f"{r:.3f}"])

    print("\nLearned policy (stock level -> most likely order):")
    for stock in range(0, MAX_INVENTORY + 1, 5):
        probs = softmax(features(stock) @ w_policy)
        print(f"  stock {stock:2d} -> order {ORDER_ACTIONS[int(np.argmax(probs))]:2d} "
              f"(p={probs.max():.2f})")

    print("\nEvaluation:")
    evaluate_policy(make_policy(w_policy), "PPO")


if __name__ == "__main__":
    main()
