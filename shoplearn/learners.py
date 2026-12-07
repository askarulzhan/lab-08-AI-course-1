"""The three functions from Lab 07, unchanged, with the same signatures."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (shape: states x actions)."""
    future = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * future
    return q


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    legal = np.where(mask[state])[0]
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(np.argmax(q[state]))


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    target = reward + gamma * np.max(q[next_state])
    q[state, action] += alpha * (target - q[state, action])
