"""Training, evaluation and comparison, without any file or command-line code."""

import hashlib
from dataclasses import dataclass

import numpy as np

from lab08_core import (InventoryEnv, ShopParams, compare_strategies, greedy_policy, legal_mask,
                        run_value_iteration, score_policy)
from shoplearn import GAMMA, learners


@dataclass(frozen=True)
class Settings:
    """The settings of one training run. They never change between sessions."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2


@dataclass
class Trainer:
    """Everything the learner needs to continue: the table, the counts and both random streams.

    The current stock is not stored here: it is always the stock of ``env``, because the
    training loop resets the shop at once when a 100-day episode ends.
    """

    settings: Settings
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    agent_rng: np.random.Generator
    env: InventoryEnv


def shop(fee):
    """The Lab 07 shop with the given delivery fee."""
    return ShopParams(order_fixed_cost=fee)


def new_trainer(settings):
    """A trainer at day 0, set up exactly as ``run_q_learning`` sets up its loop."""
    params = shop(settings.fee)
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    env.reset(seed=env_seed)
    return Trainer(settings, 0, q, visits, agent_rng, env)


def train(trainer, days):
    """Continue training for ``days`` more days. Same loop as ``run_q_learning``."""
    s = trainer.settings
    mask = legal_mask(trainer.env.params)
    q, visits, rng, env = trainer.q, trainer.visits, trainer.agent_rng, trainer.env
    state = env.get_state()["stock"]
    for _ in range(days):
        action = int(learners.epsilon_greedy(q, state, s.epsilon, mask, rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[state, action] / s.half_life)
        visits[state, action] += 1
        learners.q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # seed=None keeps the demand stream going
    trainer.days_trained += days


def q_sha256(q):
    """The fingerprint of the table, as the assignment defines it."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(trainer):
    """Score the greedy policy of the table against value iteration."""
    params = trainer.env.params
    mask = legal_mask(params)
    policy = greedy_policy(trainer.q, mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, learners.bellman_backup).score
    s = trainer.settings
    return {
        "days_trained": trainer.days_trained,
        "fee": s.fee,
        "seed": s.seed,
        "alpha": s.alpha,
        "half_life": "inf" if s.half_life == float("inf") else s.half_life,
        "epsilon": s.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(trainer.q),
    }


def compare(fee, days, n_seeds):
    """The three routes of Lab 07 on one shop, as plain data."""
    result = compare_strategies(shop(fee), GAMMA, backup=learners.bellman_backup,
                                choose_action=learners.epsilon_greedy,
                                update=learners.q_update, q_steps=days,
                                seeds=tuple(range(n_seeds)))
    routes = [{"route": r["route"], "runs": r["runs"], "regret_mean": r["regret_mean"],
               "score_sd": r["score_sd"]} for r in result.rows()]
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": result.optimum,
            "routes": routes}
