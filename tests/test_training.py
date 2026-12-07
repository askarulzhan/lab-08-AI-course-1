"""The training loop gives the same table as run_q_learning of lab08_core."""

import numpy as np
import pytest

from lab08_core import run_q_learning
from shoplearn import GAMMA, learners, training
from shoplearn.training import Settings


def reference_q(settings, days):
    """The table that run_q_learning builds, caught through the update function it calls."""
    caught = {}

    def update(q, *rest):
        caught["q"] = q
        learners.q_update(q, *rest)

    run_q_learning(training.shop(settings.fee), GAMMA, days, settings.seed,
                   learners.epsilon_greedy, update, settings.alpha, settings.half_life,
                   settings.epsilon)
    return caught["q"]


@pytest.mark.parametrize("settings, days", [
    (Settings(fee=0, seed=0), 1),
    (Settings(fee=200, seed=1), 100),    # exactly one episode
    (Settings(fee=200, seed=1), 101),    # first day of the second episode
    (Settings(fee=150, seed=7), 2500),
    (Settings(fee=300, seed=3, alpha=0.3, half_life=float("inf"), epsilon=0.05), 777),
])
def test_same_table_as_run_q_learning(settings, days):
    trainer = training.new_trainer(settings)
    training.train(trainer, days)
    assert trainer.q.tobytes() == reference_q(settings, days).tobytes()
    assert trainer.days_trained == days


def test_same_input_same_table():
    tables = []
    for _ in range(2):
        trainer = training.new_trainer(Settings(fee=200, seed=5))
        training.train(trainer, 500)
        tables.append(training.q_sha256(trainer.q))
    assert tables[0] == tables[1]


def test_q_sha256_follows_the_definition():
    import hashlib
    q = np.arange(121, dtype=float).reshape(11, 11)
    q[10, 1:] = -np.inf
    expected = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert training.q_sha256(q) == expected


def test_evaluate_fields():
    trainer = training.new_trainer(Settings(fee=200, seed=2))
    training.train(trainer, 1000)
    result = training.evaluate(trainer)
    assert result["days_trained"] == 1000 and result["fee"] == 200 and result["seed"] == 2
    assert len(result["policy"]) == 11
    assert all(0 <= a <= 10 - stock for stock, a in enumerate(result["policy"]))
    assert result["regret"] == pytest.approx(result["optimum"] - result["score"])
    assert result["regret"] >= -1e-6
    assert result["q_sha256"] == training.q_sha256(trainer.q)
