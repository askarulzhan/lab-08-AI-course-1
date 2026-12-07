"""The part that remembers: save, load, and resume = one long run, bit for bit."""

import json

import numpy as np
import pytest

from shoplearn import checkpoint, learners, training
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings


def trained(settings, days):
    trainer = training.new_trainer(settings)
    training.train(trainer, days)
    return trainer


@pytest.mark.parametrize("a, b", [(1, 1), (99, 1), (100, 1), (100, 100), (37, 263), (1234, 1766)])
def test_resume_equals_one_run(tmp_path, a, b):
    settings = Settings(fee=200, seed=1)
    path = tmp_path / "ckpt.json"
    checkpoint.save(trained(settings, a), path)
    resumed = checkpoint.load(path)
    training.train(resumed, b)
    one_go = trained(settings, a + b)
    assert resumed.q.tobytes() == one_go.q.tobytes()
    assert resumed.days_trained == a + b


def test_three_sessions_with_other_settings(tmp_path):
    settings = Settings(fee=50, seed=9, alpha=0.8, half_life=float("inf"), epsilon=0.4)
    path = tmp_path / "ckpt.json"
    trainer = trained(settings, 150)
    for days in (250, 600):
        checkpoint.save(trainer, path)
        trainer = checkpoint.load(path)
        training.train(trainer, days)
    assert trainer.q.tobytes() == trained(settings, 1000).q.tobytes()
    assert trainer.settings == settings


def test_resume_does_not_replay(tmp_path, monkeypatch):
    path = tmp_path / "ckpt.json"
    checkpoint.save(trained(Settings(fee=200, seed=1), 500), path)
    calls = []
    original = learners.q_update
    monkeypatch.setattr(learners, "q_update", lambda *a: (calls.append(1), original(*a)))
    trainer = checkpoint.load(path)
    training.train(trainer, 30)
    assert len(calls) == 30


def test_round_trip_keeps_everything(tmp_path):
    path = tmp_path / "ckpt.json"
    trainer = trained(Settings(fee=120, seed=4), 333)
    checkpoint.save(trainer, path)
    back = checkpoint.load(path)
    assert back.q.tobytes() == trainer.q.tobytes()
    assert np.array_equal(back.visits, trainer.visits)
    assert back.agent_rng.bit_generator.state == trainer.agent_rng.bit_generator.state
    assert back.env.get_state() == trainer.env.get_state()
    assert back.days_trained == 333


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        checkpoint.load(tmp_path / "nothing.json")


def test_truncated_file(tmp_path):
    path = tmp_path / "ckpt.json"
    checkpoint.save(trained(Settings(fee=200, seed=1), 50), path)
    text = path.read_text()
    path.write_text(text[: len(text) // 2])
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_edited_file(tmp_path):
    path = tmp_path / "ckpt.json"
    checkpoint.save(trained(Settings(fee=200, seed=1), 50), path)
    content = json.loads(path.read_text())
    content["data"]["days_trained"] = 51
    path.write_text(json.dumps(content))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_unknown_version(tmp_path):
    path = tmp_path / "ckpt.json"
    checkpoint.save(trained(Settings(fee=200, seed=1), 50), path)
    content = json.loads(path.read_text())
    content["version"] = 99
    path.write_text(json.dumps(content))
    with pytest.raises(CheckpointError, match="version"):
        checkpoint.load(path)
