"""The program as a stranger runs it: python -m shoplearn ..."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # paths with non-Latin letters on Windows
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf-8", env=env)


def evaluate(path):
    result = run("evaluate", path)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_train_resume_evaluate(tmp_path):
    one, two = tmp_path / "one.json", tmp_path / "two.json"
    assert run("train", "--fee", 200, "--days", 700, "--seed", 3, "--out", one).returncode == 0
    assert run("train", "--fee", 200, "--days", 300, "--seed", 3, "--out", two).returncode == 0
    assert run("train", "--fee", 200, "--days", 400, "--seed", 3,
               "--resume", two, "--out", two).returncode == 0
    a, b = evaluate(one), evaluate(two)
    assert a == b
    assert a["days_trained"] == 700
    for key in ("fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"):
        assert key in a


def test_compare(tmp_path):
    result = run("compare", "--fee", 200, "--days", 500, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["n_seeds"] == 2 and out["days"] == 500 and out["fee"] == 200
    names = [r["route"] for r in out["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for r in out["routes"]:
        assert {"runs", "regret_mean", "score_sd"} <= r.keys()


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "saved.json"
    assert run("train", "--fee", 200, "--days", 50, "--seed", 1, "--out", path).returncode == 0
    return path


def check_fails(result, out, word):
    assert result.returncode != 0
    assert word in result.stderr
    assert "Traceback" not in result.stderr
    assert not out.exists()


@pytest.mark.parametrize("args, word", [
    (["--days", 10, "--seed", 1], "--fee"),                        # missing argument
    (["--fee", -1, "--days", 10, "--seed", 1], "--fee"),
    (["--fee", 200, "--days", 0, "--seed", 1], "--days"),
    (["--fee", 200, "--days", 10, "--seed", -3], "--seed"),
    (["--fee", 200, "--days", 10, "--seed", 1, "--alpha", 0], "--alpha"),
    (["--fee", 200, "--days", 10, "--seed", 1, "--alpha", 1.5], "--alpha"),
    (["--fee", 200, "--days", 10, "--seed", 1, "--half-life", 0], "--half-life"),
    (["--fee", 200, "--days", 10, "--seed", 1, "--epsilon", 1.1], "--epsilon"),
    (["--fee", 2.5, "--days", 10, "--seed", 1], "--fee"),
])
def test_bad_arguments(tmp_path, args, word):
    out = tmp_path / "out.json"
    check_fails(run("train", *args, "--out", out), out, word)


@pytest.mark.parametrize("extra, word", [
    (["--fee", 100, "--seed", 1], "--fee"),
    (["--fee", 200, "--seed", 2], "--seed"),
    (["--fee", 200, "--seed", 1, "--alpha", 0.3], "--alpha"),
    (["--fee", 200, "--seed", 1, "--half-life", "inf"], "--half-life"),
    (["--fee", 200, "--seed", 1, "--epsilon", 0.1], "--epsilon"),
    (["--seed", 1], "--fee"),                                      # fee must still be given
])
def test_resume_mismatch(tmp_path, saved, extra, word):
    out = tmp_path / "out.json"
    check_fails(run("train", "--days", 10, "--resume", saved, *extra, "--out", out), out, word)


def test_resume_with_matching_optional_settings(tmp_path, saved):
    out = tmp_path / "out.json"
    result = run("train", "--fee", 200, "--seed", 1, "--days", 10, "--alpha", 0.5,
                 "--half-life", 50, "--epsilon", 0.2, "--resume", saved, "--out", out)
    assert result.returncode == 0, result.stderr
    assert evaluate(out)["days_trained"] == 60


def test_missing_checkpoint(tmp_path):
    out = tmp_path / "out.json"
    result = run("train", "--fee", 200, "--seed", 1, "--days", 10,
                 "--resume", tmp_path / "nothing.json", "--out", out)
    check_fails(result, out, "not found")
    assert run("evaluate", tmp_path / "nothing.json").returncode != 0


def test_damaged_checkpoint_leaves_out_alone(tmp_path, saved):
    text = saved.read_text()
    saved.write_text(text[:-40])
    result = run("train", "--fee", 200, "--seed", 1, "--days", 10, "--resume", saved,
                 "--out", saved)
    assert result.returncode != 0 and "damaged" in result.stderr
    assert "Traceback" not in result.stderr
    assert saved.read_text() == text[:-40]      # not overwritten


def test_wrong_version(tmp_path, saved):
    content = json.loads(saved.read_text())
    content["version"] = 2
    saved.write_text(json.dumps(content))
    result = run("evaluate", saved)
    assert result.returncode != 0 and "version" in result.stderr
    assert "Traceback" not in result.stderr


def test_not_json(tmp_path):
    path = tmp_path / "junk.json"
    path.write_bytes(b"\x00\xff not a checkpoint")
    result = run("evaluate", path)
    assert result.returncode != 0 and "Traceback" not in result.stderr
