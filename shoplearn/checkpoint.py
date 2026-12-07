"""Saving a trainer to a JSON file and reading it back.

The file is plain JSON:

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "...", "data": {...}}

``sha256`` is the hash of ``data`` written with sorted keys, so a file that was cut short or
edited by hand is noticed. Python writes floats in JSON with ``repr``, which reads back to the
same bits, so a saved table comes back exactly. ``-inf`` (an order that does not fit) is
written as ``null``.
"""

import hashlib
import json
import os

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn.training import Settings, Trainer, shop

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """The checkpoint is missing, damaged or of a format version this code does not read."""


def _digest(data):
    text = json.dumps(data, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def to_data(trainer):
    """The trainer as plain JSON values."""
    s = trainer.settings
    mask = legal_mask(trainer.env.params)
    q = [[float(trainer.q[i, j]) if mask[i, j] else None for j in range(mask.shape[1])]
         for i in range(mask.shape[0])]
    return {
        "settings": {
            "fee": s.fee, "seed": s.seed, "alpha": s.alpha, "epsilon": s.epsilon,
            "half_life": "inf" if s.half_life == float("inf") else s.half_life,
        },
        "days_trained": trainer.days_trained,
        "q": q,
        "visits": [[int(x) for x in row] for row in trainer.visits],
        "agent_rng": trainer.agent_rng.bit_generator.state,
        "env": trainer.env.get_state(),
    }


def from_data(data):
    """Rebuild a trainer from ``to_data``. Raises ``CheckpointError`` if anything is wrong."""
    try:
        st = data["settings"]
        half_life = float("inf") if st["half_life"] == "inf" else float(st["half_life"])
        settings = Settings(fee=int(st["fee"]), seed=int(st["seed"]), alpha=float(st["alpha"]),
                            half_life=half_life, epsilon=float(st["epsilon"]))
        params = shop(settings.fee)
        mask = legal_mask(params)

        q = np.array([[-np.inf if x is None else float(x) for x in row] for row in data["q"]])
        if q.shape != mask.shape or not np.isfinite(q[mask]).all() or np.isfinite(q[~mask]).any():
            raise ValueError("the table q has the wrong shape or wrong empty cells")
        visits = np.array(data["visits"], dtype=float)
        if visits.shape != mask.shape or (visits < 0).any():
            raise ValueError("the visit counts have the wrong shape")

        days_trained = int(data["days_trained"])
        if days_trained < 1:
            raise ValueError("days_trained must be at least 1")

        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = data["agent_rng"]
        env = InventoryEnv(params)
        env.set_state(data["env"])
        if env.get_state()["stock"] is None:
            raise ValueError("the shop was never started")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint is damaged ({exc})") from exc
    return Trainer(settings, days_trained, q, visits, agent_rng, env)


def save(trainer, path):
    """Write the checkpoint. A temporary file is renamed at the end, so ``path`` is either
    the complete new file or untouched."""
    data = to_data(trainer)
    content = {"format": FORMAT, "version": VERSION, "sha256": _digest(data), "data": data}
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(content, f, allow_nan=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load(path):
    """Read a checkpoint written by ``save``."""
    try:
        with open(path, encoding="utf-8") as f:
            content = json.load(f)
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: file is damaged or not JSON") from exc

    if not isinstance(content, dict) or content.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    if content.get("version") != VERSION:
        raise CheckpointError(f"{path} has format version {content.get('version')!r}; "
                              f"this program reads version {VERSION} only")
    data = content.get("data")
    try:
        ok = content.get("sha256") == _digest(data)
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise CheckpointError(f"checkpoint {path} is damaged (checksum does not match)")
    return from_data(data)
