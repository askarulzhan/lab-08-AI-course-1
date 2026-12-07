# shoplearn — Lab 08

![tests](https://github.com/askarulzhan/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)

This program trains a Q-learning agent for the one-product shop of Lab 07.
It can stop, save what it learned in a checkpoint file, and continue later in a new session.
The table after "train A days, then resume for B days" is the same, bit for bit,
as the table after "train A + B days in one go".

Discount factor: γ = 0.95. Course: AI, Narxoz University.

## 1. Install (Python 3.12)

```bash
git clone https://github.com/askarulzhan/lab-08-AI-course.git
cd lab-08-AI-course
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

Then install the pinned versions:

```bash
pip install -r requirements.txt
```

## 2. Train, resume, evaluate

Run all commands from the repository root.

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 0 --out shop.ckpt
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume shop.ckpt --out shop.ckpt
python -m shoplearn evaluate shop.ckpt
```

`evaluate` prints one JSON object. With the commands above it is:

```json
{"days_trained": 5000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2, "score": 6006.553309045133, "optimum": 6065.478214693592, "regret": 58.92490564845957, "policy": [5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0], "q_sha256": "d827a1713ca127f0c628249c3efdc8b34938f55c81320946032bae322dd596a2"}
```

`policy[s]` is the order for stock `s`. `regret = optimum - score` (tenge).

Compare the three routes of Lab 07:

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

### Options of `train`

| option | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | file for the new checkpoint | path | required |
| `--resume` | checkpoint to continue from | path | — |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |

With `--resume`, `--fee` and `--seed` must still be given and must match the checkpoint.
`--alpha`, `--half-life`, `--epsilon` may be left out (the saved values are used); if given,
they must match.

### When something is wrong

A missing or damaged checkpoint, an unknown format version, a bad argument or a resume with other
settings: the program prints a short message on standard error, exits with a non-zero code and
does not write `--out`.

## 3. Run the tests

```bash
python -m pytest
```

The same tests run on GitHub Actions on every push (Ubuntu and Windows, Python 3.12).

## 4. Layout

```
lab08_core.py          the shop and the three routes (supplied, unchanged)
shoplearn/learners.py  my three functions from Lab 07
shoplearn/training.py  the training loop, evaluate, compare
shoplearn/checkpoint.py  save and load the checkpoint (JSON)
shoplearn/cli.py       the command line
tests/                 pytest tests
DESIGN.md              design notes
```
