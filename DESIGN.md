# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Fee, seed, alpha, half-life, epsilon | Saved | A resume must use the same settings, and the program checks them. |
| Days trained | Saved | `evaluate` prints it; each session adds its days. |
| Table Q (11 × 11) | Saved | This is what the agent learned. Cells of orders that do not fit are `-inf`, written as `null`. |
| Visit count of each (state, action) | Saved | The step size is `alpha / (1 + visits / half_life)`. Without the counts the next step sizes are wrong. |
| State of the agent's random generator | Saved | Epsilon-greedy uses it. The next random numbers must be the same as in one long run. |
| State of the shop (`get_state()`: stock, day of the episode, demand generator) | Saved | The next demand and the end of the 100-day episode depend on it. |
| Current stock for the next action | Recomputed | It is the stock of the shop (the loop resets the shop at once when an episode ends). |
| Legal-order mask, shop parameters | Recomputed | They follow from the fee. |
| Greedy policy, score | Recomputed by `evaluate` | They follow from Q. |
| Optimum | Recomputed by `evaluate` | Value iteration with my `bellman_backup` is fast and needs only the fee. |

The program is deterministic, so it could save only the fee, the seed and the number of days, and
replay all old days at every start. I do not do this. Replaying costs time that grows with every
session: after many sessions each new run repeats all the old work. It also breaks easily: if
`lab08_core.py`, my learner functions or the numpy random stream change, the replay gives a
different table, and the "memory" is lost without any error. And replay is not remembering; the
lab asks for a program that continues from what it saved.

## 2. Tools and storage

- **Checkpoint format: JSON.** Alternative: `numpy.savez` or `pickle`. JSON is text, I can open and
  read it, and Python writes floats with `repr`, which reads back to the same bits. The generator
  states from numpy are plain dicts, so they go into JSON directly. `pickle` can run code when it is
  loaded, so a damaged or foreign file is a risk. The file has a format name, a version number and a
  SHA-256 of the data, so a truncated or edited file is found.
- **Command line library: `argparse`.** Alternative: `click` or `typer`. `argparse` is in the
  standard library, so there is one dependency less. It also gives sub-commands, `--help` and a
  short error with exit code 2 for bad arguments, without a traceback.
- **Test tool: `pytest`.** Alternative: `unittest`. Tests are short functions with plain `assert`,
  and `parametrize` and `tmp_path` make the many resume and error cases easy to write.
- **Dependency pinning: `requirements.txt` with `==` versions.** Alternative: `uv` with `uv.lock`.
  `pip` and `venv` come with Python, so a stranger needs nothing new. The file pins numpy, pytest and
  pytest's own dependencies (made with `uv pip compile` for Python 3.12).
- **CI: GitHub Actions.** Alternative: GitLab CI. The repository is on GitHub, so Actions needs no
  extra account. It runs the tests on Ubuntu and Windows with Python 3.12, and then trains, resumes
  and evaluates from the command line.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint file does not exist | Message "checkpoint not found", exit 1 | `test_checkpoint.py::test_missing_file`, `test_cli.py::test_missing_checkpoint` |
| Checkpoint cut short (truncated) | Message "damaged", exit 1, `--out` not written | `test_checkpoint.py::test_truncated_file`, `test_cli.py::test_damaged_checkpoint_leaves_out_alone` |
| Checkpoint edited (checksum differs) | Message "checksum does not match", exit 1 | `test_checkpoint.py::test_edited_file` |
| Not JSON at all | Message "damaged or not JSON", exit 1 | `test_cli.py::test_not_json` |
| Unknown format version | Message names the version, exit 1 | `test_checkpoint.py::test_unknown_version`, `test_cli.py::test_wrong_version` |
| Argument missing or out of range | argparse prints usage and the bad argument, exit 2 | `test_cli.py::test_bad_arguments` |
| Resume with other fee, seed, alpha, half-life or epsilon | Message names the argument, exit 1 | `test_cli.py::test_resume_mismatch` |
| Cannot write `--out` (e.g. folder does not exist) | Message "cannot write file", exit 1 | not tested |
| Crash while writing | The file is written to `<out>.tmp` and renamed at the end, so `--out` is never half-written | not tested |

A failure the program does **not** handle: someone edits the checkpoint and also writes a new
correct SHA-256. The program then loads it as a good file. To handle this, the checksum would need
a secret key (an HMAC), so that only the program can make a valid file.

## 4. AI-use declaration

I used Claude (Anthropic). Claude explained the assignment and the parts of lab08_core.py that matter for resuming, and it wrote the code of shoplearn/training.py, shoplearn/checkpoint.py, shoplearn/cli.py and shoplearn/__main__.py, the tests in tests/, pytest.ini and the CI workflow. I did the rest myself: I ran every check and command on my own computer (the Lab 07 checks, Trainer against run_q_learning, 1234 + 1766 days against 3000 days, the error cases, 34 tests), I made the commits, the branch and the pull request, and I checked that CI passes. I also checked that every number in them comes from the output of python -m shoplearn on my computer.
