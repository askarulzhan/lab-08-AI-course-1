"""The command line: ``python -m shoplearn train | evaluate | compare``."""

import argparse
import json
import math
import sys

from shoplearn import checkpoint, training
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings

DEFAULTS = {"alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}


class SettingsError(Exception):
    """The settings of a resume do not match the checkpoint."""


# Argument types: each one rejects a value outside the allowed range with a short message.

def _int_at_least(low):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
        return value
    return parse


def _float(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def alpha_type(text):
    value = _float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {value}")
    return value


def half_life_type(text):
    value = _float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be > 0 (inf is allowed), got {value}")
    return value


def epsilon_type(text):
    value = _float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {value}")
    return value


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m shoplearn",
                                     description="Q-learning for the Lab 07 shop, with checkpoints.")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train for some days and save a checkpoint")
    t.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    t.add_argument("--days", type=_int_at_least(1), required=True, help="days to train in this run")
    t.add_argument("--seed", type=_int_at_least(0), required=True, help="seed of the run")
    t.add_argument("--out", required=True, help="file to write the checkpoint to")
    t.add_argument("--resume", help="checkpoint to continue from")
    t.add_argument("--alpha", type=alpha_type, help="first step size, default 0.5")
    t.add_argument("--half-life", type=half_life_type, dest="half_life",
                   help="step-size half-life in visits, default 50 (inf allowed)")
    t.add_argument("--epsilon", type=epsilon_type, help="exploration, default 0.2")

    e = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    e.add_argument("file", help="checkpoint file")

    c = sub.add_parser("compare", help="run the three routes of Lab 07")
    c.add_argument("--fee", type=_int_at_least(0), required=True)
    c.add_argument("--days", type=_int_at_least(1), required=True, help="Q-learning days")
    c.add_argument("--n-seeds", type=_int_at_least(2), required=True, dest="n_seeds")
    return parser


def run_train(args):
    if args.resume is None:
        values = {name: DEFAULTS[name] if getattr(args, name) is None else getattr(args, name)
                  for name in DEFAULTS}
        trainer = training.new_trainer(Settings(fee=args.fee, seed=args.seed, **values))
    else:
        trainer = checkpoint.load(args.resume)
        saved = trainer.settings
        given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
                 "half_life": args.half_life, "epsilon": args.epsilon}
        for name, value in given.items():
            if value is not None and value != getattr(saved, name):
                raise SettingsError(f"--{name.replace('_', '-')} {value} does not match the "
                                    f"checkpoint ({getattr(saved, name)})")
    training.train(trainer, args.days)
    checkpoint.save(trainer, args.out)


def main(argv=None):
    args = build_parser().parse_args(argv)  # bad arguments: argparse prints usage, exits with 2
    try:
        if args.command == "train":
            run_train(args)
        elif args.command == "evaluate":
            print(json.dumps(training.evaluate(checkpoint.load(args.file))))
        else:
            print(json.dumps(training.compare(args.fee, args.days, args.n_seeds)))
    except (CheckpointError, SettingsError) as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"shoplearn: error: cannot write file: {exc}", file=sys.stderr)
        return 1
    return 0
