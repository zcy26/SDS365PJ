#!/usr/bin/env python3
"""Launch Double DQN training from a YAML configuration."""

import argparse
from inspect import signature
from pathlib import Path

import yaml

from spinglass.reinforcement_learning import train_double_dqn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="YAML file with train_double_dqn keyword arguments")
    args = parser.parse_args()

    try:
        with args.config.open(encoding="utf-8") as config_file:
            kwargs = yaml.safe_load(config_file)
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        parser.error(f"{args.config}: {error}")

    if not isinstance(kwargs, dict) or any(not isinstance(key, str) for key in kwargs):
        parser.error(f"{args.config} must contain a YAML mapping with string keys")
    try:
        signature(train_double_dqn).bind(**kwargs)
    except TypeError as error:
        parser.error(f"{args.config}: {error}")

    train_double_dqn(**kwargs)


if __name__ == "__main__":
    main()
