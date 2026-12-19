#!/usr/bin/env python3
"""Launch Double DQN training from a YAML configuration."""

import argparse
from inspect import signature
from pathlib import Path

import yaml

from spinglass.reinforcement_learning import train_double_dqn

if __package__:
    from .plot_training import PLOT_METRICS, get_plot_settings, plot_training_curves
else:
    from plot_training import PLOT_METRICS, get_plot_settings, plot_training_curves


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
    plot_flags = {name: kwargs.pop(name, 0) for name in PLOT_METRICS}
    plot_flags["train_loss_smoothing"] = kwargs.pop("train_loss_smoothing", 0.0)
    try:
        get_plot_settings(plot_flags)
    except ValueError as error:
        parser.error(str(error))
    try:
        signature(train_double_dqn).bind(**kwargs)
    except TypeError as error:
        parser.error(f"{args.config}: {error}")

    train_double_dqn(**kwargs)
    plot_training_curves(dict(train_dir=kwargs["train_dir"], **plot_flags))


if __name__ == "__main__":
    main()
