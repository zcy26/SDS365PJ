#!/usr/bin/env python3
"""Plot recorded training metrics using the switches in a training YAML file."""

import argparse
from pathlib import Path

import yaml
from matplotlib import rc_context, rcParamsDefault
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


PLOT_METRICS = {
    "plot_train_loss": ("train/loss", "Training TD loss", "Mean squared TD error", "train_loss.png"),
    "plot_validation_loss": (
        "validation/loss", "Validation TD loss", "Mean squared TD error", "validation_loss.png",
    ),
    "plot_validation_energy_gain": (
        "validation/mean_final_energy_gain", "Mean final validation energy gain",
        "Mean initial energy − final energy", "validation_energy_gain.png",
    ),
}


def get_plot_settings(config: dict) -> dict[str, tuple[int, float]]:
    """Parse each plot's flag and optional EMA weight from '1 0.9' or an integer."""
    legacy_smoothing = config.get("train_loss_smoothing", 0.0)
    if type(legacy_smoothing) not in (int, float) or not 0 <= legacy_smoothing < 1:
        raise ValueError("train_loss_smoothing must be a number in [0, 1)")
    settings = {}
    for name in PLOT_METRICS:
        flag = config.get(name, 0)
        smoothing = legacy_smoothing if name == "plot_train_loss" else 0.0
        if isinstance(flag, str):
            parts = flag.split()
            if len(parts) != 2 or parts[0] not in ("0", "1"):
                raise ValueError(f"{name} must be 0, 1, or 'flag smoothing', e.g. '1 0.9'")
            flag, smoothing = int(parts[0]), float(parts[1])
        if type(flag) is not int or flag not in (0, 1):
            raise ValueError(f"{name} must be 0, 1, or 'flag smoothing', e.g. '1 0.9'")
        if not 0 <= smoothing < 1:
            raise ValueError(f"{name} smoothing must be in [0, 1)")
        settings[name] = (flag, smoothing)
    return settings


def exponential_moving_average(values: list[float], weight: float) -> list[float]:
    smoothed = [values[0]]
    for value in values[1:]:
        smoothed.append(weight * smoothed[-1] + (1 - weight) * value)
    return smoothed


def plot_training_curves(config: dict, event_file: Path | None = None) -> None:
    """Save enabled curves from one TensorBoard event file, defaulting to the latest."""
    settings = get_plot_settings(config)
    enabled = [name for name, (flag, _) in settings.items() if flag == 1]
    if not enabled:
        return

    train_dir = Path(config["train_dir"])
    if event_file is None:
        candidates = list(train_dir.glob("events.out.tfevents.*"))
        if not candidates:
            raise ValueError(f"No TensorBoard event files found in {train_dir}")
        event_file = max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))
    events = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    events.Reload()
    print(f"Plotting recorded metrics from {event_file}")
    font_defaults = {
        key: value for key, value in rcParamsDefault.items()
        if key.startswith("font.") or key == "text.usetex"
    }
    train_dir.mkdir(parents=True, exist_ok=True)
    with rc_context(font_defaults):
        for name in enabled:
            _, smoothing = settings[name]
            tag, title, ylabel, filename = PLOT_METRICS[name]
            if tag not in events.Tags()["scalars"]:
                print(f"Skipping {tag}: no recorded data in this run")
                continue
            records = events.Scalars(tag)
            figure = Figure(figsize=(7, 4), layout="constrained")
            axis = figure.subplots()
            steps = [record.step for record in records]
            values = [record.value for record in records]
            if smoothing > 0:
                axis.plot(steps, values, color="#0072B2", alpha=0.2, linewidth=0.8, label="Raw data")
                values = exponential_moving_average(values, smoothing)
            axis.plot(
                steps, values,
                color="#0072B2", linewidth=1.5, marker="o" if len(records) == 1 else None,
                label=f"EMA (weight={smoothing:g})" if smoothing > 0 else None,
            )
            if smoothing > 0:
                axis.legend(loc="upper right")
            axis.set(xlabel="Optimizer steps", ylabel=ylabel, title=title)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="0.9", linewidth=0.8)
            axis.spines[["top", "right"]].set_visible(False)
            output = train_dir / filename
            figure.savefig(output, dpi=150)
            print(f"Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Training YAML; train_dir is relative to the working directory")
    parser.add_argument("--event-file", type=Path, help="Specific TensorBoard event file; default: latest in train_dir")
    args = parser.parse_args()
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Expected a YAML mapping")
        plot_training_curves(config, event_file=args.event_file)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
