"""Render the report's energy curves with each RL stopping threshold marked."""

import contextlib
import io
import json

import numpy as np
import yaml
from matplotlib import rc_context, rcParamsDefault
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from make_exploration_figures import ADVANCED, COLORS, REPORT, SCHEDULES, STYLES, paired_differences
from experiments.test_policy import evaluate_policy, rl_stopping_flip_95


def evaluate_samples(case_dir):
    """Evaluate a saved checkpoint on the seeds in its test configuration."""
    config = yaml.safe_load((case_dir / "test_policy.yaml").read_text())
    options = {
        key: value
        for key, value in config.items()
        if not key.startswith("plot_") and key not in ("output", "num_samples")
    }
    for key in ("checkpoint", "ising_model"):
        options[key] = str(case_dir / options[key])
    with contextlib.redirect_stderr(io.StringIO()):
        return [
            evaluate_policy(**(options | {"lattice_seed": config["lattice_seed"] + i}))
            for i in range(config["num_samples"])
        ]


def energy_curve_data(cases, *, best_so_far, normalized=False):
    """Yield the mean, band and stopping marker data for each plotted case."""
    common_points = max(len(history) for _, samples, _ in cases for pair in samples for history in pair)
    for label, samples, scale in cases:
        points = max(len(history) for pair in samples for history in pair) if normalized else common_points
        x = np.arange(points) / scale
        differences = paired_differences(samples, points, best_so_far=best_so_far) / scale
        mean = differences.mean(axis=0)
        se = differences.std(axis=0, ddof=1) / np.sqrt(len(samples))
        yield label, x, mean, se, rl_stopping_flip_95(samples)


def plot_curves(cases, output, *, best_so_far, normalized=False, legend_loc="upper right"):
    curves = energy_curve_data(cases, best_so_far=best_so_far, normalized=normalized)
    figure = Figure(figsize=(7.5, 4.25), layout="constrained")
    axis = figure.subplots()
    for (label, x, mean, se, flip), color, style in zip(curves, COLORS, STYLES):
        threshold = f"{x[flip]:.3f}" if normalized else str(flip)
        axis.fill_between(x, mean - se, mean + se, color=color, alpha=0.12, linewidth=0)
        axis.plot(
            x, mean, color=color, linestyle=style, linewidth=1.9,
            marker="o", markevery=[flip], markersize=7.5, markeredgecolor="white",
            markeredgewidth=0.8, label=f"{label} · {threshold}",
        )
        print(f"{output.stem}: {label}, t95={flip}, final mean={mean[-1]:.6f}", flush=True)

    metric = "Best-so-far" if best_so_far else "Current"
    axis.axhline(0, color="0.45", linestyle="--", linewidth=0.9)
    axis.set(
        title=f"{metric} energy difference",
        xlabel="Flips per spin" if normalized else "Number of spin flips",
        ylabel="Mean RL minus greedy energy" + (" per spin" if normalized else ""),
    )
    if not normalized:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="0.9")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        title="95% RL ending flip" + (" per spin" if normalized else ""),
        loc=legend_loc, fontsize=11.5, title_fontsize=11.5,
    )
    figure.savefig(output)


def plot_comparison(cases, study, *, legend_loc="upper right"):
    for best, name in ((True, "best_so_far_difference"), (False, "current_difference")):
        plot_curves(
            cases, REPORT / "figures" / study / f"{name}_stopping.pdf",
            best_so_far=best, legend_loc=legend_loc,
        )


def main():
    defaults = {
        key: value
        for key, value in rcParamsDefault.items()
        if key.startswith("font.") or key == "text.usetex"
    }
    with rc_context(defaults | {"pdf.fonttype": 42}):
        transfer = []
        for size in (8, 12, 16, 20, 24):
            path = ADVANCED / "HighDim_pred" / f"size_{size}_max_flip_{size**2}" / "energy_histories.json"
            transfer.append((f"$L={size}$", json.loads(path.read_text())["histories"], size**2))
        plot_curves(transfer, REPORT / "figures/transfer/normalized_curves_stopping.pdf",
                    best_so_far=True, normalized=True)
        plot_curves([("Baseline", transfer[0][1], 1)],
                    REPORT / "figures/baseline/best_so_far_difference_stopping.pdf", best_so_far=True)

        exploration = []
        for schedule in SCHEDULES:
            path = ADVANCED / "Exploration" / f"epsilon_{schedule}" / "energy_histories.json"
            samples = [(sample["rl"], sample["greedy"]) for sample in json.loads(path.read_text())]
            label = "$" + schedule.replace("_to_", r"\to ") + "$"
            exploration.append((label, samples, 1))
        plot_comparison(exploration, "exploration")

        for folder, prefix, values, symbol, study in (
            ("Num_layers", "num_layers", (2, 3, 5, 7), "K", "depth"),
            ("Embed_dim", "embedding_dim", (8, 16, 32, 64, 96), "d", "embedding"),
        ):
            cases = []
            for value in values:
                print(f"Evaluating {prefix}={value}", flush=True)
                cases.append((f"${symbol}={value}$",
                              evaluate_samples(ADVANCED / folder / f"{prefix}_{value}"), 1))
            plot_comparison(cases, study)


if __name__ == "__main__":
    main()
