#!/usr/bin/env python3
"""Compare current and best-so-far test energies across embedding widths."""

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from matplotlib import rc_context, rcParamsDefault
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from run_study import WIDTHS

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR.parents[2]))

from experiments.test_policy import evaluate_policy, rl_stopping_flip_95


def load_histories(width: int, *, use_saved: bool = False) -> list:
    case_dir = STUDY_DIR / f"embedding_dim_{width}"
    history_path = case_dir / "energy_histories.json"
    if use_saved and history_path.is_file():
        return [(sample["rl"], sample["greedy"]) for sample in json.loads(history_path.read_text())]

    config = yaml.safe_load((case_dir / "test_policy.yaml").read_text())
    num_samples = config.pop("num_samples", 1)
    options = {key: value for key, value in config.items()
               if not key.startswith("plot_") and key != "output"}
    for name in ("checkpoint", "ising_model"):
        options[name] = str(case_dir / options[name])
    if options.get("compare_with") != "greedy":
        raise ValueError(f"Width {width} requires compare_with: greedy")
    with contextlib.redirect_stderr(io.StringIO()):
        return [
            evaluate_policy(**(options | {"lattice_seed": config["lattice_seed"] + sample}))
            for sample in range(num_samples)
        ]


def paired_differences(histories: list, num_points: int, *, best_so_far: bool) -> np.ndarray:
    """Return RL minus greedy energy differences shaped [samples, flip indices]."""
    rl = np.array([np.pad(r, (0, num_points - len(r)), mode="edge") for r, _ in histories])
    greedy = np.array([np.pad(g, (0, num_points - len(g)), mode="edge") for _, g in histories])
    if best_so_far:
        rl = np.minimum.accumulate(rl, axis=1)
        greedy = np.minimum.accumulate(greedy, axis=1)
    return rl - greedy


def plot_comparison(histories: dict, output_dir: Path = STUDY_DIR) -> None:
    # Hold each completed trajectory at its final energy on a shared flip axis.
    num_points = max(len(h) for samples in histories.values() for pair in samples for h in pair)
    flips = np.arange(num_points)
    defaults = {key: value for key, value in rcParamsDefault.items()
                if key.startswith("font.") or key == "text.usetex"}
    with rc_context(defaults):
        for best_so_far, title, filename in (
            (True, "Best-so-far energy difference", "best_so_far_energy_difference.png"),
            (False, "Current energy difference", "current_energy_difference.png"),
        ):
            figure = Figure(figsize=(7.5, 4.5), layout="constrained")
            axis = figure.subplots()
            colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
            styles = ("-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)))
            for width, color, style in zip(WIDTHS, colors, styles):
                differences = paired_differences(histories[width], num_points, best_so_far=best_so_far)
                mean = differences.mean(axis=0)
                stopping_flip = rl_stopping_flip_95(histories[width])
                axis.plot(
                    flips, mean, color=color, linestyle=style, linewidth=2,
                    marker="o", markevery=[stopping_flip], markeredgecolor="white",
                    label=f"Embedding dim. {width} · {stopping_flip}",
                )
                if len(differences) > 1:
                    se = differences.std(axis=0, ddof=1) / np.sqrt(len(differences))
                    axis.fill_between(flips, mean - se, mean + se, color=color, alpha=0.12, linewidth=0)
                print(f"{title}, width {width}: final mean = {mean[-1]:.4f}", flush=True)
            axis.axhline(0, color="0.45", linestyle="--", linewidth=1, label="Equal energy")
            axis.set(
                title=f"{title} by embedding width\nNegative values favor RL • shading: ±1 standard error",
                xlabel="Number of spin flips",
                ylabel=f"Mean {'best-so-far' if best_so_far else 'current'} energy difference (RL − greedy)",
            )
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="0.9")
            axis.spines[["top", "right"]].set_visible(False)
            axis.legend(loc="upper right" if best_so_far else "lower left", fontsize=9,
                        title="95% RL ending flip")
            figure.savefig(output_dir / filename, dpi=180)


def main() -> None:
    histories = {}
    for width in WIDTHS:
        print(f"Evaluating width {width}", flush=True)
        histories[width] = load_histories(width)
    plot_comparison(histories)


if __name__ == "__main__":
    main()
