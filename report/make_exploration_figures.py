"""Make the exploration overlays and the stopping panels for both studies."""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib import rc_context, rcParamsDefault
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

REPORT = Path(__file__).resolve().parent
ADVANCED = REPORT.parent / "experiments/2.advanced_test"
sys.path.insert(0, str(ADVANCED / "Embed_dim"))

from plot_comparison import WIDTHS, load_histories, paired_differences
from experiments.test_policy import rl_stopping_flip_95

SCHEDULES = ("1_to_0.1", "0.5_to_0.1", "0.25_to_0.1", "0.1_to_0.1", "0_to_0")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#B67800")
STYLES = ("-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)))


def plot_energy_curves(histories, labels):
    # Both plots share the longest observed trajectory across every setting and method.
    points = max(len(energy) for samples in histories for pair in samples for energy in pair)
    flips = np.arange(points)
    for use_best, title, name in (
        (True, "Best-so-far energy difference", "best_so_far_difference.pdf"),
        (False, "Current energy difference", "current_difference.pdf"),
    ):
        figure = Figure(figsize=(7.3, 4.1), layout="constrained")
        axis = figure.subplots()
        for samples, label, color, style in zip(histories, labels, COLORS, STYLES):
            difference = paired_differences(samples, points, best_so_far=use_best)
            mean = difference.mean(axis=0)
            se = difference.std(axis=0, ddof=1) / np.sqrt(len(samples))
            stopping_flip = rl_stopping_flip_95(samples)
            axis.plot(
                flips, mean, color=color, linestyle=style, linewidth=1.9,
                marker="o", markevery=[stopping_flip], markeredgecolor="white",
                label=f"{label} · {stopping_flip}",
            )
            axis.fill_between(flips, mean - se, mean + se, color=color, alpha=0.13, linewidth=0)
        axis.axhline(0, color="0.4", linestyle="--", linewidth=0.9)
        axis.set(title=title, xlabel="Number of spin flips", ylabel="Mean energy difference (RL − greedy)")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="0.9")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="lower left", fontsize=9, title="95% RL ending flip")
        figure.savefig(REPORT / "figures/exploration" / name)


def plot_stopping(histories, labels, budget, output):
    figure = Figure(figsize=(6.5, 1.9), layout="constrained")
    axes = figure.subplots(1, len(labels), sharex=True, sharey=True)
    for axis, samples, label, color in zip(axes, histories, labels, COLORS):
        t_min = [int(np.argmin(rl)) for rl, _ in samples]
        t_end = [len(rl) - 1 for rl, _ in samples]
        axis.plot([0, budget], [0, budget], color="0.4", linestyle="--", linewidth=0.9)
        axis.scatter(t_min, t_end, s=8, color=color, alpha=0.6, linewidths=0)
        axis.set(title=label, xlim=(-2, budget + 2), ylim=(-2, budget + 2), aspect="equal")
        axis.set_xticks([0, budget // 2, budget])
        axis.set_yticks([0, budget // 2, budget])
        axis.title.set_fontsize(9)
        axis.tick_params(labelsize=8, length=2)
        axis.spines[["top", "right"]].set_visible(False)
        gap = np.mean([rl[-1] - min(rl) for rl, _ in samples])
        print(label, f"past min: {sum(e > m for m, e in zip(t_min, t_end))}, at limit: {t_end.count(budget)}, "
              f"past 32: {sum(t > 32 for t in t_end)}, median/max: {np.median(t_end):g}/{max(t_end)}, "
              f"mean endpoint gap: {gap:.4f}", flush=True)
    figure.supxlabel(r"First minimum-energy flip, $t_{\min}$", fontsize=10)
    figure.supylabel(r"Ending flip, $t_{\mathrm{end}}$", fontsize=10)
    figure.savefig(output)


def main():
    histories = []
    for schedule in SCHEDULES:
        path = ADVANCED / "Exploration" / f"epsilon_{schedule}" / "energy_histories.json"
        samples = json.loads(path.read_text())
        histories.append([(sample["rl"], sample["greedy"]) for sample in samples])
    assert all([greedy for _, greedy in histories[0]] == [greedy for _, greedy in other]
               for other in histories[1:])
    labels = ["$" + schedule.replace("_to_", r"\to ") + "$" for schedule in SCHEDULES]
    defaults = {key: value for key, value in rcParamsDefault.items()
                if key.startswith("font.") or key == "text.usetex"}
    with rc_context(defaults):
        plot_energy_curves(histories, labels)
        plot_stopping(histories, labels, 64, REPORT / "figures/exploration/stopping.pdf")
        width_histories = [load_histories(width) for width in WIDTHS]
        plot_stopping(width_histories, [f"$d={width}$" for width in WIDTHS], 64,
                      REPORT / "figures/embedding/stopping.pdf")


if __name__ == "__main__":
    main()
