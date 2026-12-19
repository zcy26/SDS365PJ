"""Render instance-level depth comparisons from the saved study checkpoints."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

REPORT = Path(__file__).resolve().parent
STUDY = REPORT.parent / "experiments/2.advanced_test/Num_layers"
sys.path.insert(0, str(STUDY))

from plot_comparison import DEPTHS, load_histories


def main():
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    histories = {depth: load_histories(depth) for depth in DEPTHS}
    gaps = {depth: np.array([min(rl) - min(greedy) for rl, greedy in samples])
            for depth, samples in histories.items()}
    # Common, zero-aligned two-energy-unit bins for all depths.
    all_gaps = np.concatenate(list(gaps.values()))
    bins = np.arange(2 * np.floor(all_gaps.min() / 2), 2 * np.ceil(all_gaps.max() / 2) + 2, 2)
    max_count = max(np.histogram(gap, bins)[0].max() for gap in gaps.values())
    with plt.rc_context({"font.size": 8, "text.usetex": False, "pdf.fonttype": 42}):
        figure, axes = plt.subplots(2, 4, figsize=(6.5, 4.3))
        figure.subplots_adjust(left=0.105, right=0.98, top=0.87, bottom=0.16, hspace=0.72, wspace=0.32)
        for column, (depth, color) in enumerate(zip(DEPTHS, colors)):
            gap = gaps[depth]
            samples = histories[depth]
            t_min = np.array([rl.index(min(rl)) for rl, _ in samples])
            t_end = np.array([len(rl) - 1 for rl, _ in samples])
            positive_end = t_end > 0
            ratio = np.mean(t_min[positive_end] / t_end[positive_end])
            counts = ((gap < -1e-5).sum(), (abs(gap) <= 1e-5).sum(), (gap > 1e-5).sum())
            stopping_gap = np.mean([rl[-1] - min(rl) for rl, _ in samples])
            print(f"{depth} layers: W/T/L={counts}, timing ratio={ratio:.4f}, "
                  f"continued={(t_end > t_min).sum()}, budget={(t_end == 64).sum()}, "
                  f"stopping gap={stopping_gap:.4f}, longest={max(t_end)}", flush=True)
            histogram, timing = axes[:, column]
            histogram.set_title(f"{depth} layers", pad=5)
            histogram.hist(gap, bins=bins, color=color, alpha=0.8, edgecolor="white", linewidth=0.4)
            histogram.axvline(0, color="0.35", linestyle="--", linewidth=0.9)
            histogram.set(xlim=(bins[0], bins[-1]), ylim=(0, max_count * 1.08))
            histogram.set_xticks([-20, -10, 0, 10])
            histogram.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            timing.plot([0, 64], [0, 64], color="0.35", linestyle="--", linewidth=0.9)
            timing.scatter(t_min, t_end, s=8, color=color, alpha=0.55, linewidths=0)
            timing.set(xlim=(-2, 67), ylim=(-2, 67), aspect="equal")
            timing.set_xticks([0, 32, 64])
            timing.set_yticks([0, 32, 64])
            for axis in (histogram, timing):
                axis.tick_params(labelsize=7, length=2, pad=2)
                axis.spines[["top", "right"]].set_visible(False)
        figure.text(0.54, 0.97, "Distribution of final best-energy differences", ha="center", weight="bold")
        figure.text(0.54, 0.535, "Best RL energy − best greedy energy", ha="center")
        figure.text(0.025, 0.75, "Number of test instances", ha="center", va="center", rotation=90)
        figure.text(0.54, 0.46, "RL minimum versus trajectory end", ha="center", weight="bold")
        figure.text(0.54, 0.07, r"First minimum-energy flip, $t_{\min}$", ha="center")
        figure.text(0.025, 0.27, r"Ending flip, $t_{\mathrm{end}}$", ha="center", va="center", rotation=90)
        figure.savefig(REPORT / "figures/depth/instance_panels.pdf")
        plt.close(figure)


if __name__ == "__main__":
    main()
