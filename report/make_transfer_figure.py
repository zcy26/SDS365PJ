"""Render the size-transfer scatter plots from the saved test trajectories."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

REPORT = Path(__file__).resolve().parent
STUDY = REPORT.parent / "experiments/2.advanced_test/HighDim_pred"


def main():
    with plt.rc_context({"font.size": 8, "text.usetex": False, "pdf.fonttype": 42}):
        figure, axes = plt.subplots(2, 4, figsize=(6.5, 4.0))
        figure.subplots_adjust(left=0.105, right=0.985, top=0.88, bottom=0.15, hspace=0.65, wspace=0.30)
        for column, size in enumerate((12, 16, 20, 24)):
            path = STUDY / f"size_{size}_max_flip_{size**2}" / "energy_histories.json"
            histories = json.loads(path.read_text())["histories"]
            best_rl = [min(rl) for rl, _ in histories]
            best_greedy = [min(greedy) for _, greedy in histories]
            minimum_flip = [rl.index(min(rl)) for rl, _ in histories]
            end_flip = [len(rl) - 1 for rl, _ in histories]
            low = min(best_rl + best_greedy)
            high = max(best_rl + best_greedy)
            margin = 0.06 * (high - low)
            axes[0, column].set_title(f"$L={size}$", pad=5)
            pairs = (
                (best_greedy, best_rl, (low - margin, high + margin)),
                (minimum_flip, end_flip, (0, 1.05 * max(end_flip))),
            )
            for row, (x, y, limits) in enumerate(pairs):
                axis = axes[row, column]
                axis.plot(limits, limits, color="#D55E00", linestyle="--", linewidth=0.9)
                axis.scatter(x, y, s=8, color="#0072B2", alpha=0.6, linewidths=0)
                axis.set(xlim=limits, ylim=limits, aspect="equal")
                axis.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
                axis.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
                axis.tick_params(labelsize=7, length=2, pad=2)
                axis.spines[["top", "right"]].set_visible(False)
        figure.text(0.54, 0.97, "Best energies by instance", ha="center", weight="bold")
        figure.text(0.54, 0.51, "Best greedy energy (total)", ha="center")
        figure.text(0.025, 0.73, "Best RL energy (total)", ha="center", va="center", rotation=90)
        figure.text(0.54, 0.446, "When RL reaches its minimum and stops", ha="center", weight="bold")
        figure.text(0.54, 0.065, r"First minimum-energy flip, $t_{\min}$", ha="center")
        figure.text(0.025, 0.24, r"Ending flip, $t_{\mathrm{end}}$", ha="center", va="center", rotation=90)
        figure.savefig(REPORT / "figures/transfer/instance_panels.pdf")
        plt.close(figure)


if __name__ == "__main__":
    main()
